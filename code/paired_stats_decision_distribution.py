#!/usr/bin/env python
# coding: utf-8
"""
Runnable wrapper — Paired Statistical Analysis: Decision Distribution
=====================================================================
This is a runnable copy of paired_stats_decision_distribution.py adapted to
work from the further_stats/ directory.

Original location:
  diagrams_readme/paired_stats_decision_distribution.py

What it does:
  - Paired Wilcoxon signed-rank tests across subjects for 5 decision-
    distribution metrics (Correct Rate, Wrong Rate, Abstain Rate,
    Singleton Rate, Singleton Accuracy).
  - All 6 pairwise method comparisons (Chow, RAPS, RAPS-Opt, THR)
    within each of 5 session configurations.
  - Holm correction over the 6 p-values per (config, metric) family.
  - Bootstrap 95% CI, Cohen's d, rank-biserial r.

Outputs (written to this directory):
  - paired_decision_distribution_bcic.csv
  - paired_decision_distribution_korea.csv
  - paired_analysis_decision_distribution_strategy.md

Datasets:
  - BCIC  (9 subjects, 4-class motor imagery)
  - Korea (54 subjects, 2-class motor imagery)

Usage:
  python run_paired_stats_decision_distribution.py
"""

import pandas as pd
import numpy as np
from scipy import stats
from statsmodels.stats.multitest import multipletests
from pathlib import Path
import itertools, warnings

warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION — paths adjusted for further_stats/ location
# ============================================================================
_HERE = Path(__file__).resolve().parent
_PROJECT = _HERE.parent
_DEEPCONVNET = _PROJECT / 'outputs' / 'logs' / 'deepconvnet'
_OUT_DIR = _DEEPCONVNET / 'diagrams_readme' / 'join_decision_distribution' / 'further_stats'

DATASETS = {
    'BCIC': {
        'base': _DEEPCONVNET / 'bcic',
        'n_labels': 4,
        'description': '9 subjects, 4-class motor imagery',
    },
    'Korea': {
        'base': _DEEPCONVNET / 'korea_erd_62ch',
        'n_labels': 2,
        'description': '54 subjects, 2-class motor imagery',
    },
}

SPLITS = [
    'within_session1',
    'within_session2',
    'cross_session_calib1',
    'cross_session_calib2',
    'cross_session_calibmix',
]

POLICIES = ['chow', 'raps', 'raps_opti', 'thr']

SPLIT_DISPLAY = {
    'within_session1':        'Within Session 1',
    'within_session2':        'Within Session 2',
    'cross_session_calib1':   'Cross Calib1',
    'cross_session_calib2':   'Cross Calib2',
    'cross_session_calibmix': 'Cross Calibmix',
}

POLICY_DISPLAY = {
    'chow':      'Chow',
    'raps':      'RAPS',
    'raps_opti': 'RAPS-Opt',
    'thr':       'THR',
}

METRICS = [
    'Correct_Rate',
    'Wrong_Rate',
    'Abstain_Rate',
    'Singleton_Rate',
    'Singleton_Accuracy',
]

METRIC_DISPLAY = {
    'Correct_Rate':       'Correct Rate',
    'Wrong_Rate':         'Wrong Rate',
    'Abstain_Rate':       'Abstain Rate',
    'Singleton_Rate':     'Singleton Rate',
    'Singleton_Accuracy': 'Singleton Accuracy',
}

METRICS_DECISION = ['Correct_Rate', 'Wrong_Rate', 'Abstain_Rate']
METRICS_SINGLETON = ['Singleton_Rate', 'Singleton_Accuracy']

N_BOOT = 10_000
SEED   = 42

PAIRWISE = list(itertools.combinations(POLICIES, 2))


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def cohens_d(a, b):
    diff = np.asarray(a) - np.asarray(b)
    sd = diff.std(ddof=1)
    if sd == 0:
        return 0.0
    return diff.mean() / sd


def rank_biserial_r(stat, n):
    denom = n * (n + 1) / 2
    if denom == 0:
        return 0.0
    return 1.0 - (2.0 * stat) / denom


def bootstrap_ci_paired_diff(a, b, n_boot=N_BOOT, ci=0.95, seed=SEED):
    rng = np.random.RandomState(seed)
    diff = np.asarray(a) - np.asarray(b)
    n = len(diff)
    boot_means = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.randint(0, n, size=n)
        boot_means[i] = diff[idx].mean()
    alpha = (1 - ci) / 2
    return (float(np.percentile(boot_means, 100 * alpha)),
            float(np.percentile(boot_means, 100 * (1 - alpha))))


def interpret_d(d):
    ad = abs(d)
    if ad < 0.2:
        return 'Negligible'
    elif ad < 0.5:
        return 'Small'
    elif ad < 0.8:
        return 'Medium'
    return 'Large'


def sig_stars(p):
    if p < 0.001:
        return '***'
    elif p < 0.01:
        return '**'
    elif p < 0.05:
        return '*'
    return 'ns'


def format_p(p):
    if p < 0.0001:
        return f'{p:.2e}'
    return f'{p:.4f}'


# ============================================================================
# LOAD DATA
# ============================================================================

def load_subject_data(dataset_cfg):
    data = {}
    for split in SPLITS:
        path = dataset_cfg['base'] / f'{split}.csv'
        if not path.exists():
            print(f"  WARNING: {path} not found — skipping")
            continue
        df = pd.read_csv(path)
        df_sub = df.groupby(['Policy', 'Sub']).first().reset_index()

        C = df_sub['Subject_Correct'].values.astype(float)
        W = df_sub['Subject_Wrong'].values.astype(float)
        U = df_sub['Subject_Uncertain'].values.astype(float)
        total = C + W + U
        decided = C + W

        df_sub['Correct_Rate']       = np.where(total > 0, C / total, 0.0)
        df_sub['Wrong_Rate']         = np.where(total > 0, W / total, 0.0)
        df_sub['Abstain_Rate']       = np.where(total > 0, U / total, 0.0)
        df_sub['Singleton_Rate']     = np.where(total > 0, decided / total, 0.0)
        df_sub['Singleton_Accuracy'] = np.where(decided > 0, C / decided, 0.0)

        data[split] = df_sub
    return data


# ============================================================================
# CORE PAIRED TEST
# ============================================================================

def _paired_test_row(a, b, config, metric, comparison, name_a, name_b):
    diff = a - b
    n = len(diff)
    mean_diff   = float(diff.mean())
    median_diff = float(np.median(diff))
    ci_lo, ci_hi = bootstrap_ci_paired_diff(a, b)

    try:
        stat, p_val = stats.wilcoxon(a, b, alternative='two-sided')
    except ValueError:
        stat, p_val = 0.0, 1.0

    d = cohens_d(a, b)
    r = rank_biserial_r(stat, n)

    return {
        'Config':           config,
        'Config_Display':   SPLIT_DISPLAY.get(config, config),
        'Metric':           METRIC_DISPLAY.get(metric, metric),
        'Metric_Key':       metric,
        'Comparison':       comparison,
        'Group_A':          name_a,
        'Group_B':          name_b,
        'N':                n,
        'Mean_A':           float(a.mean()),
        'Mean_B':           float(b.mean()),
        'Mean_Diff':        mean_diff,
        'Median_Diff':      median_diff,
        'CI95_Lo':          ci_lo,
        'CI95_Hi':          ci_hi,
        'Wilcoxon_Stat':    float(stat),
        'P_Value':          float(p_val),
        'Cohens_d':         d,
        'd_Magnitude':      interpret_d(d),
        'Rank_Biserial_r':  r,
    }


# ============================================================================
# ALL-PAIRWISE ANALYSIS
# ============================================================================

def pairwise_analysis(subject_data):
    rows = []
    for split in SPLITS:
        if split not in subject_data:
            continue
        df = subject_data[split]
        for metric in METRICS:
            family_rows = []
            for pol_a, pol_b in PAIRWISE:
                va = df[df['Policy'] == pol_a].sort_values('Sub')[metric].values
                vb = df[df['Policy'] == pol_b].sort_values('Sub')[metric].values
                if len(va) != len(vb) or len(va) < 3:
                    continue
                if np.allclose(va, vb):
                    row = _paired_test_row(
                        va, vb, split, metric,
                        f'{POLICY_DISPLAY[pol_a]} vs {POLICY_DISPLAY[pol_b]}',
                        POLICY_DISPLAY[pol_a], POLICY_DISPLAY[pol_b])
                    row['P_Value'] = 1.0
                    family_rows.append(row)
                    continue
                row = _paired_test_row(
                    va, vb, split, metric,
                    f'{POLICY_DISPLAY[pol_a]} vs {POLICY_DISPLAY[pol_b]}',
                    POLICY_DISPLAY[pol_a], POLICY_DISPLAY[pol_b])
                family_rows.append(row)

            if family_rows:
                p_raw = [r['P_Value'] for r in family_rows]
                if len(p_raw) > 1:
                    _, p_holm, _, _ = multipletests(p_raw, alpha=0.05, method='holm')
                else:
                    p_holm = np.array(p_raw)
                for r, ph in zip(family_rows, p_holm):
                    r['P_Holm']   = float(ph)
                    r['Sig_Holm'] = ph < 0.05
                rows.extend(family_rows)

    return pd.DataFrame(rows)


# ============================================================================
# MARKDOWN GENERATION
# ============================================================================

def _make_config_table(df, config, metric_list, metric_group_title):
    sdata = df[df['Config'] == config]
    if sdata.empty:
        return ''

    lines = []
    lines.append(f'#### {SPLIT_DISPLAY[config]} — {metric_group_title}')
    lines.append('')
    lines.append(
        '| Metric | Comparison | N | Mean Diff | Median Diff | 95% CI | '
        'p-value | p-Holm | Sig | Cohen\'s d | Magnitude |'
    )
    lines.append(
        '|--------|-----------|---|-----------|-------------|--------|'
        '---------|--------|-----|-----------|-----------|'
    )

    for metric in metric_list:
        mdata = sdata[sdata['Metric'] == METRIC_DISPLAY[metric]]
        for _, r in mdata.iterrows():
            lines.append(
                f"| {r['Metric']} "
                f"| {r['Comparison']} "
                f"| {r['N']} "
                f"| {r['Mean_Diff']:+.4f} "
                f"| {r['Median_Diff']:+.4f} "
                f"| [{r['CI95_Lo']:+.4f}, {r['CI95_Hi']:+.4f}] "
                f"| {format_p(r['P_Value'])} "
                f"| {format_p(r['P_Holm'])} "
                f"| {sig_stars(r['P_Holm'])} "
                f"| {r['Cohens_d']:+.2f} "
                f"| {r['d_Magnitude']} |"
            )
    lines.append('')
    return '\n'.join(lines)


def make_full_tables_md(df, dataset_name, metric_list, section_title):
    lines = [f'### {section_title} — {dataset_name}', '',
             'Paired Wilcoxon signed-rank tests across subjects; all 6 pairwise '
             'method comparisons per (config, metric); Holm correction applied '
             'within each (config, metric) family of 6 tests.', '']
    for split in SPLITS:
        table = _make_config_table(df, split, metric_list, section_title.split('(')[-1].rstrip(')'))
        if table:
            lines.append(table)
    return '\n'.join(lines)


def make_key_findings_md(df, dataset_name, n_subjects):
    lines = [f'### Key Findings — {dataset_name} (N={n_subjects} subjects)', '']
    sig_df = df[df['Sig_Holm'] == True].copy() if 'Sig_Holm' in df.columns else pd.DataFrame()
    if sig_df.empty:
        lines.append('No pairwise comparisons reached significance after Holm correction.')
        lines.append('')
        return '\n'.join(lines)

    for metric_key in METRICS:
        metric_label = METRIC_DISPLAY[metric_key]
        mdata = sig_df[sig_df['Metric'] == metric_label].copy()
        lines.append(f'#### {metric_label}')
        lines.append('')
        if mdata.empty:
            lines.append('No significant pairwise differences after Holm correction.')
            lines.append('')
            continue
        mdata['abs_d'] = mdata['Cohens_d'].abs()
        mdata = mdata.sort_values(['Config_Display', 'abs_d'], ascending=[True, False])
        lines.append(
            '| Config | Comparison | Mean Diff | 95% CI | p-Holm | Sig | d | Magnitude |'
        )
        lines.append(
            '|--------|-----------|-----------|--------|--------|-----|---|-----------|'
        )
        for _, r in mdata.iterrows():
            lines.append(
                f"| {r['Config_Display']} "
                f"| {r['Comparison']} "
                f"| {r['Mean_Diff']:+.4f} "
                f"| [{r['CI95_Lo']:+.4f}, {r['CI95_Hi']:+.4f}] "
                f"| {format_p(r['P_Holm'])} "
                f"| {sig_stars(r['P_Holm'])} "
                f"| {r['Cohens_d']:+.2f} "
                f"| {r['d_Magnitude']} |"
            )
        lines.append('')

    lines.append('#### Significance Summary')
    lines.append('')
    total_tests = len(df)
    total_sig   = len(sig_df)
    lines.append(f'- Total pairwise tests: {total_tests}')
    lines.append(f'- Significant after Holm: {total_sig} ({100*total_sig/total_tests:.1f}%)')
    lines.append('')
    lines.append('| Config | Sig / Total | % |')
    lines.append('|--------|-------------|---|')
    for split in SPLITS:
        t = len(df[df['Config'] == split])
        s = len(sig_df[sig_df['Config'] == split])
        pct = 100 * s / t if t > 0 else 0
        lines.append(f"| {SPLIT_DISPLAY[split]} | {s}/{t} | {pct:.0f}% |")
    lines.append('')
    return '\n'.join(lines)


def make_which_tables_md():
    return """## Which Tables to Present

### Tier 1 — Slides / Main Paper (most valuable)

1. **Key Findings tables** (per dataset): Only significant results after Holm 
   correction, sorted by effect size. These directly answer "which methods 
   differ and by how much?"

### Tier 2 — Paper Body / Supplementary

2. **Full Decision-Distribution tables** (Correct Rate, Wrong Rate, Abstain 
   Rate): All 6 pairwise comparisons per configuration. These mirror the 
   decision-distribution bar chart and tell the full story.

### Tier 3 — Supplementary / Appendix

3. **Full Singleton tables** (Singleton Rate, Singleton Accuracy): Derived 
   metrics that combine information from the decision-distribution proportions.
   Useful for reviewers wanting complete analysis.

### Presentation Tips

- For slides: use Key Findings tables + the bar-chart plot side by side.
- Highlight rows with large effect sizes (|d| > 0.8) and strong significance.
- The bar chart shows the raw proportions; the tables quantify whether those 
  visual differences are statistically reliable.
"""


# ============================================================================
# MAIN
# ============================================================================

def run_one_dataset(name, cfg):
    print(f"\n{'='*80}")
    print(f"  DECISION DISTRIBUTION PAIRED ANALYSIS — {name}")
    print(f"{'='*80}")

    subject_data = load_subject_data(cfg)
    n_subjects = None
    for s in SPLITS:
        if s in subject_data:
            n_subs = subject_data[s]['Sub'].nunique()
            if n_subjects is None:
                n_subjects = n_subs
            print(f"  {SPLIT_DISPLAY[s]}: {n_subs} subjects")
    print()

    print("  Running all pairwise Wilcoxon tests (6 pairs × 5 configs × 5 metrics) ...")
    results_df = pairwise_analysis(subject_data)
    n_sig = results_df['Sig_Holm'].sum() if 'Sig_Holm' in results_df.columns else 0
    print(f"  {len(results_df)} tests computed, {n_sig} significant after Holm")

    # Save CSV to this directory
    _OUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = _OUT_DIR / f'paired_decision_distribution_{name.lower()}.csv'
    results_df.to_csv(csv_path, index=False)
    print(f"  Saved: {csv_path.name}")

    return results_df, n_subjects


def main():
    all_key_md     = []
    all_decision_md = []
    all_singleton_md = []
    csv_paths = {}

    for name, cfg in DATASETS.items():
        results_df, n_subjects = run_one_dataset(name, cfg)
        tag = name.lower()
        csv_paths[name] = f'paired_decision_distribution_{tag}.csv'
        all_key_md.append(make_key_findings_md(results_df, name, n_subjects))
        all_decision_md.append(
            make_full_tables_md(results_df, name, METRICS_DECISION,
                                'Pairwise Method Comparisons (Decision Distribution)'))
        all_singleton_md.append(
            make_full_tables_md(results_df, name, METRICS_SINGLETON,
                                'Pairwise Method Comparisons (Singleton Metrics)'))

    # ---- write markdown results ----
    readme_path = _OUT_DIR / 'paired_analysis_decision_distribution_strategy.md'

    md = []
    md.append('# Paired Statistical Analysis — Decision Distribution (All Pairwise Method Comparisons)')
    md.append('')
    md.append('## Overview')
    md.append('')
    md.append('This document reports paired non-parametric statistical tests comparing ')
    md.append('conformal prediction policies **within each configuration**, using all ')
    md.append('pairwise method comparisons (4 methods → 6 pairs per config per metric).')
    md.append('')
    md.append('The analysis mirrors the decision-distribution bar charts:')
    md.append('')
    md.append('- **BCIC plot**: `bcic/plots/decision_distribution/plot1_fix/plot1_decision_distribution_fixed.png`')
    md.append('- **Korea plot**: `korea_erd_62ch/plots/decision_distribution/plot1_fix/plot1_decision_distribution_fixed.png`')
    md.append('')
    md.append('### Datasets')
    md.append('')
    md.append('| Dataset | Subjects | Classes |')
    md.append('|---------|----------|---------|')
    for name, cfg in DATASETS.items():
        md.append(f"| {name} | {cfg['description'].split(',')[0]} | {cfg['n_labels']}-class |")
    md.append('')
    md.append('### Methodology')
    md.append('')
    md.append('| Aspect | Detail |')
    md.append('|--------|--------|')
    md.append('| Test | Paired Wilcoxon signed-rank (two-sided) |')
    md.append('| Comparisons | All 6 pairwise pairs among {Chow, RAPS, RAPS-Opt, THR} |')
    md.append('| Correction | Holm over the 6 p-values within each (config, metric) family |')
    md.append('| Effect size | Cohen\'s d (paired) + rank-biserial r |')
    md.append(f'| 95% CI | Bootstrap ({N_BOOT:,} replicates) of the mean paired difference |')
    md.append('| Decision metrics | Correct Rate, Wrong Rate, Abstain Rate |')
    md.append('| Singleton metrics | Singleton Rate, Singleton Accuracy |')
    md.append('| Policies | Chow, RAPS, RAPS-Opt, THR |')
    md.append('| Configurations | Within Session 1, Within Session 2, Cross Calib1, Cross Calib2, Cross Calibmix |')
    md.append('')
    md.append('### Metric Definitions')
    md.append('')
    md.append('Per-subject ratios derived from `Subject_Correct` (C), `Subject_Wrong` (W), `Subject_Uncertain` (U):')
    md.append('')
    md.append('| Metric | Formula |')
    md.append('|--------|---------|')
    md.append('| Correct Rate | C / (C + W + U) |')
    md.append('| Wrong Rate | W / (C + W + U) |')
    md.append('| Abstain Rate | U / (C + W + U) |')
    md.append('| Singleton Rate | (C + W) / (C + W + U) = 1 − Abstain Rate |')
    md.append('| Singleton Accuracy | C / (C + W) — uncertain trials excluded |')
    md.append('')
    md.append('### Generated CSV Files')
    md.append('')
    for dname, csv_name in csv_paths.items():
        md.append(f'- **{dname}**: `{csv_name}`')
    md.append('')

    md.append('---')
    md.append('')
    md.append(make_which_tables_md())
    md.append('---')
    md.append('')

    md.append('## Key Findings')
    md.append('')
    for block in all_key_md:
        md.append(block)
    md.append('---')
    md.append('')

    md.append('## Full Pairwise Tables (Decision Distribution Metrics)')
    md.append('')
    for block in all_decision_md:
        md.append(block)
    md.append('---')
    md.append('')

    md.append('## Full Pairwise Tables (Singleton Metrics)')
    md.append('')
    for block in all_singleton_md:
        md.append(block)
    md.append('---')
    md.append('')

    md.append('## Interpretation Guide')
    md.append('')
    md.append('- **Mean Diff / Median Diff**: Group A minus Group B. '
              'Positive means Group A is higher.')
    md.append('- **95% CI**: Bootstrap confidence interval of the mean '
              'paired difference. If it excludes 0, the difference is '
              'significant at the 0.05 level by the bootstrap criterion.')
    md.append('- **p-Holm**: Holm-corrected p-value (controls family-wise '
              'error rate within each config × metric block of 6 tests).')
    md.append("- **Cohen's d**: |d| < 0.2 negligible, 0.2–0.5 small, "
              "0.5–0.8 medium, > 0.8 large.")
    md.append('- **Sig markers**: \\*\\*\\* p < 0.001, \\*\\* p < 0.01, '
              '\\* p < 0.05, ns = not significant.')
    md.append('')

    md.append('---')
    md.append('')
    md.append('## Results Summary & Observations')
    md.append('')
    md.append('*(Auto-generated observations based on the statistical results)*')
    md.append('')

    for name in DATASETS:
        tag = name.lower()
        csv_p = _OUT_DIR / f'paired_decision_distribution_{tag}.csv'
        if csv_p.exists():
            rdf = pd.read_csv(csv_p)
            sig = rdf[rdf['Sig_Holm'] == True] if 'Sig_Holm' in rdf.columns else pd.DataFrame()
            md.append(f'### {name}')
            md.append('')
            md.append(f'- Total pairwise tests: {len(rdf)}')
            md.append(f'- Significant after Holm: {len(sig)} ({100*len(sig)/len(rdf):.1f}%)')
            md.append('')
            if not sig.empty:
                pair_counts = sig['Comparison'].value_counts()
                md.append('**Most frequently significant comparisons:**')
                md.append('')
                md.append('| Comparison | # Sig. across configs & metrics |')
                md.append('|------------|--------------------------------|')
                for pair, cnt in pair_counts.items():
                    md.append(f'| {pair} | {cnt} |')
                md.append('')

                top_d = sig.nlargest(5, 'Cohens_d', keep='first')[
                    ['Config_Display', 'Metric', 'Comparison', 'Mean_Diff',
                     'P_Holm', 'Cohens_d', 'd_Magnitude']]
                md.append('**Largest positive effect sizes (top 5):**')
                md.append('')
                md.append('| Config | Metric | Comparison | Mean Diff | p-Holm | d | Mag |')
                md.append('|--------|--------|-----------|-----------|--------|---|-----|')
                for _, r in top_d.iterrows():
                    md.append(
                        f"| {r['Config_Display']} "
                        f"| {r['Metric']} "
                        f"| {r['Comparison']} "
                        f"| {r['Mean_Diff']:+.4f} "
                        f"| {format_p(r['P_Holm'])} "
                        f"| {r['Cohens_d']:+.2f} "
                        f"| {r['d_Magnitude']} |"
                    )
                md.append('')
            else:
                md.append('No significant results found.')
                md.append('')

    readme_path.write_text('\n'.join(md), encoding='utf-8')
    print(f"\n  README written to:\n    {readme_path}")
    print(f"\n{'='*80}")
    print("  ALL DONE")
    print(f"{'='*80}")


if __name__ == '__main__':
    main()
