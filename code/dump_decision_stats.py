#!/usr/bin/env python3
"""Dump decision-distribution aggregation tables.

Standalone version adapted for conformal_bci. Reads from:
  conformal_bci/outputs/logs/deepconvnet/bcic/
  conformal_bci/outputs/logs/deepconvnet/korea_erd_62ch/

Writes to:
  conformal_bci/outputs/logs/deepconvnet/diagrams_readme/join_decision_distribution/further_stats/
"""
from pathlib import Path
import pandas as pd

_HERE = Path(__file__).resolve().parent
_PROJECT = _HERE.parent
_DEEPCONVNET = _PROJECT / 'outputs' / 'logs' / 'deepconvnet'

BCIC_ROOT = _DEEPCONVNET / 'bcic'
KOREA_ROOT = _DEEPCONVNET / 'korea_erd_62ch'

OUT_DIR = _DEEPCONVNET / 'diagrams_readme' / 'join_decision_distribution' / 'further_stats'

splits = ['within_session1', 'within_session2', 'cross_session_calib1',
          'cross_session_calib2', 'cross_session_calibmix']
policies = ['base', 'chow', 'raps', 'raps_opti', 'thr']


def aggregate_for_root(root: Path):
    all_data = []
    for split in splits:
        p = root / f'{split}.csv'
        if not p.exists():
            print(f'WARNING: missing {p}, skipping')
            continue
        df = pd.read_csv(p)
        df['Split'] = split
        all_data.append(df)

    if len(all_data) == 0:
        raise RuntimeError(f'No CSVs found under {root}')

    df_all = pd.concat(all_data, ignore_index=True)
    aggregated = []
    for split in splits:
        for policy in policies:
            policy_data = df_all[(df_all['Split'] == split) & (df_all['Policy'] == policy)]
            if len(policy_data) == 0:
                continue
            subject_metrics = policy_data.groupby('Sub').first()
            total_correct = subject_metrics['Subject_Correct'].sum()
            total_wrong = subject_metrics['Subject_Wrong'].sum()
            total_uncertain = subject_metrics['Subject_Uncertain'].sum()
            total_decisions = total_correct + total_wrong + total_uncertain
            if total_decisions == 0:
                rc = rw = ra = 0.0
            else:
                rc = total_correct / total_decisions
                rw = total_wrong / total_decisions
                ra = total_uncertain / total_decisions

            aggregated.append({
                'Split': split,
                'Policy': policy,
                'Ratio_Correct': rc,
                'Ratio_Wrong': rw,
                'Ratio_Abstained': ra
            })

        base_data = df_all[df_all['Split'] == split].groupby('Sub')['Subject_BaseAcc'].first()
        if len(base_data) > 0:
            rc_base = float(base_data.mean())
            rw_base = 1.0 - rc_base
            ra_base = 0.0
            aggregated.append({
                'Split': split,
                'Policy': 'base',
                'Ratio_Correct': rc_base,
                'Ratio_Wrong': rw_base,
                'Ratio_Abstained': ra_base
            })

    df_agg = pd.DataFrame(aggregated)
    n_subjects = df_all['Sub'].nunique()
    return df_agg, n_subjects


def main():
    df_bcic, n_bcic = aggregate_for_root(BCIC_ROOT)
    df_korea, n_korea = aggregate_for_root(KOREA_ROOT)

    df_bcic = df_bcic.copy()
    df_korea = df_korea.copy()
    df_bcic['Dataset'] = 'BCIC'
    df_korea['Dataset'] = 'OpenBMI'

    combined = pd.concat([df_bcic, df_korea], ignore_index=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    out_full = OUT_DIR / 'decision_stats_combined.csv'
    combined.to_csv(out_full, index=False)

    # Create a tidy summary table grouped by dataset/split/policy
    summary = (
        combined
        .groupby(['Dataset', 'Split', 'Policy'], as_index=False)
        [['Ratio_Correct', 'Ratio_Wrong', 'Ratio_Abstained']]
        .mean()
    )

    out_summary_csv = OUT_DIR / 'decision_stats_summary.csv'
    summary.to_csv(out_summary_csv, index=False)

    # Save a Markdown table for quick viewing
    try:
        md = summary.to_markdown(index=False)
        (OUT_DIR / 'decision_stats_summary.md').write_text(md)
    except Exception:
        pass

    print('Saved:')
    print(f'  {out_full}')
    print(f'  {out_summary_csv}')
    mdpath = OUT_DIR / 'decision_stats_summary.md'
    if mdpath.exists():
        print('  ' + str(mdpath))


if __name__ == '__main__':
    main()
