#!/usr/bin/env python3
"""Compare produced CSV outputs against golden reference files.

Usage:
    python compare_outputs.py

Writes comparison results to reproduce_report.md.
"""
from pathlib import Path
import pandas as pd
import numpy as np
import time

_HERE = Path(__file__).resolve().parent
_PROJECT = _HERE.parent

REFERENCE_DIR = _PROJECT / 'reference'
OUTPUT_DIR = _PROJECT / 'outputs' / 'logs' / 'deepconvnet' / 'diagrams_readme' / 'join_decision_distribution' / 'further_stats'

FILES_TO_COMPARE = [
    'decision_stats_combined.csv',
    'paired_decision_distribution_bcic.csv',
    'paired_decision_distribution_korea.csv',
    'paired_coverage_selective_risk_bcic.csv',
    'paired_coverage_selective_risk_korea.csv',
]

# Tolerance for numerical comparison
TOLERANCE = 1e-4


def compare_csv(ref_path: Path, out_path: Path) -> dict:
    """Compare two CSV files and return comparison stats."""
    result = {
        'file': ref_path.name,
        'ref_exists': ref_path.exists(),
        'out_exists': out_path.exists(),
        'status': 'UNKNOWN',
        'max_delta': None,
        'n_rows_ref': None,
        'n_rows_out': None,
        'columns_match': None,
        'details': '',
    }

    if not ref_path.exists():
        result['status'] = 'FAIL_NO_REF'
        result['details'] = f'Reference file not found: {ref_path}'
        return result

    if not out_path.exists():
        result['status'] = 'FAIL_NO_OUTPUT'
        result['details'] = f'Output file not found: {out_path}'
        return result

    ref = pd.read_csv(ref_path)
    out = pd.read_csv(out_path)

    result['n_rows_ref'] = len(ref)
    result['n_rows_out'] = len(out)

    # Check columns
    if set(ref.columns) != set(out.columns):
        result['status'] = 'FAIL_COLUMNS_MISMATCH'
        result['columns_match'] = False
        result['details'] = (
            f'Columns differ. Ref: {sorted(ref.columns.tolist())}; '
            f'Out: {sorted(out.columns.tolist())}'
        )
        return result

    result['columns_match'] = True

    # Check row count
    if len(ref) != len(out):
        result['status'] = 'FAIL_ROWS_MISMATCH'
        result['details'] = f'Row count differs: ref={len(ref)}, out={len(out)}'
        return result

    # Compare numeric columns
    numeric_cols = ref.select_dtypes(include=[np.number]).columns
    max_delta = 0.0
    for col in numeric_cols:
        delta = np.abs(ref[col].values - out[col].values)
        max_delta = max(max_delta, float(np.nanmax(delta)))

    result['max_delta'] = max_delta

    if max_delta <= TOLERANCE:
        result['status'] = 'PASS'
    else:
        result['status'] = f'FAIL_DELTA_TOO_LARGE (tol={TOLERANCE})'

    result['details'] = f'Max numeric delta across all columns: {max_delta:.6e}'
    return result


def main():
    print('=' * 70)
    print('CSV COMPARISON REPORT')
    print('=' * 70)

    results = []
    for fname in FILES_TO_COMPARE:
        ref = REFERENCE_DIR / fname
        out = OUTPUT_DIR / fname
        r = compare_csv(ref, out)
        results.append(r)
        status_icon = 'PASS' if r['status'] == 'PASS' else 'FAIL'
        print(f'\n[{status_icon}] {fname}')
        print(f'  Status: {r["status"]}')
        if r['max_delta'] is not None:
            print(f'  Max |delta|: {r["max_delta"]:.6e}')
        if r['details']:
            print(f'  Details: {r["details"]}')

    # Write reproduce_report.md
    report_path = _PROJECT / 'reproduce_report.md'
    with open(report_path, 'w') as f:
        f.write('# Reproduce Report\n\n')
        f.write(f'**Date**: {time.strftime("%Y-%m-%d %H:%M:%S")}\n\n')
        f.write('**Environment**: conda env `CNN`\n\n')
        f.write('**Seeds**:\n')
        f.write('- Training: 20190821\n')
        f.write('- Statistics bootstrap: 42\n\n')
        f.write('**Datasets**:\n')
        f.write('- BCIC-IV-2a: 9 subjects\n')
        f.write('- OpenBMI (Korea): 54 subjects\n\n')
        f.write(f'**Tolerance**: {TOLERANCE:.1e}\n\n')
        f.write('## CSV Comparison Results\n\n')
        f.write('| File | Status | Max |Δ| | Rows (ref/out) |\n')
        f.write('|------|--------|---------|----------------|\n')
        for r in results:
            delta_str = f'{r["max_delta"]:.2e}' if r['max_delta'] is not None else 'N/A'
            rows_str = f'{r["n_rows_ref"]}/{r["n_rows_out"]}' if r['n_rows_ref'] is not None else 'N/A'
            f.write(f'| {r["file"]} | {r["status"]} | {delta_str} | {rows_str} |\n')
        f.write('\n')
        all_pass = all(r['status'] == 'PASS' for r in results)
        f.write(f'## Overall: {"**PASS**" if all_pass else "**FAIL**"}\n\n')
        if not all_pass:
            f.write('### Failures:\n\n')
            for r in results:
                if r['status'] != 'PASS':
                    f.write(f'- **{r["file"]}**: {r["details"]}\n')

    print(f'\n\nReport written to: {report_path}')
    all_pass = all(r['status'] == 'PASS' for r in results)
    print(f'\nOverall: {"PASS" if all_pass else "FAIL"}')
    return 0 if all_pass else 1


if __name__ == '__main__':
    import sys
    sys.exit(main())
