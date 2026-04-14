import re
import pandas as pd
import os
from pathlib import Path

def parse_base_model_summary(lines, start_idx):
    """Parse BASE MODEL RESULTS SUMMARY section"""
    base_model_data = {}
    
    # Find per-subject results
    i = start_idx
    while i < len(lines):
        line = lines[i].strip()
        
        # Look for subject lines like "001: Train=1.000, Val=1.000, Test=0.540"
        match = re.match(r'(\d+):\s+Train=([\d.]+),\s+Val=([\d.]+),\s+Test=([\d.]+)', line)
        if match:
            sub_id = int(match.group(1)) - 1  # Convert to 0-indexed
            base_model_data[sub_id] = {
                'Base_Train': float(match.group(2)),
                'Base_Val': float(match.group(3)),
                'Base_Test': float(match.group(4))
            }
        
        # Stop when we hit CONFORMAL PREDICTION section
        if 'CONFORMAL PREDICTION RESULTS' in line:
            break
        i += 1
    
    return base_model_data, i


def parse_per_subject_results(lines, start_idx):
    """Parse Per-Subject Results table"""
    per_subject_data = {}
    
    i = start_idx
    while i < len(lines):
        line = lines[i].strip()
        
        # Look for data lines like "0     0.693   1.380     0.540     0.494    0.505   0.452    47       46      57"
        parts = line.split()
        if len(parts) >= 10 and parts[0].isdigit():
            try:
                sub_id = int(parts[0])
                per_subject_data[sub_id] = {
                    'Subject_Cov': float(parts[1]),
                    'Subject_AvgSize': float(parts[2]),
                    'Subject_BaseAcc': float(parts[3]),
                    'Subject_F05': float(parts[4]),
                    'Subject_Prec': float(parts[5]),
                    'Subject_Recall': float(parts[6]),
                    'Subject_Correct': int(parts[7]),
                    'Subject_Wrong': int(parts[8]),
                    'Subject_Uncertain': int(parts[9])
                }
            except (ValueError, IndexError):
                pass
        
        # Stop when we hit next section
        if 'Breakdown by Prediction Set Size' in line or 'Breakdown by Set Size' in line:
            break
        i += 1
    
    return per_subject_data, i


def parse_setsize_and_label_breakdown(lines, start_idx):
    """Parse 'Breakdown by Set Size AND True Label' section"""
    breakdown_data = []
    
    i = start_idx
    while i < len(lines):
        line = lines[i].strip()
        
        # Look for lines like "Sub 0:    S1L0(n=46, cov=0.152, acc=0.152, F=0.183) | S1L1(n=47, ...)"
        sub_match = re.match(r'Sub\s+(\d+):\s+(.*)', line)
        if sub_match:
            sub_id = int(sub_match.group(1))
            entries_str = sub_match.group(2)
            
            # Split by | to get individual entries
            entries = entries_str.split('|')
            for entry in entries:
                entry = entry.strip()
                # Parse each entry like "S1L0(n=46, cov=0.152, acc=0.152, F=0.183)"
                match = re.match(r'(S\d+L\d+)\(n=(\d+),\s+cov=([\d.]+),\s+acc=([\d.]+),\s+F=([\d.]+)\)', entry)
                if match:
                    breakdown_data.append({
                        'Sub': sub_id,
                        'Set_Label': match.group(1),
                        'n': int(match.group(2)),
                        'cov': float(match.group(3)),
                        'acc': float(match.group(4)),
                        'F': float(match.group(5))
                    })
        
        # Stop at end marker or next major section
        if '============================================================' in line and i > start_idx + 10:
            break
        i += 1
    
    return breakdown_data


def parse_log_file(log_path):
    """Parse a single log file and return structured data"""
    print(f"  Parsing {log_path.name}...")
    
    with open(log_path, 'r') as f:
        lines = f.readlines()
    
    # Find section start indices
    base_model_start = None
    cp_results_start = None
    per_subject_start = None
    breakdown_start = None
    
    for i, line in enumerate(lines):
        if 'BASE MODEL RESULTS SUMMARY' in line:
            base_model_start = i
        elif 'CONFORMAL PREDICTION RESULTS' in line:
            cp_results_start = i
        elif 'Per-Subject Results:' in line:
            per_subject_start = i
        elif 'Breakdown by Set Size AND True Label:' in line:
            breakdown_start = i
    
    # Parse each section
    base_model_data = {}
    per_subject_data = {}
    breakdown_data = []
    
    if base_model_start is not None:
        base_model_data, _ = parse_base_model_summary(lines, base_model_start)
    
    if per_subject_start is not None:
        per_subject_data, _ = parse_per_subject_results(lines, per_subject_start)
    
    if breakdown_start is not None:
        breakdown_data = parse_setsize_and_label_breakdown(lines, breakdown_start)
    
    return base_model_data, per_subject_data, breakdown_data


def merge_data(policy, base_model_data, per_subject_data, breakdown_data):
    """Merge all data sources into rows for CSV"""
    rows = []
    
    for entry in breakdown_data:
        sub_id = entry['Sub']
        row = {
            'Policy': policy,
            'Sub': sub_id,
            'Set_Label': entry['Set_Label'],
            'n': entry['n'],
            'cov': entry['cov'],
            'acc': entry['acc'],
            'F': entry['F']
        }
        
        # Add base model data
        if sub_id in base_model_data:
            row.update(base_model_data[sub_id])
        else:
            row.update({'Base_Train': None, 'Base_Val': None, 'Base_Test': None})
        
        # Add per-subject CP metrics
        if sub_id in per_subject_data:
            row.update(per_subject_data[sub_id])
        else:
            row.update({
                'Subject_Cov': None, 'Subject_AvgSize': None, 'Subject_BaseAcc': None,
                'Subject_F05': None, 'Subject_Prec': None, 'Subject_Recall': None,
                'Subject_Correct': None, 'Subject_Wrong': None, 'Subject_Uncertain': None
            })
        
        rows.append(row)
    
    return rows


def process_split_directory(split_dir, output_csv):
    """Process all log files in a split directory"""
    print(f"\nProcessing {split_dir.name}...")
    
    policy_files = {
        'chow': split_dir / 'chow.log',
        'raps': split_dir / 'raps.log',
        'raps_opti': split_dir / 'raps_opti.log',
        'thr': split_dir / 'thr.log'
    }
    
    all_rows = []
    
    for policy, log_path in policy_files.items():
        if not log_path.exists():
            print(f"  Warning: {log_path.name} not found, skipping...")
            continue
        
        # Parse log file
        base_model_data, per_subject_data, breakdown_data = parse_log_file(log_path)
        
        # Merge into rows
        rows = merge_data(policy, base_model_data, per_subject_data, breakdown_data)
        all_rows.extend(rows)
        
        print(f"    ✓ Extracted {len(rows)} rows from {policy}")
    
    # Create DataFrame and save
    if all_rows:
        df = pd.DataFrame(all_rows)
        
        # Reorder columns
        column_order = [
            'Policy', 'Sub', 'Set_Label', 'n', 'cov', 'acc', 'F',
            'Base_Train', 'Base_Val', 'Base_Test',
            'Subject_Cov', 'Subject_AvgSize', 'Subject_BaseAcc',
            'Subject_F05', 'Subject_Prec', 'Subject_Recall',
            'Subject_Correct', 'Subject_Wrong', 'Subject_Uncertain'
        ]
        df = df[column_order]
        
        # Sort by Policy and Sub
        df = df.sort_values(['Policy', 'Sub', 'Set_Label']).reset_index(drop=True)
        
        # Save to CSV
        df.to_csv(output_csv, index=False)
        print(f"  ✓ Saved {len(df)} rows to {output_csv}")
        print(f"    Policies: {df['Policy'].unique().tolist()}")
        print(f"    Subjects: {df['Sub'].nunique()}")
    else:
        print(f"  ✗ No data extracted from {split_dir.name}")


def main():
    # Define base directory: outputs/logs/deepconvnet/korea_erd_62ch
    _this_script = Path(__file__).resolve().parent
    _project_root = _this_script.parent
    base_dir = _project_root / 'outputs' / 'logs' / 'deepconvnet' / 'korea_erd_62ch'

    # Define split directories
    splits = [
        'cross_session_calib1',
        'cross_session_calib2',
        'cross_session_calibmix',
        'within_session1',
        'within_session2'
    ]
    
    print("="*80)
    print("BCI LOG FILE PARSER")
    print("="*80)
    
    # Process each split
    for split in splits:
        split_dir = base_dir / split
        
        if not split_dir.exists():
            print(f"\n✗ Directory not found: {split_dir}")
            continue
        
        output_csv = base_dir / f"{split}.csv"
        process_split_directory(split_dir, output_csv)
    
    print("\n" + "="*80)
    print("PARSING COMPLETE!")
    print("="*80)
    print("\nGenerated CSV files:")
    for split in splits:
        csv_path = base_dir / f"{split}.csv"
        if csv_path.exists():
            size_mb = csv_path.stat().st_size / 1024 / 1024
            print(f"  ✓ {csv_path.name} ({size_mb:.2f} MB)")
    print()


if __name__ == "__main__":
    main()