# -*- coding: utf-8 -*-
"""
inspect_files.py
----------------
Quick inspection of all downloaded NHANES XPT files.
Prints shape, columns, and head for each file to verify integrity.
"""
import pandas as pd
from pathlib import Path
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

ROOT = Path(__file__).parent.parent
RAW = ROOT / "raw_data"

files = sorted(RAW.glob("*.xpt"))

print(f"Found {len(files)} XPT files in {RAW}\n")
print("=" * 70)

for f in files:
    try:
        df = pd.read_sas(f, format='xport')
        print(f"\n📄 {f.name}")
        print(f"   Shape: {df.shape[0]:>6} rows × {df.shape[1]:>3} cols")
        print(f"   First 8 columns: {list(df.columns[:8])}")
        # Check key column SEQN exists
        if 'SEQN' in df.columns:
            print(f"   SEQN range: {int(df['SEQN'].min())} - {int(df['SEQN'].max())}")
    except Exception as e:
        print(f"\n❌ {f.name}: ERROR — {e}")

print("\n" + "=" * 70)
print("Done.")
