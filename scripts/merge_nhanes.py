# -*- coding: utf-8 -*-
"""
merge_nhanes.py
---------------
Merges NHANES 1999-2002 XPT files into a single analysis dataset.

Logic:
  1. Read each file (both cycles, A and B).
  2. Stack cycle A + B vertically (SEQN ranges don't overlap).
  3. Select relevant columns for each topic.
  4. Inner-join all topics on SEQN.
  5. Filter to participants with valid telomere measurements.
  6. Engineer features (autoimmune composite, sleep score, etc.).
  7. Save to data/nhanes_merged.parquet + .csv (for inspection).
"""
import pandas as pd
import numpy as np
from pathlib import Path
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

ROOT = Path(__file__).parent.parent
RAW = ROOT / "raw_data"
OUT = ROOT / "data"
OUT.mkdir(exist_ok=True)


def read_pair(file_a, file_b, cols):
    """Read cycle A + B for one topic, keep only specified columns, stack."""
    pieces = []
    for fname in (file_a, file_b):
        df = pd.read_sas(RAW / fname, format='xport')
        # Keep only columns that exist
        keep = [c for c in cols if c in df.columns]
        df = df[keep].copy()
        df['_cycle'] = 'A' if fname == file_a else 'B'
        pieces.append(df)
    return pd.concat(pieces, ignore_index=True)


# ============= TELOMERES (target) =============
print("Reading TELO ...")
telo = read_pair("TELO_A.xpt", "TELO_B.xpt", ["SEQN", "TELOMEAN", "TELOSTD"])
print(f"  TELO rows: {len(telo)}, valid TELOMEAN: {telo['TELOMEAN'].notna().sum()}")

# ============= DEMOGRAPHICS =============
print("\nReading DEMO ...")
demo_cols = [
    "SEQN",
    "RIAGENDR",   # 1=Male, 2=Female
    "RIDAGEYR",   # Age in years
    "RIDRETH1",   # Race/ethnicity (1-5)
    "DMDEDUC2",   # Education (adults 20+): 1=<9th, 2=9-11, 3=HS, 4=Some college, 5=College+
    "INDFMPIR",   # Family poverty income ratio (0-5)
    # Survey design (telomere = MEC subsample; WTMEC4YR is the correct
    # weight for the combined 1999-2002 = two 2-year cycles).
    "WTMEC4YR",   # MEC exam weight, 4-year
    "WTMEC2YR",   # MEC exam weight, 2-year (fallback)
    "SDMVPSU",    # Masked variance pseudo-PSU
    "SDMVSTRA",   # Masked variance stratum
]
demo = read_pair("DEMO.xpt", "DEMO_B.xpt", demo_cols)
print(f"  DEMO rows: {len(demo)}")

# ============= MEDICAL CONDITIONS =============
# Note: NHANES used MCQ190 in cycle A and MCQ195 in cycle B for "type of arthritis".
# We'll read both and combine.
print("\nReading MCQ ...")
mcq_cols = [
    "SEQN",
    "MCQ160A",    # Ever told had arthritis (1=Yes, 2=No)
    "MCQ190",     # Type of arthritis (1=Rheumatoid, 2=Osteo, 3=Other) — both cycles
    "MCQ010",     # Ever told had asthma
    "MCQ160C",    # Coronary heart disease
    "MCQ160E",    # Heart attack
    "MCQ160F",    # Stroke
    "MCQ160L",    # Liver condition
    "MCQ220",     # Cancer
]
mcq = read_pair("MCQ.xpt", "MCQ_B.xpt", mcq_cols)
print(f"  MCQ rows: {len(mcq)}")

# ============= BMI / WAIST =============
print("\nReading BMX ...")
bmx_cols = ["SEQN", "BMXBMI", "BMXWAIST"]
bmx = read_pair("BMX.xpt", "BMX_B.xpt", bmx_cols)
print(f"  BMX rows: {len(bmx)}")

# ============= SMOKING =============
print("\nReading SMQ ...")
smq_cols = ["SEQN", "SMQ020", "SMD030"]  # 020: smoked 100+ ever? 030: age started
smq = read_pair("SMQ.xpt", "SMQ_B.xpt", smq_cols)
print(f"  SMQ rows: {len(smq)}")

# ============= ALCOHOL =============
print("\nReading ALQ ...")
# In cycle A: ALQ100. In cycle B: ALD100. Unify.
alq_a = pd.read_sas(RAW / "ALQ.xpt", format='xport')
alq_b = pd.read_sas(RAW / "ALQ_B.xpt", format='xport')
# Rename cycle B's ALD100 → ALQ100 for consistency
if "ALD100" in alq_b.columns and "ALQ100" not in alq_b.columns:
    alq_b = alq_b.rename(columns={"ALD100": "ALQ100"})
alq_cols = ["SEQN", "ALQ100", "ALQ120Q"]
alq_a = alq_a[[c for c in alq_cols if c in alq_a.columns]]
alq_b = alq_b[[c for c in alq_cols if c in alq_b.columns]]
alq = pd.concat([alq_a, alq_b], ignore_index=True)
print(f"  ALQ rows: {len(alq)}")

# ============= DIABETES (for T1D inference) =============
# Heuristic for Type 1 Diabetes (autoimmune):
#   diabetes diagnosed (DIQ010=1) AND age at diagnosis < 30 AND currently on insulin (DIQ050=1).
# Column names differ between cycles (A: DIQ040Q, B: DID040Q). Unify.
print("\nReading DIQ ...")
diq_a = pd.read_sas(RAW / "DIQ.xpt", format='xport')
diq_b = pd.read_sas(RAW / "DIQ_B.xpt", format='xport')
# Rename cycle B's DID040Q → DIQ040Q for consistency
diq_b = diq_b.rename(columns={"DID040Q": "DIQ040Q", "DID040G": "DIQ040G"})
diq_cols = ["SEQN", "DIQ010", "DIQ040Q", "DIQ050"]
diq_a = diq_a[[c for c in diq_cols if c in diq_a.columns]]
diq_b = diq_b[[c for c in diq_cols if c in diq_b.columns]]
diq = pd.concat([diq_a, diq_b], ignore_index=True)
print(f"  DIQ rows: {len(diq)}")

# ============= HEALTH STATUS (stress proxies) =============
print("\nReading HSQ ...")
hsq_cols = [
    "SEQN",
    "HSD010",     # General health (1=Excellent ... 5=Poor) — only in cycle B
    "HSQ470",     # Felt sad days last 30
    "HSQ480",     # Felt nervous days last 30
    "HSQ490",     # Felt restless days last 30
    "HSQ500",     # Self-rated health
    "HSQ510",     # Stomach/gut problems days
    "HSQ520",     # Cold/flu days
]
hsq = read_pair("HSQ.xpt", "HSQ_B.xpt", hsq_cols)
print(f"  HSQ rows: {len(hsq)}")


# ============= MERGE ALL on SEQN =============
print("\nMerging all tables on SEQN ...")

def m(left, right, on="SEQN"):
    """Left join with cycle column suppression."""
    if '_cycle' in right.columns:
        right = right.drop(columns=['_cycle'])
    return left.merge(right, on=on, how="left")

df = telo.copy()  # start with telomere
df = m(df, demo)
df = m(df, mcq)
df = m(df, bmx)
df = m(df, smq)
df = m(df, alq)
df = m(df, diq)
df = m(df, hsq)

print(f"\nMerged shape: {df.shape}")
print(f"Valid TELOMEAN: {df['TELOMEAN'].notna().sum()}")

# ============= Filter: valid telomere only =============
df = df[df["TELOMEAN"].notna()].reset_index(drop=True)
print(f"After filtering to valid TELOMEAN: {len(df)} rows")


# ============= Feature engineering =============
print("\nEngineering features ...")

# Type 1 Diabetes heuristic:
#   diabetes diagnosed (DIQ010=1) AND age at diagnosis < 30 AND on insulin (DIQ050=1)
# Clean DIQ040Q codes: 666=less than 1yr, 777=refused, 999=don't know
diq_age = df["DIQ040Q"].copy()
diq_age = diq_age.where(diq_age < 100, np.nan)  # Drop refusals (777, 999) and 666
df["t1d_likely"] = (
    (df["DIQ010"] == 1) &
    (diq_age < 30) &
    (df["DIQ050"] == 1)
).astype(int)

# Autoimmune targets (binary):
#   strict = RA (MCQ190==1) OR likely T1D — classic autoimmune
#   broad  = Any arthritis (MCQ160A==1) OR T1D — broader inflammation/autoimmune proxy
ra = (df["MCQ190"] == 1)
df["autoimmune_strict"] = (ra | (df["t1d_likely"] == 1)).astype(int)
any_arthritis = (df["MCQ160A"] == 1)
df["autoimmune_broad"]  = (any_arthritis | (df["t1d_likely"] == 1)).astype(int)
# Note: broad includes osteoarthritis (not autoimmune) but useful inflammation proxy.

# Sex: 1=Male, 2=Female → readable
df["sex"] = df["RIAGENDR"].map({1: "Male", 2: "Female"})

# Smoker: ever smoked 100+ cigarettes
df["ever_smoker"] = (df["SMQ020"] == 1).astype(int)

# Heavy drinker proxy: had 12+ drinks last year ever
df["ever_heavy_drinker"] = (df["ALQ100"] == 1).astype(int)

# Negative mood days (last 30): sum of sad+nervous+restless
mood_cols = ["HSQ470", "HSQ480", "HSQ490"]
# Codes: 1=All days(30), 2=Most(24+), 3=Half(15+), 4=Some(<15), 5=A few(<7), 6=None(0), 7=Refused, 9=Don't know
# Map to approximate days
map_days = {1: 30, 2: 25, 3: 15, 4: 10, 5: 3, 6: 0}
for col in mood_cols:
    if col in df.columns:
        df[col + "_days"] = df[col].map(map_days)
df["stress_days_sum"] = df[[c + "_days" for c in mood_cols if c + "_days" in df.columns]].sum(axis=1, min_count=1)

# General health (lower=better): keep as-is, code 7/9 → NaN
for col in ["HSD010", "HSQ500"]:
    if col in df.columns:
        df.loc[df[col].isin([7, 9]), col] = np.nan

# ============= Final feature selection =============
print("\nSelecting final columns ...")
final_cols = [
    "SEQN",
    # Target A (regression)
    "TELOMEAN", "TELOSTD",
    # Target B (classification)
    "autoimmune_strict", "autoimmune_broad", "MCQ190", "MCQ160A",
    "t1d_likely", "DIQ010", "DIQ040Q", "DIQ050",
    # Demographics
    "RIDAGEYR", "sex", "RIDRETH1", "DMDEDUC2", "INDFMPIR",
    # Survey design (for population-representative weighting)
    "WTMEC4YR", "WTMEC2YR", "SDMVPSU", "SDMVSTRA",
    # Body
    "BMXBMI", "BMXWAIST",
    # Lifestyle
    "ever_smoker", "SMD030", "ever_heavy_drinker", "ALQ120Q",
    # Health/Stress proxies
    "HSD010", "HSQ500", "stress_days_sum",
    # Other comorbidities (control)
    "MCQ010", "MCQ160C", "MCQ160E", "MCQ160F", "MCQ160L", "MCQ220",
]
final_cols = [c for c in final_cols if c in df.columns]
final = df[final_cols].copy()

# ============= Save =============
out_csv     = OUT / "nhanes_merged.csv"
out_parquet = OUT / "nhanes_merged.parquet"
final.to_csv(out_csv, index=False)
try:
    final.to_parquet(out_parquet, index=False)
    print(f"  Saved: {out_parquet}")
except Exception as e:
    print(f"  Parquet skipped: {e}")
print(f"  Saved: {out_csv}")

# ============= Summary =============
print("\n" + "=" * 60)
print(f"Final dataset: {final.shape[0]} rows × {final.shape[1]} cols")
print(f"  TELOMEAN range: {final['TELOMEAN'].min():.3f} - {final['TELOMEAN'].max():.3f}")
print(f"  T1D likely: {final['t1d_likely'].sum()} ({100*final['t1d_likely'].mean():.1f}%)")
print(f"  RA only: {(final['MCQ190']==1).sum()}")
print(f"  Autoimmune (strict / RA+T1D): {final['autoimmune_strict'].sum()} ({100*final['autoimmune_strict'].mean():.1f}%)")
print(f"  Autoimmune (broad / arthritis+T1D): {final['autoimmune_broad'].sum()} ({100*final['autoimmune_broad'].mean():.1f}%)")
print(f"  Mean age: {final['RIDAGEYR'].mean():.1f}, range: {int(final['RIDAGEYR'].min())}-{int(final['RIDAGEYR'].max())}")
print(f"  Female: {(final['sex'] == 'Female').sum()} ({100*(final['sex']=='Female').mean():.1f}%)")
print("=" * 60)
