# -*- coding: utf-8 -*-
"""
common.py
---------
Shared data loading + preprocessing for the modeling stage.

Why a shared module (architecture decision):
  Both Model A (regression) and Model B (classification) consume the SAME
  merged table but need DIFFERENT leakage rules. Centralising the feature
  groups and the train-only imputation here keeps the two model scripts
  short and guarantees they treat the data identically.

Key principles:
  - Imputation is FIT ON TRAIN ONLY (median / mode), then applied to test.
    No test statistics ever touch training. This avoids optimistic bias.
  - Leakage is handled explicitly per task (see TASKS below). For the
    autoimmune classifier we drop every column used to *construct* the
    target (MCQ190, t1d_likely, DIQ*, autoimmune_broad, MCQ160A).
"""
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).parent.parent
DATA = ROOT / "data" / "nhanes_merged.parquet"

# ---- Feature groups (semantic, before one-hot) ----------------------------
DEMO_NUM   = ["RIDAGEYR", "INDFMPIR"]
DEMO_CAT   = ["sex", "RIDRETH1", "DMDEDUC2"]      # one-hot encoded
BODY       = ["BMXBMI", "BMXWAIST"]
LIFESTYLE  = ["ever_smoker", "SMD030", "ever_heavy_drinker", "ALQ120Q"]
STRESS     = ["HSD010", "HSQ500", "stress_days_sum"]
# Yes/No medical-condition columns coded 1=Yes 2=No (7/9 = refused/DK).
# These are NON-autoimmune comorbidities used as controls in both models.
COMORBID_YN = ["MCQ010", "MCQ160C", "MCQ160E", "MCQ160F", "MCQ160L", "MCQ220"]

AUTOIMMUNE_FLAGS = ["autoimmune_strict", "autoimmune_broad"]

# Columns that are never predictors anywhere.
ALWAYS_DROP = ["SEQN", "TELOSTD"]

# Columns used to *build* the autoimmune target -> hard leakage for Model B.
AUTOIMMUNE_CONSTRUCTION = [
    "autoimmune_strict", "autoimmune_broad",
    "MCQ190", "MCQ160A", "t1d_likely",
    "DIQ010", "DIQ040Q", "DIQ050",
]


def _to_binary_yn(s: pd.Series) -> pd.Series:
    """NHANES yes/no coding: 1=Yes, 2=No, 7=Refused, 9=DK -> {1,0,NaN}."""
    return s.map({1: 1.0, 2: 0.0}).where(s.isin([1, 2]))


def load_clean() -> pd.DataFrame:
    """Load merged parquet and apply value-code cleaning (no imputation)."""
    df = pd.read_parquet(DATA)

    # SMD030 = age started smoking. 999/777 = DK/refused; sub-1 values are a
    # SAS missing artifact (we saw 5e-79). Never-smokers are NaN by design.
    df["SMD030"] = df["SMD030"].where(
        (df["SMD030"] >= 1) & (df["SMD030"] < 100), np.nan
    )

    # Comorbidity yes/no columns -> clean binary.
    for c in COMORBID_YN:
        df[c] = _to_binary_yn(df[c])

    # ALQ120Q (days/year drink) sometimes carries 999/777 sentinels.
    df["ALQ120Q"] = df["ALQ120Q"].where(df["ALQ120Q"] <= 366, np.nan)

    return df


class Preprocessor:
    """Train-only median/mode imputation + one-hot encoding.

    fit() learns: per-numeric-column median, the one-hot column layout, and
    the most-frequent category for each categorical column. transform()
    reproduces that exact layout on any split.
    """

    def __init__(self, num_cols, cat_cols):
        self.num_cols = list(num_cols)
        self.cat_cols = list(cat_cols)
        self.medians_ = {}
        self.modes_ = {}
        self.dummy_cols_ = None

    def fit(self, X: pd.DataFrame):
        for c in self.num_cols:
            self.medians_[c] = X[c].median()
        for c in self.cat_cols:
            m = X[c].mode(dropna=True)
            self.modes_[c] = m.iloc[0] if len(m) else "NA"
        self.dummy_cols_ = self._encode(X).columns.tolist()
        return self

    def _encode(self, X: pd.DataFrame) -> pd.DataFrame:
        parts = [X[self.num_cols].copy()]
        if self.cat_cols:
            cat = X[self.cat_cols].astype("object")
            dummies = pd.get_dummies(cat, columns=self.cat_cols,
                                     dummy_na=False, dtype=float)
            parts.append(dummies)
        return pd.concat(parts, axis=1)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for c in self.cat_cols:
            X[c] = X[c].fillna(self.modes_[c])
        enc = self._encode(X)
        # Align to training layout (add missing dummies, drop unseen ones).
        enc = enc.reindex(columns=self.dummy_cols_, fill_value=0.0)
        for c in self.num_cols:
            enc[c] = enc[c].fillna(self.medians_[c])
        return enc

    def fit_transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return self.fit(X).transform(X)


def build_xy(task: str, drop_age: bool = False, drop_telomere: bool = False,
             clf_target: str = "strict", with_design: bool = False):
    """Return (df_features, y, num_cols, cat_cols) for a modeling task.

    task = "regression"     -> target TELOMEAN  (telomere length)
    task = "classification" -> target autoimmune_strict (RA or likely T1D)
    task = "diabetes"       -> target DIQ010==1 (diagnosed diabetes;
                               borderline/refused/DK rows are dropped)

    drop_age      : ablation — remove RIDAGEYR (age is the dominant signal).
    drop_telomere : ablation for the classifier — remove TELOMEAN to test
                    whether telomere adds predictive value over the rest.
    clf_target    : classification target variant (sensitivity analysis):
                    "strict" (default) | "ra_only" | "broad".
    with_design   : also return (X, y, num, cat, design) where design is a
                    DataFrame with WTMEC4YR / SDMVPSU / SDMVSTRA aligned to X.
    """
    df = load_clean()

    num = DEMO_NUM + BODY + LIFESTYLE + STRESS + list(COMORBID_YN)
    cat = list(DEMO_CAT)

    if task == "regression":
        y = df["TELOMEAN"].astype(float)
        # Disease status is a legitimate predictor of telomere length.
        num = num + AUTOIMMUNE_FLAGS
        drop = set(ALWAYS_DROP) | {"TELOMEAN", "MCQ190", "MCQ160A",
                                   "DIQ010", "DIQ040Q", "DIQ050", "t1d_likely"}
    elif task == "classification":
        # Sensitivity variants — all share the SAME leakage drop set so the
        # feature space is identical and AUCs are comparable.
        if clf_target == "strict":
            y = df["autoimmune_strict"].astype(int)
        elif clf_target == "broad":
            y = df["autoimmune_broad"].astype(int)
        elif clf_target == "ra_only":
            y = (df["MCQ190"] == 1).astype(int)
        else:
            raise ValueError(f"unknown clf_target: {clf_target}")
        # TELOMEAN is the headline predictor we want to test.
        num = num + ["TELOMEAN"]
        drop = set(ALWAYS_DROP) | set(AUTOIMMUNE_CONSTRUCTION)
    elif task == "diabetes":
        # Keep only clean yes/no rows; borderline(3)/refused(7)/DK(9) out.
        df = df[df["DIQ010"].isin([1, 2])].reset_index(drop=True)
        y = (df["DIQ010"] == 1).astype(int)
        # TELOMEAN is a candidate predictor here too (telomere–T2D link).
        num = num + ["TELOMEAN"]
        # Hard leakage: the DIQ items themselves, the T1D heuristic, and the
        # autoimmune flags (autoimmune_strict/broad embed t1d_likely, which
        # is built from DIQ010). None are in the base num/cat lists, but we
        # drop them explicitly for safety and documentation.
        drop = set(ALWAYS_DROP) | {"DIQ010", "DIQ040Q", "DIQ050",
                                   "t1d_likely", "autoimmune_strict",
                                   "autoimmune_broad", "MCQ190", "MCQ160A"}
    else:
        raise ValueError(f"unknown task: {task}")

    if drop_age:
        num = [c for c in num if c != "RIDAGEYR"]
    if drop_telomere:
        num = [c for c in num if c != "TELOMEAN"]

    num = [c for c in num if c not in drop and c in df.columns]
    cat = [c for c in cat if c not in drop and c in df.columns]

    X = df[num + cat].copy()
    if with_design:
        design = df[["WTMEC4YR", "SDMVPSU", "SDMVSTRA"]].copy()
        return X, y, num, cat, design
    return X, y, num, cat
