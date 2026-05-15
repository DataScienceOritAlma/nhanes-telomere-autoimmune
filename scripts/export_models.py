# -*- coding: utf-8 -*-
"""
export_models.py  —  freeze the two models for in-browser inference
-------------------------------------------------------------------
Produces docs/model.json so the static GitHub-Pages app can run the
REAL fitted models client-side, with no backend.

Why linear models for the app:
  Ridge (A) and LogisticRegression (B) reduce to one dot-product, so
  JS can reproduce sklearn's prediction *exactly* — same preprocessing,
  same scaler, same coefficients. No approximation, no surprises.

Honest probability for Model B:
  The balanced LogReg ranks well but its raw probabilities are inflated
  (that is why stage-6 calibration mattered). We keep the balanced model
  for discrimination and add a Platt layer (a,b) fitted on 5-fold
  cross_val_predict decision scores → calibrated probability.

Honest uncertainty for Model A:
  We export a 5-fold CV residual SD (on the T/S scale) so the app can
  show a ± band instead of a falsely precise point estimate.

The exported feature order, medians, modes and one-hot layout are taken
verbatim from a Preprocessor fitted on ALL rows (final production fit),
so the JS reimplementation only has to mirror Preprocessor.transform.
"""
import sys, io, json
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import numpy as np
from pathlib import Path

from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_predict, KFold, StratifiedKFold
from sklearn.metrics import roc_auc_score, r2_score, mean_squared_error

sys.path.insert(0, str(Path(__file__).parent))
from common import build_xy, Preprocessor

ROOT = Path(__file__).parent.parent
OUT = ROOT / "docs" / "model.json"
SEED = 42


def fit_block(task):
    """Final production fit on ALL rows + exportable inference spec."""
    Xraw, y, num, cat = build_xy(task)
    pre = Preprocessor(num, cat).fit(Xraw)
    X = pre.transform(Xraw)
    cols = list(X.columns)

    scaler = StandardScaler().fit(X.values)
    Xs = scaler.transform(X.values)

    block = {
        "feature_order": cols,
        "numeric_cols": [c for c in num if c in cols],
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "medians": {c: float(pre.medians_[c]) for c in pre.medians_},
        # category value -> dummy column name, exactly as get_dummies built it
        "categoricals": {},
    }
    for cc in cat:
        prefix = cc + "_"
        mapping = {}
        for col in cols:
            if col.startswith(prefix):
                mapping[col[len(prefix):]] = col
        block["categoricals"][cc] = {
            "mode": str(pre.modes_[cc]),
            "dummies": mapping,
        }

    if task == "regression":
        ylog = np.log10(y.values)
        model = Ridge(alpha=1.0).fit(Xs, ylog)
        block.update(coef=model.coef_.tolist(),
                     intercept=float(model.intercept_),
                     link="log10")
        # Honest ± band: 5-fold CV residual SD on the T/S scale.
        kf = KFold(5, shuffle=True, random_state=SEED)
        cv_log = cross_val_predict(
            Ridge(alpha=1.0), Xs, ylog, cv=kf)
        cv_ts = np.power(10.0, cv_log)
        resid_sd = float(np.std(y.values - cv_ts, ddof=1))
        cv_r2 = r2_score(y.values, cv_ts)
        cv_rmse = float(np.sqrt(mean_squared_error(y.values, cv_ts)))
        block.update(resid_sd=resid_sd, cv_r2=float(cv_r2),
                     cv_rmse=cv_rmse, n=int(len(y)))
        print(f"[A] CV R²={cv_r2:.3f}  RMSE={cv_rmse:.3f}  "
              f"resid_sd={resid_sd:.3f}  feats={len(cols)}")

    else:  # classification
        base = LogisticRegression(
            class_weight='balanced', max_iter=2000).fit(Xs, y.values)
        # Platt: map cross-validated decision scores -> calibrated prob.
        skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
        cv_score = cross_val_predict(
            LogisticRegression(class_weight='balanced', max_iter=2000),
            Xs, y.values, cv=skf, method="decision_function")
        platt = LogisticRegression(max_iter=2000).fit(
            cv_score.reshape(-1, 1), y.values)
        a = float(platt.coef_[0][0])
        b = float(platt.intercept_[0])
        auc = roc_auc_score(y.values, base.decision_function(Xs))
        block.update(coef=base.coef_[0].tolist(),
                     intercept=float(base.intercept_[0]),
                     link="platt", platt_a=a, platt_b=b,
                     base_rate=float(y.mean()), cv_auc=float(auc),
                     n=int(len(y)))
        tag = "C" if task == "diabetes" else "B"
        print(f"[{tag}] CV-rank AUC={auc:.3f}  base_rate={y.mean():.4f}  "
              f"platt a={a:.3f} b={b:.3f}  feats={len(cols)}")
    return block


def main():
    bundle = {
        "_about": ("In-browser inference spec. A: Ridge on log10(T/S). "
                   "B (autoimmune) & C (diabetes): balanced LogReg + Platt "
                   "calibration. Mirror common.Preprocessor.transform: fill "
                   "cat with mode, one-hot, fill numeric with median, then "
                   "scale->dot, then link."),
        "modelA": fit_block("regression"),
        "modelB": fit_block("classification"),
        "modelC": fit_block("diabetes"),
    }
    OUT.write_text(json.dumps(bundle, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    kb = OUT.stat().st_size / 1024
    print(f"\nSaved: {OUT}  ({kb:.1f} KB)")


if __name__ == "__main__":
    main()
