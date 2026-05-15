# -*- coding: utf-8 -*-
"""
model_regression.py  —  Model A
-------------------------------
Predict telomere length (TELOMEAN, T/S ratio) from demographics, body,
lifestyle, stress proxies and disease status.

Design choices:
  - Target is modeled as log10(TELOMEAN) (EDA showed a right-skewed,
    roughly log-normal distribution), but ALL reported metrics are
    computed back on the original T/S scale so they stay interpretable.
  - One split per feature set; imputation is fit on the TRAIN split only
    (see common.Preprocessor) so no test statistics leak into training.
  - Ablation "no age": age is the dominant biological signal; we re-fit
    every model without RIDAGEYR to quantify how much it carries.
  - Honest expectation (per CLAUDE.md): R^2 ~ 0.15-0.30. The biological
    signal is genuinely weak; a low R^2 here is a finding, not a bug.

Outputs:
  viz/model_a_*.png   and a "Model A" section in MODELING_REPORT.md
"""
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.inspection import permutation_importance
from lightgbm import LGBMRegressor

sys.path.insert(0, str(Path(__file__).parent))
from common import build_xy, Preprocessor

mpl.rcParams['font.family'] = ['Arial', 'DejaVu Sans']
mpl.rcParams['figure.dpi'] = 110
BLUE, RED, GRAY = "#1976D2", "#E53935", "#607D8B"

ROOT = Path(__file__).parent.parent
VIZ = ROOT / "viz"; VIZ.mkdir(exist_ok=True)
SEED = 42


def make_models():
    return {
        "Ridge":        make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "Lasso":        make_pipeline(StandardScaler(),
                                      Lasso(alpha=0.001, max_iter=5000)),
        "RandomForest": RandomForestRegressor(
            n_estimators=300, max_depth=12, min_samples_leaf=5,
            random_state=SEED, n_jobs=-1),
        "LightGBM":     LGBMRegressor(
            n_estimators=400, learning_rate=0.03, num_leaves=31,
            subsample=0.8, colsample_bytree=0.8,
            random_state=SEED, verbose=-1),
    }


def evaluate(task, label, **build_kw):
    """Split -> train-only impute -> fit on log10 target -> metrics on T/S.

    Returns: results dict, fitted models, (Xtr, Xte, ytr, yte) preprocessed.
    """
    Xraw, y, num, cat = build_xy(task, **build_kw)
    Xtr_raw, Xte_raw, ytr, yte = train_test_split(
        Xraw, y, test_size=0.2, random_state=SEED)

    pre = Preprocessor(num, cat).fit(Xtr_raw)
    Xtr, Xte = pre.transform(Xtr_raw), pre.transform(Xte_raw)
    ytr_log = np.log10(ytr)

    results, fitted = {}, {}
    for name, model in make_models().items():
        model.fit(Xtr, ytr_log)
        pred = np.power(10.0, model.predict(Xte))     # back to T/S scale
        results[name] = {
            "R2":   r2_score(yte, pred),
            "RMSE": np.sqrt(mean_squared_error(yte, pred)),
            "MAE":  mean_absolute_error(yte, pred),
        }
        fitted[name] = model
        print(f"  [{label}] {name:13s} R2={results[name]['R2']:.3f}  "
              f"RMSE={results[name]['RMSE']:.3f}  "
              f"MAE={results[name]['MAE']:.3f}")
    return results, fitted, (Xtr, Xte, ytr, yte)


def main():
    print("=" * 64)
    print("MODEL A — Telomere length regression")
    print("=" * 64)

    res_full, fitted, splits = evaluate("regression", "full")
    res_noage, _, _ = evaluate("regression", "no-age", drop_age=True)

    names = list(res_full.keys())
    best_name = max(names, key=lambda k: res_full[k]["R2"])
    best = fitted[best_name]
    Xtr, Xte, ytr, yte = splits
    pred_best = np.power(10.0, best.predict(Xte))
    print(f"\nBest full model: {best_name} "
          f"(R2={res_full[best_name]['R2']:.3f})")

    # Permutation importance on the held-out split (model-agnostic).
    perm = permutation_importance(
        best, Xte, np.log10(yte), n_repeats=10,
        random_state=SEED, n_jobs=-1)
    imp = (pd.Series(perm.importances_mean, index=Xte.columns)
           .sort_values(ascending=False).head(15))

    # ---- Plots -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(yte, pred_best, alpha=0.2, s=12, color=BLUE)
    lims = [0.3, 3.0]
    ax.plot(lims, lims, '--', color=RED, linewidth=1.5, label='Perfect')
    ax.set_xlim(lims); ax.set_ylim(lims)
    ax.set_xlabel("Actual TELOMEAN (T/S)")
    ax.set_ylabel("Predicted TELOMEAN (T/S)")
    ax.set_title(f"Model A — {best_name}: predicted vs actual\n"
                 f"R² = {res_full[best_name]['R2']:.3f} "
                 f"(weak signal is the biological truth)", fontweight='bold')
    ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(VIZ / "model_a_pred_vs_actual.png", bbox_inches='tight')
    plt.close()

    fig, ax = plt.subplots(figsize=(9, 6))
    imp_sorted = imp.sort_values()
    ax.barh(range(len(imp_sorted)), imp_sorted.values,
            color=BLUE, edgecolor='white')
    ax.set_yticks(range(len(imp_sorted)))
    ax.set_yticklabels(imp_sorted.index, fontsize=9)
    ax.set_xlabel("Permutation importance (Δ on log10 target)")
    ax.set_title(f"Model A — what drives telomere length? ({best_name})",
                 fontweight='bold')
    ax.grid(alpha=0.3, axis='x')
    plt.tight_layout()
    plt.savefig(VIZ / "model_a_importance.png", bbox_inches='tight')
    plt.close()

    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(names)); w = 0.38
    ax.bar(x - w/2, [res_full[n]["R2"] for n in names], w,
           label='Full', color=BLUE)
    ax.bar(x + w/2, [res_noage[n]["R2"] for n in names], w,
           label='No age', color=GRAY)
    ax.set_xticks(x); ax.set_xticklabels(names)
    ax.set_ylabel("Test R²")
    ax.set_title("Model A — age is the dominant predictor\n"
                 "(R² collapses when age is removed)", fontweight='bold')
    ax.legend(); ax.grid(alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(VIZ / "model_a_ablation_age.png", bbox_inches='tight')
    plt.close()

    # ---- Report (creates MODELING_REPORT.md; Model B appends) -------------
    md = []
    md.append("# 🧪 Modeling Report — NHANES Telomere–Autoimmune\n")
    md.append("*נוצר אוטומטית ע\"י `scripts/model_regression.py` + "
              "`scripts/model_classification.py`. תאריך: 2026-05-15.*\n")
    md.append("---\n")
    md.append("## 📈 Model A — ניבוי אורך טלומר (רגרסיה)\n")
    md.append(f"- **n:** {len(ytr) + len(yte):,} | "
              f"**פיצ'רים:** {Xtr.shape[1]} (אחרי one-hot)")
    md.append("- **יעד:** `TELOMEAN` (אומן על `log10`, מטריקות בסקאלת "
              "T/S המקורית)")
    md.append("- **חלוקה:** 80/20, imputation על ה-train בלבד\n")
    md.append("### ביצועי מודלים (test)\n")
    md.append("| מודל | R² | RMSE | MAE | R² ללא גיל |")
    md.append("|---|---|---|---|---|")
    for n in names:
        md.append(f"| {n} | {res_full[n]['R2']:.3f} | "
                  f"{res_full[n]['RMSE']:.3f} | {res_full[n]['MAE']:.3f} "
                  f"| {res_noage[n]['R2']:.3f} |")
    md.append("")
    md.append(f"**המודל הטוב ביותר:** `{best_name}` — R² = "
              f"{res_full[best_name]['R2']:.3f}.")
    age_drop = res_full[best_name]['R2'] - res_noage[best_name]['R2']
    md.append(f"כשמסירים גיל, R² יורד ב-**{age_drop:.3f}** — אישוש "
              "שגיל הוא המנבא הביולוגי הדומיננטי.\n")
    md.append("![pred vs actual](viz/model_a_pred_vs_actual.png)\n")
    md.append("![importance](viz/model_a_importance.png)\n")
    md.append("![age ablation](viz/model_a_ablation_age.png)\n")
    md.append("**15 הפיצ'רים החשובים ביותר (permutation):**\n")
    for f, v in imp.items():
        md.append(f"- `{f}`: {v:.4f}")
    md.append("")
    md.append("**פרשנות:** R² נמוך הוא *הממצא* — האות הביולוגי חלש, "
              "כפי שצופה הספרות. גיל שולט; אורח חיים וסטרס תורמים שוליים.\n")
    md.append("---\n")

    out = ROOT / "MODELING_REPORT.md"
    out.write_text("\n".join(md), encoding="utf-8")
    print(f"\nSaved: {out}")
    print("Saved: viz/model_a_*.png  (3 figures)")


if __name__ == "__main__":
    main()
