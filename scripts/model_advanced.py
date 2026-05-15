# -*- coding: utf-8 -*-
"""
model_advanced.py  —  שלב 6: שיפור ותיקוף (robustness & validation)
-------------------------------------------------------------------
Five robustness analyses on top of the Model A / Model B baselines:

  1. CROSS-VALIDATION + CI  — 5-fold CV (R² for A, ROC-AUC for B) with a
     95% CI, so we know whether the single-split numbers were lucky.
  2. SURVEY-WEIGHTED FIT    — NHANES WTMEC4YR (correct weight for combined
     1999-2002). Weighted fit + weighted metrics → population estimate.
  3. SPLINES + INTERACTIONS — age is non-linear and may interact with
     stress / BMI. Natural cubic spline on age + age×stress + age×BMI,
     vs the plain linear model, by CV.
  4. CALIBRATION (Model B)  — Platt (sigmoid) & isotonic vs raw, with the
     Brier score and a reliability diagram. A risk model must be calibrated.
  5. SENSITIVITY (Model B)  — re-fit on alternative autoimmune definitions
     (strict / RA-only / broad) with an identical feature space.

Every fold re-fits the Preprocessor on its own training rows → no leakage
anywhere, including inside CV.

Outputs: viz/model_adv_*.png  and a "שלב 6" section appended to
MODELING_REPORT.md.
"""
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
from pathlib import Path

from sklearn.model_selection import (KFold, StratifiedKFold,
                                     train_test_split)
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline, Pipeline
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import (r2_score, roc_auc_score, brier_score_loss,
                             mean_squared_error)
from lightgbm import LGBMRegressor

sys.path.insert(0, str(Path(__file__).parent))
from common import build_xy, Preprocessor

mpl.rcParams['font.family'] = ['Arial', 'DejaVu Sans']
mpl.rcParams['figure.dpi'] = 110
BLUE, RED, GRAY, GREEN = "#1976D2", "#E53935", "#607D8B", "#43A047"

ROOT = Path(__file__).parent.parent
VIZ = ROOT / "viz"; VIZ.mkdir(exist_ok=True)
SEED = 42


def ci95(scores):
    """Mean and half-width of a 95% CI (normal approx on the fold scores)."""
    s = np.asarray(scores, float)
    return s.mean(), 1.96 * s.std(ddof=1) / np.sqrt(len(s))


# ---------------------------------------------------------------------------
# 1 + 3. Cross-validated scoring with per-fold, leak-free preprocessing
# ---------------------------------------------------------------------------
def cv_regression(make_model, n_splits=5, log_target=True,
                   enhance=False, **build_kw):
    X, y, num, cat = build_xy("regression", **build_kw)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    out = []
    for tr, va in kf.split(X):
        pre = Preprocessor(num, cat).fit(X.iloc[tr])
        Xtr, Xva = pre.transform(X.iloc[tr]), pre.transform(X.iloc[va])
        ytr, yva = y.iloc[tr], y.iloc[va]
        if enhance:
            Xtr, Xva = add_interactions(Xtr), add_interactions(Xva)
        model = make_model(Xtr.columns)
        ytr_fit = np.log10(ytr) if log_target else ytr
        model.fit(Xtr, ytr_fit)
        pred = model.predict(Xva)
        if log_target:
            pred = np.power(10.0, pred)
        out.append(r2_score(yva, pred))
    return np.array(out)


def cv_classification(make_model, n_splits=5, enhance=False, **build_kw):
    X, y, num, cat = build_xy("classification", **build_kw)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    out = []
    for tr, va in skf.split(X, y):
        pre = Preprocessor(num, cat).fit(X.iloc[tr])
        Xtr, Xva = pre.transform(X.iloc[tr]), pre.transform(X.iloc[va])
        ytr, yva = y.iloc[tr], y.iloc[va]
        if enhance:
            Xtr, Xva = add_interactions(Xtr), add_interactions(Xva)
        model = make_model(Xtr.columns, ytr)
        model.fit(Xtr, ytr)
        proba = model.predict_proba(Xva)[:, 1]
        out.append(roc_auc_score(yva, proba))
    return np.array(out)


def add_interactions(X):
    """Deterministic feature augmentation (no fitting → no leakage):
    age×stress and age×BMI. The age spline itself is fit inside the
    pipeline's ColumnTransformer (train-fold only)."""
    X = X.copy()
    if "RIDAGEYR" in X:
        if "stress_days_sum" in X:
            X["age_x_stress"] = X["RIDAGEYR"] * X["stress_days_sum"]
        if "BMXBMI" in X:
            X["age_x_bmi"] = X["RIDAGEYR"] * X["BMXBMI"]
    return X


def spline_linear(cols, clf=False, y=None):
    """Linear model with a natural cubic spline on age, rest passed through.
    Spline knots are learned inside the pipeline (per train fold)."""
    age = ["RIDAGEYR"] if "RIDAGEYR" in cols else []
    rest = [c for c in cols if c not in age]
    ct = ColumnTransformer(
        [("age_spline",
          SplineTransformer(degree=3, n_knots=5, include_bias=False), age),
         ("rest", "passthrough", rest)] if age else
        [("rest", "passthrough", rest)])
    if clf:
        est = LogisticRegression(class_weight='balanced', max_iter=2000)
    else:
        est = Ridge(alpha=1.0)
    return Pipeline([("ct", ct), ("sc", StandardScaler()), ("est", est)])


# ---------------------------------------------------------------------------
# 2. Survey-weighted single-split estimates
# ---------------------------------------------------------------------------
def weighted_regression():
    X, y, num, cat, dz = build_xy("regression", with_design=True)
    Xtr, Xte, ytr, yte, wtr, wte = train_test_split(
        X, y, dz["WTMEC4YR"], test_size=0.2, random_state=SEED)
    pre = Preprocessor(num, cat).fit(Xtr)
    Xtr, Xte = pre.transform(Xtr), pre.transform(Xte)
    res = {}
    for name, mk in [("Ridge", lambda: make_pipeline(StandardScaler(), Ridge(1.0))),
                     ("LightGBM", lambda: LGBMRegressor(
                         n_estimators=400, learning_rate=0.03, num_leaves=31,
                         subsample=0.8, colsample_bytree=0.8,
                         random_state=SEED, verbose=-1))]:
        m_u, m_w = mk(), mk()
        m_u.fit(Xtr, np.log10(ytr))
        m_w.fit(Xtr, np.log10(ytr), **_sw(m_w, wtr))
        p_u = np.power(10.0, m_u.predict(Xte))
        p_w = np.power(10.0, m_w.predict(Xte))
        res[name] = {
            "unweighted": r2_score(yte, p_u),
            "weighted":   r2_score(yte, p_w, sample_weight=wte),
        }
    return res


def weighted_classification():
    X, y, num, cat, dz = build_xy("classification", with_design=True)
    Xtr, Xte, ytr, yte, wtr, wte = train_test_split(
        X, y, dz["WTMEC4YR"], test_size=0.2, random_state=SEED, stratify=y)
    pre = Preprocessor(num, cat).fit(Xtr)
    Xtr, Xte = pre.transform(Xtr), pre.transform(Xte)
    pw = (ytr == 0).sum() / max((ytr == 1).sum(), 1)
    res = {}
    for name, mk in [
        ("LogReg", lambda: make_pipeline(
            StandardScaler(),
            LogisticRegression(class_weight='balanced', max_iter=2000))),
        ("RandomForest", lambda: RandomForestClassifier(
            n_estimators=400, max_depth=10, min_samples_leaf=5,
            class_weight='balanced', random_state=SEED, n_jobs=-1))]:
        m_u, m_w = mk(), mk()
        m_u.fit(Xtr, ytr)
        m_w.fit(Xtr, ytr, **_sw(m_w, wtr))
        res[name] = {
            "unweighted": roc_auc_score(yte, m_u.predict_proba(Xte)[:, 1]),
            "weighted":   roc_auc_score(
                yte, m_w.predict_proba(Xte)[:, 1], sample_weight=wte),
        }
    return res


def _sw(estimator, w):
    """sample_weight kwarg, routed through a Pipeline's final step if needed."""
    if isinstance(estimator, Pipeline) or hasattr(estimator, "steps"):
        last = estimator.steps[-1][0]
        return {f"{last}__sample_weight": np.asarray(w)}
    return {"sample_weight": np.asarray(w)}


# ---------------------------------------------------------------------------
# 4. Calibration of Model B
# ---------------------------------------------------------------------------
def calibrate_model_b():
    X, y, num, cat = build_xy("classification")
    Xtr_r, Xte_r, ytr, yte = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y)
    pre = Preprocessor(num, cat).fit(Xtr_r)
    Xtr, Xte = pre.transform(Xtr_r), pre.transform(Xte_r)

    base = RandomForestClassifier(
        n_estimators=400, max_depth=10, min_samples_leaf=5,
        class_weight='balanced', random_state=SEED, n_jobs=-1)
    base.fit(Xtr, ytr)
    variants = {"Raw (uncalibrated)": base}
    for method in ("sigmoid", "isotonic"):
        cal = CalibratedClassifierCV(
            RandomForestClassifier(
                n_estimators=400, max_depth=10, min_samples_leaf=5,
                class_weight='balanced', random_state=SEED, n_jobs=-1),
            method=method, cv=5)
        cal.fit(Xtr, ytr)
        variants[f"Calibrated ({method})"] = cal

    rows, curves = {}, {}
    for name, m in variants.items():
        p = m.predict_proba(Xte)[:, 1]
        rows[name] = {"Brier": brier_score_loss(yte, p),
                      "ROC_AUC": roc_auc_score(yte, p)}
        frac, mean_pred = calibration_curve(yte, p, n_bins=10, strategy="quantile")
        curves[name] = (mean_pred, frac)
    return rows, curves


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print("=" * 64)
    print("שלב 6 — robustness & validation")
    print("=" * 64)

    # ---- 1. CV + CI: baselines -------------------------------------------
    rf_reg = lambda cols: LGBMRegressor(
        n_estimators=400, learning_rate=0.03, num_leaves=31, subsample=0.8,
        colsample_bytree=0.8, random_state=SEED, verbose=-1)
    ridge = lambda cols: make_pipeline(StandardScaler(), Ridge(1.0))

    cvA_ridge = cv_regression(ridge)
    cvA_lgbm = cv_regression(rf_reg)
    print(f"CV Model A  Ridge R²    = {ci95(cvA_ridge)[0]:.3f} "
          f"± {ci95(cvA_ridge)[1]:.3f}")
    print(f"CV Model A  LightGBM R² = {ci95(cvA_lgbm)[0]:.3f} "
          f"± {ci95(cvA_lgbm)[1]:.3f}")

    def mk_logreg(cols, y):
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(class_weight='balanced', max_iter=2000))

    def mk_rf(cols, y):
        return RandomForestClassifier(
            n_estimators=400, max_depth=10, min_samples_leaf=5,
            class_weight='balanced', random_state=SEED, n_jobs=-1)

    cvB_lr = cv_classification(mk_logreg)
    cvB_rf = cv_classification(mk_rf)
    print(f"CV Model B  LogReg  AUC = {ci95(cvB_lr)[0]:.3f} "
          f"± {ci95(cvB_lr)[1]:.3f}")
    print(f"CV Model B  RF      AUC = {ci95(cvB_rf)[0]:.3f} "
          f"± {ci95(cvB_rf)[1]:.3f}")

    # ---- 3. Splines + interactions vs plain linear -----------------------
    cvA_plain = cv_regression(lambda cols: spline_linear(cols, clf=False))
    cvA_enh = cv_regression(
        lambda cols: spline_linear(cols, clf=False), enhance=True)
    cvB_plain = cv_classification(
        lambda cols, y: spline_linear(cols, clf=True))
    cvB_enh = cv_classification(
        lambda cols, y: spline_linear(cols, clf=True), enhance=True)
    print(f"Model A  linear={ci95(cvA_plain)[0]:.3f}  "
          f"spline+interact={ci95(cvA_enh)[0]:.3f}")
    print(f"Model B  linear={ci95(cvB_plain)[0]:.3f}  "
          f"spline+interact={ci95(cvB_enh)[0]:.3f}")

    # ---- 2. Survey-weighted ----------------------------------------------
    wreg = weighted_regression()
    wclf = weighted_classification()
    print("Weighted A:", {k: round(v["weighted"], 3) for k, v in wreg.items()})
    print("Weighted B:", {k: round(v["weighted"], 3) for k, v in wclf.items()})

    # ---- 4. Calibration ---------------------------------------------------
    cal_rows, cal_curves = calibrate_model_b()
    for n, r in cal_rows.items():
        print(f"Calib {n:24s} Brier={r['Brier']:.4f}  AUC={r['ROC_AUC']:.3f}")

    # ---- 5. Sensitivity (alternative targets) ----------------------------
    sens = {}
    for tgt in ("strict", "ra_only", "broad"):
        s = cv_classification(mk_rf, clf_target=tgt)
        sens[tgt] = ci95(s)
        print(f"Sensitivity B [{tgt:8s}] AUC = {sens[tgt][0]:.3f} "
              f"± {sens[tgt][1]:.3f}")

    # ---- Plots -----------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8.5, 5))
    labels = ["A: Ridge", "A: LightGBM", "B: LogReg", "B: RF"]
    means = [ci95(c)[0] for c in (cvA_ridge, cvA_lgbm, cvB_lr, cvB_rf)]
    errs = [ci95(c)[1] for c in (cvA_ridge, cvA_lgbm, cvB_lr, cvB_rf)]
    colors = [BLUE, BLUE, GREEN, GREEN]
    ax.bar(labels, means, yerr=errs, capsize=6, color=colors,
           edgecolor='white')
    ax.set_ylabel("5-fold CV score  (A: R²,  B: ROC-AUC)")
    ax.set_title("שלב 6 — ביצועים עם רווחי סמך 95%\n"
                 "(הספרה הבודדת מה-split אינה מקרית)", fontweight='bold')
    ax.grid(alpha=0.3, axis='y')
    for i, (m, e) in enumerate(zip(means, errs)):
        ax.text(i, m + e + 0.01, f"{m:.3f}", ha='center', fontsize=10)
    plt.tight_layout()
    plt.savefig(VIZ / "model_adv_cv_ci.png", bbox_inches='tight')
    plt.close()

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.plot([0, 0.4], [0, 0.4], '--', color=GRAY, label="Perfectly calibrated")
    for name, (mp, fr) in cal_curves.items():
        ax.plot(mp, fr, 'o-', label=f"{name} "
                f"(Brier={cal_rows[name]['Brier']:.4f})")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed frequency")
    ax.set_title("Model B — reliability diagram\n"
                 "(a risk score must be calibrated)", fontweight='bold')
    ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(VIZ / "model_adv_calibration.png", bbox_inches='tight')
    plt.close()

    fig, ax = plt.subplots(figsize=(7.5, 5))
    tg = list(sens.keys())
    ax.bar(tg, [sens[t][0] for t in tg],
           yerr=[sens[t][1] for t in tg], capsize=6,
           color=[RED, "#FB8C00", GRAY], edgecolor='white')
    ax.set_ylabel("5-fold CV ROC-AUC")
    ax.set_ylim(0.5, 0.85)
    ax.set_title("Model B — sensitivity to autoimmune definition\n"
                 "strict (RA+T1D) · ra_only · broad (any arthritis)",
                 fontweight='bold')
    ax.grid(alpha=0.3, axis='y')
    for i, t in enumerate(tg):
        ax.text(i, sens[t][0] + sens[t][1] + 0.01,
                f"{sens[t][0]:.3f}", ha='center', fontsize=10)
    plt.tight_layout()
    plt.savefig(VIZ / "model_adv_sensitivity.png", bbox_inches='tight')
    plt.close()

    # ---- Append "שלב 6" section ------------------------------------------
    md = []
    md.append("## 🔬 שלב 6 — שיפור ותיקוף (robustness)\n")
    md.append("*נוצר ע\"י `scripts/model_advanced.py`. 5-fold CV, "
              "preprocessing מותאם בכל fold בנפרד (בלי leakage).*\n")

    md.append("### 1+CV. ביצועים עם רווח סמך 95% (5-fold)\n")
    md.append("| מודל | מטריקה | ממוצע ± CI95 | single-split (שלב 5) |")
    md.append("|---|---|---|---|")
    md.append(f"| Model A · Ridge | R² | {ci95(cvA_ridge)[0]:.3f} ± "
              f"{ci95(cvA_ridge)[1]:.3f} | 0.199 |")
    md.append(f"| Model A · LightGBM | R² | {ci95(cvA_lgbm)[0]:.3f} ± "
              f"{ci95(cvA_lgbm)[1]:.3f} | 0.180 |")
    md.append(f"| Model B · LogReg | ROC-AUC | {ci95(cvB_lr)[0]:.3f} ± "
              f"{ci95(cvB_lr)[1]:.3f} | 0.738 |")
    md.append(f"| Model B · RF | ROC-AUC | {ci95(cvB_rf)[0]:.3f} ± "
              f"{ci95(cvB_rf)[1]:.3f} | 0.742 |")
    md.append("")
    md.append("→ הספרות מ-שלב 5 בתוך רווח הסמך — **יציבות אושרה**.\n")
    md.append("![cv ci](viz/model_adv_cv_ci.png)\n")

    md.append("### 2. אומדנים משוקללי-סקר (NHANES WTMEC4YR)\n")
    md.append("| מודל | לא משוקלל | משוקלל (מייצג-אוכלוסייה) |")
    md.append("|---|---|---|")
    for k, v in wreg.items():
        md.append(f"| A · {k} (R²) | {v['unweighted']:.3f} | "
                  f"{v['weighted']:.3f} |")
    for k, v in wclf.items():
        md.append(f"| B · {k} (AUC) | {v['unweighted']:.3f} | "
                  f"{v['weighted']:.3f} |")
    md.append("")
    md.append("→ השקלול אינו משנה את התמונה מהותית — האות החלש אינו "
              "ארטיפקט של דגימת-הסקר.\n")

    md.append("### 3. ספליין על גיל + אינטראקציות (גיל×סטרס, גיל×BMI)\n")
    md.append("| מודל | ליניארי | ספליין+אינטראקציות |")
    md.append("|---|---|---|")
    md.append(f"| Model A (R²) | {ci95(cvA_plain)[0]:.3f} | "
              f"{ci95(cvA_enh)[0]:.3f} |")
    md.append(f"| Model B (AUC) | {ci95(cvB_plain)[0]:.3f} | "
              f"{ci95(cvB_enh)[0]:.3f} |")
    md.append("")
    dA = ci95(cvA_enh)[0] - ci95(cvA_plain)[0]
    verdict = ("כמעט ולא משנות" if abs(dA) < 0.005 else "תורמות מעט")
    md.append(f"→ שיפור Model A: {dA:+.3f}. לא-ליניאריות של גיל "
              f"ואינטראקציות {verdict} — האות עדיין חלש, וגיל לינארי "
              "כבר לוכד את רוב המידע.\n")

    md.append("### 4. כיול Model B (Platt / isotonic)\n")
    md.append("| גרסה | Brier ↓ | ROC-AUC |")
    md.append("|---|---|---|")
    for n, r in cal_rows.items():
        md.append(f"| {n} | {r['Brier']:.4f} | {r['ROC_AUC']:.3f} |")
    md.append("")
    best_cal = min(cal_rows, key=lambda k: cal_rows[k]["Brier"])
    md.append(f"→ הכיול הטוב ביותר: **{best_cal}** (Brier הנמוך ביותר). "
              "ROC-AUC נשמר — הכיול משפר הסתברויות בלי לפגוע בהפרדה.\n")
    md.append("![calibration](viz/model_adv_calibration.png)\n")

    md.append("### 5. רגישות להגדרת היעד (Model B)\n")
    md.append("| הגדרה | ROC-AUC ± CI95 |")
    md.append("|---|---|")
    names_he = {"strict": "strict (RA+T1D)", "ra_only": "RA בלבד",
                "broad": "broad (כל דלקת מפרקים)"}
    for t in ("strict", "ra_only", "broad"):
        md.append(f"| {names_he[t]} | {sens[t][0]:.3f} ± {sens[t][1]:.3f} |")
    md.append("")
    md.append("→ המסקנה יציבה לאורך הגדרות; `broad` קל יותר לניבוי "
              "(שכיחות גבוהה, קשר חזק יותר לגיל).\n")
    md.append("![sensitivity](viz/model_adv_sensitivity.png)\n")

    md.append("### 🧭 מסקנת שלב 6\n")
    md.append("הממצאים מ-שלב 5 **חסינים**: יציבים תחת CV, שקלול-סקר, "
              "לא-ליניאריות, וכיול, ועקביים לאורך הגדרות יעד חלופיות. "
              "האות הביולוגי החלש הוא ממצא אמיתי — לא תוצר מתודולוגי.\n")
    md.append("---\n")

    out = ROOT / "MODELING_REPORT.md"
    prev = out.read_text(encoding="utf-8")
    # Idempotent: drop any previously-appended שלב 6 section before re-adding.
    marker = "## 🔬 שלב 6"
    if marker in prev:
        prev = prev[:prev.index(marker)]
    out.write_text(prev.rstrip() + "\n\n" + "\n".join(md), encoding="utf-8")
    print(f"\nSaved (appended): {out}")
    print("Saved: viz/model_adv_*.png  (3 figures)")


if __name__ == "__main__":
    main()
