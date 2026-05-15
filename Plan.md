# 🗺️ Plan — NHANES Telomere–Autoimmune

תוכנית עבודה מתעדכנת. ✅ = הושלם · 🔄 = בתהליך · ⏳ = ממתין.

---

## שלב 1 — הקמה ✅
- [x] מבנה תיקיות
- [x] CLAUDE.md / README

## שלב 2 — הורדת דאטה ✅
- [x] `download_nhanes.py` — 16 קבצי XPT (CDC, מחזורים A+B)

## שלב 3 — איחוד ✅
- [x] `merge_nhanes.py` — `data/nhanes_merged.parquet` (7,827 × 31)
- [x] הנדסת פיצ'רים: autoimmune_strict/broad, t1d_likely, stress_days_sum

## שלב 4 — EDA ✅
- [x] `eda.py` → `EDA_REPORT.md` + 4 ויזואליזציות
- [x] ממצא: גיל↔טלומר r = −0.396 (מנבא דומיננטי)

## שלב 5 — מידול ✅
- [x] `common.py` — מודול משותף (impute train-only, leakage, one-hot)
- [x] Model A — רגרסיה (`model_regression.py`): R² = 0.199 (Ridge)
- [x] Model B — סיווג (`model_classification.py`): ROC-AUC = 0.742 (RF)
- [x] Ablations: ללא-גיל (שני המודלים), ללא-טלומר (Model B)
- [x] `MODELING_REPORT.md` + 6 ויזואליזציות

## שלב 6 — שיפור ותיקוף ✅
- [x] NHANES **survey weights** (WTMEC4YR) — אומדנים מייצגי-אוכלוסייה
- [x] אינטראקציות: גיל×סטרס, גיל×BMI; ספליין טבעי על גיל
- [x] כיול Model B (Platt/isotonic) — Brier 0.114 → 0.057
- [x] 5-fold CV + CI95 — הספרות מ-שלב 5 בתוך הרווח (יציבות)
- [x] רגישות: strict / RA-only / broad — מסקנה עקבית
- [x] `scripts/model_advanced.py` + 3 ויזואליזציות; "שלב 6" ב-MODELING_REPORT.md

## שלב 7 — דף נחיתה (docs/) ✅
- [x] Vanilla JS, עברית RTL — `docs/index.html` + `style.css` + `script.js`
- [x] 8 ויזואליזציות מסופרות בנרטיב; widget אבלציית-גיל אינטראקטיבי
- [x] `docs/assets/` עצמאי (13 PNG) — `/docs` נפרס ישירות

## שלב 8 — אפליקציית מנבא (client-side) ✅
- [x] `scripts/export_models.py` → `docs/model.json` (Ridge A + LogReg+Platt B)
- [x] `docs/infer.js` — מנוע inference טהור, משחזר את `Preprocessor`
- [x] `docs/app.html` + `app.js` — טופס אינטראקטיבי, שרשור A→B
- [x] **פאריטי מוכח:** JS↔sklearn ≤ 2.2e-16 על 424 מקרים
- [x] קישור מ-`index.html` (nav + CTA)

## שלב 9 — Model C: ניבוי סוכרת ✅
- [x] `common.py` task=`diabetes` (DIQ010==1 vs 2; DIQ*/t1d/autoimmune מוסרים)
- [x] `scripts/model_diabetes.py` — ROC/PR, אבלציות, importance, 3 viz,
      סעיף מסודר ב-MODELING_REPORT (לפני מסקנות-על)
- [x] בקרת-חיוב: ROC-AUC≈0.82 (>> Model B 0.74) — אותו צינור, אות חזק
- [x] `model.json` כולל `modelC`; כרטיס סוכרת באפליקציה (שרשור A→C)
- [x] **פאריטי A+B+C:** JS↔sklearn ≤ 2.8e-16 על 633 מקרים

## פריסה
- [x] נדחף ל-GitHub: `github.com/DataScienceOritAlma/nhanes-telomere-autoimmune`
- [x] GitHub Pages פעיל — האתר חי
      (`https://datascienceoritalma.github.io/nhanes-telomere-autoimmune/`)

---

**עיקרון מנחה:** האות הביולוגי חלש מהותית. המטרה — מדידה *כנה* של הקשר
סטרס→טלומר→אוטואימוניות, לא מקסום מטריקה. R² נמוך הוא תוצאה לגיטימית.
