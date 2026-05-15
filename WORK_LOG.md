# 📋 WORK_LOG — NHANES Telomere–Autoimmune

לוג כרונולוגי. הרשומה החדשה ביותר למעלה.

---

## 2026-05-15 — שלב 9: Model C — ניבוי סוכרת (בקרת-חיוב)

**מה נעשה:**
- `common.py`: task=`diabetes` — יעד `DIQ010==1` מול `==2`; שורות
  borderline(3)/refused/DK הוסרו (n≈7,713). Leakage: DIQ010/040Q/050,
  t1d_likely, autoimmune_strict/broad — כולם מוסרים (autoimmune מכיל
  t1d_likely שנבנה מ-DIQ010).
- `scripts/model_diabetes.py` — מבנה זהה ל-Model B (split מרובד,
  impute על train, מודלים מאוזנים, ROC+PR, אבלציות טלומר/גיל,
  importance). 3 viz `model_c_*`; `insert_section` משבץ את הסעיף
  בסדר הנכון (Model C לפני "מסקנות-על", idempotent).
- `export_models.py` — `modelC` (LogReg מאוזן + Platt) ל-`model.json`.
- אפליקציה — כרטיס שלישי "סיכון סוכרת", שרשור A→C (טלומר חזוי כפיצ'ר);
  disclaimer עודכן למסגור בקרת-החיוב.

**תוצאות מספריות (test):**
- LogReg ROC-AUC=**0.810**, PR-AUC=0.292 (base 0.095); RF 0.801; LGBM 0.774.
- ללא טלומר: ≈ ללא שינוי. ללא גיל: 0.780 (BMI/היקף נושאים הרבה).
- CV (export): ROC-AUC=**0.818**.
- **השוואה מרכזית:** Model C (0.81) ≫ Model B (0.74) — *אותו צינור*.

**ולידציה:**
- ספק spec: max|spec−sklearn| modelC = 2.78e-16.
- פאריטי JS A+B+C: max abs err = **2.78e-16** על **633 מקרים** → OK.
- שרשור A→B→C שפוי: צעיר-רזה ts=1.197 / אוטו 1.2% / סוכרת 0.9%;
  מבוגר-שמן ts=0.866 / אוטו 11.5% / סוכרת 20.3%. עקבי ביולוגית.

**הערך המדעי:** סוכרת ניתנת לניבוי הרבה יותר טוב — בדיוק כצפוי.
זו הוכחה שהמתודולוגיה תקינה: הצינור *כן* מוצא אות חזק כשהוא קיים,
ולכן האות החלש בטלומר/אוטואימוניות הוא **ממצא אמיתי, לא ארטיפקט**.

---

## 2026-05-15 — שלב 8: אפליקציית מנבא client-side

**מה נעשה:**
- `scripts/export_models.py` — fit סופי על כל הנתונים, ייצוא
  `docs/model.json` (9.5KB): Model A = Ridge על log10(T/S);
  Model B = LogReg מאוזן + שכבת Platt (a,b מ-5-fold CV) להסתברות כנה.
  כולל medians/modes/one-hot layout/scaler — מספיק לשחזור מלא ב-JS.
- `docs/infer.js` — מנוע inference טהור (ללא DOM), משחזר במדויק את
  `common.Preprocessor.transform` ואז scale→dot→link.
- `docs/app.html` + `app.js` — טופס RTL אינטראקטיבי; שרשור:
  Model A מנבא טלומר → מוזן כ-TELOMEAN ל-Model B (כי איש לא יודע T/S).
  פיצ'רים שלא הוזנו → median/mode (נאמן ל-Preprocessor).
- קישור מ-`index.html` (nav + באנר CTA).

**ולידציה (קריטי):**
- ספק מול sklearn: max|spec−sklearn| = **2.2e-16** (196 שורות, פייתון).
- פאריטי JS מול sklearn: max abs error = **2.2e-16** על **424 מקרים**
  (node, שני המודלים) → PARITY OK.
- שרשור A→B שפוי: גיל 25→50→75 ⇒ טלומר 1.197→0.996→0.850;
  סיכון 1.2%→2.9%→18.3% מול base 6.4%. עקבי עם ביולוגיה ועם הניתוח.

**עיקרון:** האפליקציה מריצה את **המודלים האמיתיים** (לא קירוב),
עם disclaimer בולט ואי-ודאות גלויה (±resid_sd, CV R²). יושרה > רושם.

---

## 2026-05-15 — שלב 7: דף נחיתה (docs/)

**מה נעשה:**
- נבנה אתר Vanilla JS בעברית RTL — `docs/index.html` + `style.css`
  (7.7KB) + `script.js` (2.9KB), ללא תלויות חיצוניות.
- נרטיב מלא: שאלת מחקר → שרשרת ביולוגית → דאטה → EDA → Model A/B →
  תיקוף שלב 6 → המסקנה הכנה. 8 ויזואליזציות משולבות בסיפור.
- אינטראקטיביות: scroll-reveal (IntersectionObserver), מוני-מספרים
  מונפשים, ו-widget אבלציית-גיל (R² 0.199↔0.055 בלחיצה).
- `docs/assets/` — 13 PNG מועתקים → `/docs` עצמאי לפריסה ישירה.
- ולידציה: כל 10 ההפניות קיימות, תגיות מאוזנות, אין שגיאות מבנה.

**לפעולת המשתמש:** GitHub → Settings → Pages → Source = branch `/docs`.

**Git:** אותחל repo (branch `main`), נוספו `README.md` + `.gitignore`
(מתעלם מ-`raw_data/` הגדול והמתחדש). Commit ראשוני — 48 קבצים מנוהלים,
0 קבצי raw_data. **נותר למשתמש:** חיבור remote ל-GitHub + הפעלת Pages
(`Source: main /docs`).

**סטטוס פרויקט:** כל 7 השלבים הושלמו. הצינור המלא:
`download → merge → eda → model_regression → model_classification →
model_advanced` + דף נחיתה, הכול תחת git.

---

## 2026-05-15 — שלב 6: שיפור ותיקוף (robustness)

**מה נעשה:**
- הוספת survey weights ל-`merge_nhanes.py` (WTMEC4YR/2YR, SDMVPSU, SDMVSTRA)
  → דאטה 7,827 × 35. `common.py` הורחב: `with_design`, `clf_target`.
- נבנה `scripts/model_advanced.py` — 5 ניתוחי חוסן (CV מותאם בכל fold,
  ללא leakage) + 3 ויזואליזציות + סעיף "שלב 6" ב-`MODELING_REPORT.md`.

**תוצאות מספריות:**

1. **5-fold CV ± CI95:**
   - Model A · Ridge R² = 0.168 ± 0.036 (single-split שלב 5 = 0.199 — בתוך CI)
   - Model A · LightGBM R² = 0.144 ± 0.034
   - Model B · LogReg AUC = 0.757 ± 0.036 | RF AUC = 0.742 ± 0.028
   - → ספרות שלב 5 בתוך הרווח → **יציבות אושרה**.
2. **משוקלל-סקר (WTMEC4YR):** A·Ridge R²=0.157, B·LogReg AUC=0.717 —
   התמונה לא משתנה מהותית (האות החלש אינו ארטיפקט דגימה).
3. **ספליין+אינטראקציות:** Model A 0.167→0.167, Model B 0.759→0.759 —
   **כמעט ללא שינוי** (גיל לינארי כבר לוכד את רוב המידע).
4. **כיול Model B:** Brier 0.1144 (raw) → **0.0569 (sigmoid)** / 0.0574
   (isotonic); ROC-AUC נשמר (~0.74). class_weight ניפח הסתברויות; הכיול תיקן.
5. **רגישות יעד:** strict 0.742 · RA-only 0.743 · broad 0.799 (±CI) —
   מסקנה עקבית; broad קל יותר (שכיחות גבוהה, קשר חזק יותר לגיל).

**מסקנה:** ממצאי שלב 5 **חסינים** — יציבים תחת CV, שקלול, לא-ליניאריות
וכיול, ועקביים לאורך הגדרות יעד. האות החלש הוא ממצא אמיתי, לא תוצר מתודולוגי.

---

## 2026-05-15 — שלב מידול (Model A + Model B)

**מה נעשה:**
- נבנה `scripts/common.py` — מודול משותף לטעינה, ניקוי קודים, imputation
  (median/mode, **fit על train בלבד**), one-hot, והגדרות leakage לכל משימה.
- נבנה `scripts/model_regression.py` (Model A) — ניבוי `TELOMEAN`.
- נבנה `scripts/model_classification.py` (Model B) — סיווג `autoimmune_strict`.
- הופקו 6 ויזואליזציות (`viz/model_a_*`, `viz/model_b_*`) ו-`MODELING_REPORT.md`.

**תוצאות מספריות — Model A (רגרסיה, יעד log10(TELOMEAN), מטריקות בסקאלת T/S):**

| מודל | R² | RMSE | MAE | R² ללא גיל |
|---|---|---|---|---|
| Ridge | 0.199 | 0.246 | 0.181 | 0.055 |
| Lasso | 0.199 | 0.246 | 0.180 | 0.053 |
| RandomForest | 0.187 | 0.248 | 0.184 | 0.059 |
| LightGBM | 0.180 | 0.249 | 0.184 | 0.061 |

→ R²=0.199 (בטווח הצפוי 0.15–0.30). הסרת גיל מפילה ל-~0.055 — **גיל הוא המנבא הדומיננטי**.

**תוצאות מספריות — Model B (סיווג, שכיחות חיובי 6.4%):**

| מודל | ROC-AUC | PR-AUC | ROC ללא טלומר | ROC ללא גיל |
|---|---|---|---|---|
| LogReg | 0.738 | 0.157 | 0.741 | 0.704 |
| RandomForest | 0.742 | 0.157 | 0.742 | 0.685 |
| LightGBM | 0.697 | 0.129 | 0.713 | 0.641 |

→ ROC-AUC הטוב 0.742 (RandomForest). **הסרת `TELOMEAN` ≈0.000 שינוי** —
הטלומר כמעט ולא מוסיף ערך ניבויי מעבר לגיל ולקו-מורבידיות. הסרת גיל מפילה
ל-0.685. PR-AUC 0.157 מול base rate 0.064 (~2.5× מעל אקראי).

**החלטות ארכיטקטורה:**
- מודול משותף `common.py` (שני מודלים, אותו דאטה, חוקי leakage שונים).
- imputation מותאם על train בלבד (מחלקת `Preprocessor`) — בלי דליפת test.
- Model B: הוסרו **כל** עמודות בניית היעד (MCQ190, MCQ160A, t1d_likely,
  DIQ*, autoimmune_broad) — מניעת leakage טריוויאלי.
- imbalance: `class_weight`/`scale_pos_weight` (imblearn/SMOTE לא מותקן ולא נדרש).
- `shap` לא מותקן → permutation importance במקום (model-agnostic, כן).

**מסקנה מדעית:** האות הביולוגי חלש אך אמיתי. גיל שולט בשני המודלים;
תרומת הטלומר לניבוי אוטואימוניות זניחה. R² נמוך ו-AUC צנוע הם *הממצא*, לא כשל.

---

## 2026-05-14 — הקמה, הורדה, איחוד, EDA

- מבנה תיקיות נוצר.
- `scripts/download_nhanes.py` — הורדת 16 קבצי XPT (TELO/DEMO/MCQ/BMX/SMQ/ALQ/DIQ/HSQ, מחזורים A+B).
- `scripts/merge_nhanes.py` — איחוד ל-`data/nhanes_merged.parquet` (7,827 × 31).
  הנדסת פיצ'רים: `autoimmune_strict/broad`, `t1d_likely`, `stress_days_sum`.
- `scripts/eda.py` — `EDA_REPORT.md` + 4 ויזואליזציות.
  ממצא מפתח: קורלציה גיל↔טלומר = −0.396.
