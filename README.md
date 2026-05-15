# 🧬 NHANES — סטרס, טלומרים ואוטואימוניות

ניתוח נתונים על **7,827 משתתפי NHANES 1999–2002**: איך סטרס ומצבים
אוטואימוניים מתבטאים באורך הטלומר — וכמה מזה באמת ניתן לנבא.

> **המסקנה בקצרה:** האות הביולוגי קיים אך חלש. הגיל שולט בכול;
> תרומת הטלומר לניבוי סיכון אוטואימוני כמעט אפסית. R² נמוך הוא
> *הממצא* — לא כשל. המטרה הייתה מדידה כנה, לא מקסום מטריקה.

## 🔬 שני מודלים על אותו דאטה

| | מודל | יעד | תוצאה |
|---|---|---|---|
| **A** | רגרסיה | אורך טלומר (T/S) | R² = 0.199 (Ridge); 0.055 בלי גיל |
| **B** | סיווג | סיכון אוטואימוני (RA/T1D, 6.4%) | ROC-AUC = 0.742; Δ טלומר ≈ 0.000 |
| **C** | סיווג | סוכרת (`DIQ010`, 9.5%) | ROC-AUC ≈ 0.81 — **בקרת-חיוב** |

**Model C כבקרת-חיוב:** אותו צינור בדיוק מנבא סוכרת הרבה יותר טוב
מאוטואימוניות (0.81 מול 0.74) — הוכחה שהאות החלש בטלומר/אוטואימוניות
הוא ממצא אמיתי, לא כשל מתודולוגי.

תוקף בשלב 6: 5-fold CV + CI95, שקלול-סקר NHANES (WTMEC4YR),
ספליין-גיל + אינטראקציות, כיול (Brier 0.114→0.057), ורגישות
להגדרות יעד — **הממצא חסין**.

## 📁 מבנה

```
raw_data/   קבצי XPT מ-CDC (לא ב-git — מתחדש ע"י download_nhanes.py)
data/       נתונים מעובדים (nhanes_merged.parquet, 7,827 × 35)
scripts/    download · merge · eda · model_regression
            · model_classification · model_diabetes · model_advanced
            · export_models · common
viz/        16 ויזואליזציות
docs/       דף נחיתה Vanilla JS (GitHub Pages)
*.md        CLAUDE · Plan · WORK_LOG · EDA_REPORT · MODELING_REPORT
```

## ▶️ שחזור מקצה לקצה

```powershell
cd "D:\...\nhanes-telomere-autoimmune"
py -3 scripts/download_nhanes.py        # מוריד 16 קבצי XPT
py -3 scripts/merge_nhanes.py           # → data/nhanes_merged.parquet
py -3 scripts/eda.py                    # → EDA_REPORT.md + viz
py -3 scripts/model_regression.py       # Model A
py -3 scripts/model_classification.py   # Model B
py -3 scripts/model_diabetes.py         # Model C (בקרת-חיוב)
py -3 scripts/model_advanced.py         # שלב 6 — תיקוף
py -3 scripts/export_models.py          # → docs/model.json (A+B+C)
```

**Stack:** Python · pandas · scikit-learn · LightGBM · matplotlib.

## 🌐 דף הנחיתה + מנבא אינטראקטיבי

`docs/` עצמאי לחלוטין (ללא תלויות, ללא שרת):
- `index.html` — סיפור המחקר + 8 ויזואליזציות
- `app.html` — **מנבא client-side**: `export_models.py` מקפיא את
  Ridge (A) ו-LogReg+Platt (B + C סוכרת) ל-`model.json`; `infer.js` משחזר את
  ה-preprocessing וה-dot-product. **פאריטי מול sklearn ≤ 2.2e-16**
  על 424 מקרים. הזינו פרופיל → אומדן טלומר + ציון סיכון, עם
  אי-ודאות גלויה (זה לא כלי אבחון).

לפריסה: GitHub → **Settings → Pages → Source: branch `main`,
תיקייה `/docs`**.

## 📊 מקור הנתונים

CDC / NCHS — [NHANES](https://www.cdc.gov/nchs/nhanes/) 1999–2002.
נתונים פומביים וחינמיים. מחזורים אלה הם היחידים עם מדידת טלומר.
