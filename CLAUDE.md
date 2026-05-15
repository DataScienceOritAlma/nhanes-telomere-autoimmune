# CLAUDE.md — הנחיות לעבודה עם Claude בפרוייקט NHANES Telomere–Autoimmune

## מה הפרוייקט

**שאלת המחקר:**
*איך סטרס + מצבים אוטואימוניים מתבטאים באורך הטלומר — והאם אפשר לנבא סיכון אוטואימוני מאותם נתונים?*

**שני מודלים מקבילים על אותו דאטה:**
- **מודל A — רגרסיה:** ניבוי אורך טלומר (T/S ratio) מנתוני אורח חיים, סטרס ומחלות
- **מודל B — סיווג:** הערכת סיכון למצב אוטואימוני מאותם פיצ'רים + טלומר

**רקע ביולוגי:**
- סטרס כרוני → קורטיזול גבוה → ירידה ב-טלומראז → קיצור טלומרים מואץ
- טלומרים קצרים → מסומנים כתאים זקנים → דיסרגולציה חיסונית → סיכון אוטואימוני מוגבר
- מחלות אוטואימוניות (RA, SLE, MS, Hashimoto) ידועות כקשורות לטלומרים קצרים

## דאטה: NHANES (National Health and Nutrition Examination Survey)

**מקור:** CDC / NCHS — חינמי, פומבי, ללא בקשת אישור.

**מחזורים רלוונטיים:** 1999-2000 ו-2001-2002 — היחידים עם מדידות טלומרים.

**גודל צפוי:** ~7,800 משתתפים אחרי איחוד הקבצים.

**קבצים נדרשים:**
- **TELO_A, TELO_B** — אורך טלומר (T/S ratio)
- **DEMO, DEMO_B** — דמוגרפיה (גיל, מין, מוצא, השכלה, הכנסה)
- **MCQ, MCQ_B** — מצבים רפואיים (כולל אוטואימוניים: דלקת מפרקים, בלוטת תריס, פסוריאזיס)
- **BMX, BMX_B** — מדידות גוף (BMI כפרוקסי ל-allostatic load)
- **SMQ, SMQ_B** — עישון
- **ALQ, ALQ_B** — צריכת אלכוהול
- **HSQ, HSQ_B** — מצב בריאות עצמי (פרוקסי לסטרס)
- **SLD, SLQ** — שינה (פרוקסי לסטרס) — זמין רק במחזורים מאוחרים יותר

**שפה:** Python, pandas, scikit-learn — אותו stack כמו פרוייקט i24.

## מבנה תיקיות

```
nhanes-telomere-autoimmune/
├── raw_data/        # קבצי XPT המקוריים מ-CDC
├── data/            # דאטה מעובד (parquet/csv/xlsx)
├── scripts/         # סקריפטים: download, EDA, model_*, train_*
├── notebooks/       # ניתוחים אינטראקטיביים (אופציונלי)
├── docs/            # דף נחיתה Vanilla JS לפריסה ב-GitHub Pages
├── CLAUDE.md        # המסמך הזה
├── README.md        # סקירה כללית
├── Plan.md          # תוכנית עבודה מתעדכנת
└── WORK_LOG.md      # לוג כרונולוגי של מה שנעשה
```

## כללי עבודה (זהים ל-i24)

### תיעוד — חובה בכל שינוי
1. **`WORK_LOG.md`** — עדכון בכל שלב שמסתיים, עם תאריך, מה נעשה, ותוצאות מספריות
2. **`Plan.md`** — סימון ✅ במשימות שהושלמו, עדכון כיוון
3. **`CLAUDE.md`** — עדכון כשמתווספים קבצים, החלטות ארכיטקטורה, או כלים חדשים

### שפה
- כל הקבצים בעברית (חוץ מקוד Python)
- תיעוד קצר וממוקד — לא רומן, רק מה שצריך לדעת

### הרצת קוד
```powershell
cd "D:\Users\user\Desktop\Claude\projects\nhanes-telomere-autoimmune"
py -3 scripts/download_nhanes.py
py -3 scripts/eda.py
py -3 scripts/model_regression.py
py -3 scripts/model_classification.py
```

### חבילות נדרשות (זמינות מ-i24)
`pandas`, `numpy`, `scikit-learn`, `matplotlib`, `xgboost`, `lightgbm`, `catboost`

### חבילות נוספות שייתכן ונצטרך
- `pyreadstat` (לקריאת XPT — חלופה ל-pd.read_sas)
- `imbalanced-learn` (אם סיווג אוטואימוני יהיה class-imbalanced)
- `shap` (להסברתיות)

## סטטוס נוכחי (מעודכן 2026-05-15)
- שלב הקמה: **הושלם** ✅
- הורדת דאטה + איחוד: **הושלם** ✅ — `data/nhanes_merged.parquet` (7,827 × 35,
  כולל survey weights WTMEC4YR/SDMVPSU/SDMVSTRA)
- EDA: **הושלם** ✅ — `EDA_REPORT.md` (גיל↔טלומר r = −0.396)
- מידול: **הושלם** ✅ — Model A R²=0.199 (Ridge), Model B ROC-AUC=0.742 (RF);
  `MODELING_REPORT.md`. הטלומר כמעט לא מוסיף ערך ניבויי מעבר לגיל.
- שלב 6 (תיקוף): **הושלם** ✅ — CV±CI, שקלול-סקר, ספליין/אינטראקציות, כיול
  (Brier 0.114→0.057), רגישות. הממצאים חסינים. ראה `model_advanced.py`.
- שלב 7 (דף נחיתה): **הושלם** ✅ — `docs/` Vanilla JS RTL עצמאי.
- שלב 8 (אפליקציית מנבא): **הושלם** ✅ — `export_models.py`→`model.json`,
  `infer.js`+`app.js`+`app.html`.
- שלב 9 (Model C — סוכרת): **הושלם** ✅ — `model_diabetes.py`, task
  `diabetes` ב-`common.py`, כרטיס שלישי באפליקציה. ROC-AUC≈0.82
  (בקרת-חיוב: ≫ Model B 0.74, אותו צינור). פאריטי A+B+C ≤2.8e-16
  (633 מקרים).
- **הפרויקט חי** — 9 שלבים, נדחף ל-GitHub, Pages פעיל. ראה `Plan.md`.

**קובצי מידול:** `scripts/common.py` (מודול משותף — impute train-only +
חוקי leakage + survey design), `scripts/model_regression.py`,
`scripts/model_classification.py`, `scripts/model_advanced.py` (שלב 6).

## הבדלים מ-i24 לזכור
| היבט | i24 | NHANES |
|---|---|---|
| תחום | מדיה / שיווק | בריאות / מחקר ביולוגי |
| Target | רייטינג (continuous, 0-3) | טלומר (continuous, 0.5-2.0) + autoimmune (binary) |
| גודל | 10K שורות × 34 פיצ'רים | ~7K שורות × 50-80 פיצ'רים |
| מקור הרעש | רעש מדידה של פאנל + drift אירועים | רעש מדידה ביולוגי + variance גנטי |
| R² צפוי | 0.60 | 0.15-0.30 (האות חלש יותר — זו האמת הביולוגית) |
| ערך עסקי | החלטות לוז וההכנסות | תובנות בריאות + מודעות |
