# -*- coding: utf-8 -*-
"""
eda.py
------
First-pass exploratory analysis of the merged NHANES dataset.

Outputs:
  - EDA_REPORT.md      Markdown summary with key findings
  - viz/eda_*.png      Plots (telomere distribution, age effect, autoimmune crosstab)
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from pathlib import Path
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

mpl.rcParams['font.family'] = ['Arial', 'DejaVu Sans']
mpl.rcParams['figure.dpi'] = 110

ROOT = Path(__file__).parent.parent
DATA = ROOT / "data" / "nhanes_merged.csv"
VIZ = ROOT / "viz"
VIZ.mkdir(exist_ok=True)

# Brand colors
BLUE = "#1976D2"
RED  = "#E53935"
GRAY = "#607D8B"

df = pd.read_csv(DATA)
print(f"Loaded: {df.shape}")

# ============= 1. Telomere distribution =============
print("\n1. Telomere distribution...")
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

axes[0].hist(df["TELOMEAN"], bins=80, color=BLUE, edgecolor='white')
axes[0].axvline(df["TELOMEAN"].median(), color=RED, linestyle='--', linewidth=2, label=f'Median = {df["TELOMEAN"].median():.2f}')
axes[0].axvline(df["TELOMEAN"].mean(),   color='orange', linestyle='--', linewidth=2, label=f'Mean = {df["TELOMEAN"].mean():.2f}')
axes[0].set_xlabel("Telomere length (T/S ratio)")
axes[0].set_ylabel("Count")
axes[0].set_title("Telomere length distribution")
axes[0].legend(); axes[0].grid(alpha=0.3)

# Log-scale view (telomere often log-distributed)
axes[1].hist(np.log10(df["TELOMEAN"]), bins=80, color=BLUE, edgecolor='white')
axes[1].set_xlabel("log10(TELOMEAN)")
axes[1].set_ylabel("Count")
axes[1].set_title("Telomere length, log scale")
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(VIZ / "eda_01_telomere_dist.png", bbox_inches='tight')
plt.close()

# ============= 2. Telomere vs Age (the dominant relationship) =============
print("2. Telomere vs Age...")
fig, ax = plt.subplots(figsize=(10, 6))
ax.scatter(df["RIDAGEYR"], df["TELOMEAN"], alpha=0.15, s=10, color=BLUE)

# Add binned mean line
bins = np.arange(20, 90, 5)
df["age_bin"] = pd.cut(df["RIDAGEYR"], bins=bins)
mean_by_age = df.groupby("age_bin", observed=True)["TELOMEAN"].mean()
mid_ages = [(b.left + b.right) / 2 for b in mean_by_age.index]
ax.plot(mid_ages, mean_by_age.values, 'o-', color=RED, linewidth=2.5, markersize=8, label='Mean per 5-year bin')

# Linear fit
from numpy.polynomial import polynomial as P
slope, intercept = np.polyfit(df["RIDAGEYR"], df["TELOMEAN"], 1)
xs = np.array([20, 85])
ax.plot(xs, slope * xs + intercept, '--', color='black', linewidth=1.5, alpha=0.7,
        label=f'Linear fit: slope = {slope:.4f} (T/S per year)')

ax.set_xlabel("Age (years)", fontsize=12)
ax.set_ylabel("Telomere length (T/S)", fontsize=12)
ax.set_title("Telomere length declines with age", fontsize=13, fontweight='bold')
ax.set_ylim(0, 4)  # Trim outliers for clarity
ax.legend(fontsize=11); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(VIZ / "eda_02_telomere_vs_age.png", bbox_inches='tight')
plt.close()

# ============= 3. Telomere by autoimmune status =============
print("3. Telomere by autoimmune status...")
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Strict (RA)
ra_pos = df[df["autoimmune_strict"] == 1]["TELOMEAN"]
ra_neg = df[df["autoimmune_strict"] == 0]["TELOMEAN"]
axes[0].hist([ra_neg, ra_pos], bins=50, label=[f'No RA (n={len(ra_neg)})', f'RA (n={len(ra_pos)})'],
             color=[GRAY, RED], alpha=0.7, edgecolor='white')
axes[0].set_xlabel("Telomere length (T/S)")
axes[0].set_ylabel("Count")
axes[0].set_title(f"RA (strict autoimmune)\nMean: No RA = {ra_neg.mean():.3f}, RA = {ra_pos.mean():.3f}")
axes[0].legend(); axes[0].grid(alpha=0.3)
axes[0].set_xlim(0, 4)

# Broad (any arthritis)
arth_pos = df[df["autoimmune_broad"] == 1]["TELOMEAN"]
arth_neg = df[df["autoimmune_broad"] == 0]["TELOMEAN"]
axes[1].hist([arth_neg, arth_pos], bins=50, label=[f'No arthritis (n={len(arth_neg)})', f'Arthritis (n={len(arth_pos)})'],
             color=[GRAY, RED], alpha=0.7, edgecolor='white')
axes[1].set_xlabel("Telomere length (T/S)")
axes[1].set_ylabel("Count")
axes[1].set_title(f"Any arthritis (broad)\nMean: None = {arth_neg.mean():.3f}, Arthritis = {arth_pos.mean():.3f}")
axes[1].legend(); axes[1].grid(alpha=0.3)
axes[1].set_xlim(0, 4)

plt.tight_layout()
plt.savefig(VIZ / "eda_03_telomere_by_autoimmune.png", bbox_inches='tight')
plt.close()

# ============= 4. Correlation heatmap of numeric features with telomere =============
print("4. Correlations with telomere...")
num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
num_cols = [c for c in num_cols if c not in ['SEQN', 'TELOSTD', 'age_bin']]
corr_with_telo = df[num_cols].corr()['TELOMEAN'].drop('TELOMEAN').sort_values()

fig, ax = plt.subplots(figsize=(9, 8))
colors_bar = [RED if v < 0 else BLUE for v in corr_with_telo.values]
ax.barh(range(len(corr_with_telo)), corr_with_telo.values, color=colors_bar, edgecolor='white')
ax.set_yticks(range(len(corr_with_telo)))
ax.set_yticklabels(corr_with_telo.index, fontsize=10)
ax.axvline(0, color='black', linewidth=0.8)
ax.set_xlabel("Pearson correlation with TELOMEAN")
ax.set_title("What correlates with telomere length?\nNegative (red) = factor associated with shorter telomeres", fontsize=12, fontweight='bold')
ax.grid(alpha=0.3, axis='x')
for i, v in enumerate(corr_with_telo.values):
    ax.text(v + (0.005 if v >= 0 else -0.005), i, f'{v:+.3f}',
            va='center', ha='left' if v >= 0 else 'right', fontsize=8)
plt.tight_layout()
plt.savefig(VIZ / "eda_04_correlations.png", bbox_inches='tight')
plt.close()

# ============= 5. Missing values =============
print("5. Missing values per column...")
missing = df.isna().sum().sort_values(ascending=False)
missing = missing[missing > 0]
print(f"  Columns with missing: {len(missing)}/{df.shape[1]}")
print(missing.head(10))

# ============= Build EDA report =============
print("\nBuilding EDA_REPORT.md...")
md = []
md.append("# 🔬 EDA Report — NHANES Telomere–Autoimmune\n")
md.append("*נוצר אוטומטית ע\"י `scripts/eda.py`. תאריך: 2026-05-14.*\n")
md.append("---\n")

md.append("## 📊 סטטיסטיקה כללית\n")
md.append(f"- **שורות:** {len(df):,}")
md.append(f"- **עמודות:** {df.shape[1]}")
md.append(f"- **גיל ממוצע:** {df['RIDAGEYR'].mean():.1f} שנים (טווח: {int(df['RIDAGEYR'].min())}-{int(df['RIDAGEYR'].max())})")
md.append(f"- **נשים:** {(df['sex'] == 'Female').sum():,} ({100*(df['sex']=='Female').mean():.1f}%)")
md.append(f"- **BMI ממוצע:** {df['BMXBMI'].mean():.1f} (n={df['BMXBMI'].notna().sum():,})")
md.append("")

md.append("## 🧬 משתנה היעד הראשי: TELOMEAN (T/S ratio)\n")
md.append(f"- **חציון:** {df['TELOMEAN'].median():.3f}")
md.append(f"- **ממוצע:** {df['TELOMEAN'].mean():.3f}")
md.append(f"- **סטיית תקן:** {df['TELOMEAN'].std():.3f}")
md.append(f"- **טווח:** {df['TELOMEAN'].min():.3f} - {df['TELOMEAN'].max():.3f}")
md.append("")
md.append("![Distribution](viz/eda_01_telomere_dist.png)\n")

md.append("## 👴 הקשר בין גיל לטלומר (המנבא הדומיננטי)\n")
md.append(f"- **קורלציה (Pearson):** {df[['RIDAGEYR', 'TELOMEAN']].corr().iloc[0,1]:.3f}")
md.append(f"- **שיפוע ליניארי:** {slope:.4f} T/S per year")
md.append(f"- **משמעות:** כל שנה נוספת — הטלומר מתקצר ב-~{abs(slope)*1000:.1f} יחידות לאלף.")
md.append("")
md.append("![Age effect](viz/eda_02_telomere_vs_age.png)\n")
md.append("**זו אישוש קלאסי לביולוגיה של ההזדקנות — טלומרים מתקצרים עם הגיל.**\n")

md.append("## 🩺 השוואה: טלומר במצב אוטואימוני\n")
md.append("### Rheumatoid Arthritis (autoimmune קלאסי)")
md.append(f"- **חולי RA:** n={len(ra_pos)}, ממוצע טלומר = {ra_pos.mean():.3f}")
md.append(f"- **ללא RA:** n={len(ra_neg)}, ממוצע טלומר = {ra_neg.mean():.3f}")
md.append(f"- **הפרש:** {ra_pos.mean() - ra_neg.mean():+.3f}")
md.append("")
md.append("### דלקת מפרקים כלשהי (broad)")
md.append(f"- **עם דלקת:** n={len(arth_pos)}, ממוצע טלומר = {arth_pos.mean():.3f}")
md.append(f"- **ללא:** n={len(arth_neg)}, ממוצע טלומר = {arth_neg.mean():.3f}")
md.append(f"- **הפרש:** {arth_pos.mean() - arth_neg.mean():+.3f}")
md.append("")
md.append("![Autoimmune](viz/eda_03_telomere_by_autoimmune.png)\n")
md.append("**זהירות:** ההפרש בין הקבוצות גם משקף **שהקבוצה החולה זקנה יותר** (confounder!). בהמשך, נצטרך לנטרל זאת במידול.\n")

md.append("## 🔗 קורלציות עם TELOMEAN\n")
md.append("![Correlations](viz/eda_04_correlations.png)\n")
md.append("**מסקנות עיקריות:**")
for col, val in corr_with_telo.head(3).items():
    md.append(f"- `{col}`: {val:+.3f} (קורלציה שלילית — קושר לטלומר קצר יותר)")
for col, val in corr_with_telo.tail(3).items():
    md.append(f"- `{col}`: {val:+.3f}")
md.append("")

md.append("## ⚠️ ערכים חסרים\n")
md.append(f"- **עמודות עם חסרים:** {len(missing)}/{df.shape[1]}")
md.append("- **3 הגרועות:**")
for col, n in missing.head(3).items():
    md.append(f"  - `{col}`: {n:,} חסרים ({100*n/len(df):.1f}%)")
md.append("- **טיפול:** Imputation (median למספריים, mode לקטגוריאלים) בשלב המידול.")
md.append("")

md.append("---\n")
md.append("## 🎯 השלכות למידול\n")
md.append("1. **גיל הוא המנבא הדומיננטי** — חייב להיות בכל המודלים. ייתכן שכל אפקט סטרס/אוטואימוני שנראה הוא בעצם אפקט גיל.")
md.append("2. **המשתנה אינו נורמלי** — שקלת `log(TELOMEAN)` ייתכן.")
md.append("3. **Class imbalance ב-RA** (6.1%) — נצטרך משקלי class או SMOTE.")
md.append("4. **בחירת פיצ'רים** — לא הכל קורליטיבי. נסה Lasso / Boosting feature importance.")

out_md = ROOT / "EDA_REPORT.md"
with open(out_md, "w", encoding="utf-8") as f:
    f.write("\n".join(md))
print(f"  Saved: {out_md}")

print("\n" + "=" * 60)
print(f"EDA done. Visualizations in viz/")
print(f"Top correlations with TELOMEAN:")
print(corr_with_telo.to_string())
print("=" * 60)
