from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

BASE = Path(__file__).resolve().parent.parent
df = pd.read_csv(BASE / "data" / "clean" / "superstore_clean.csv", parse_dates=["order_date"])
charts = BASE / "images"
charts.mkdir(exist_ok=True)

plt.rcParams.update({
    "figure.figsize": (8, 4.5),
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
})

# 1. Summary statistics
num = ["sales", "sales_capped"]
summary = df[num].describe().T
summary["skew"] = df[num].skew()
summary["median"] = df[num].median()
print("\n--- SUMMARY STATISTICS ---")
print(summary.round(2).to_string())

print("\nTotal Sales by Category:")
print(df.groupby("category")["sales"].sum().round(2).sort_values(ascending=False).to_string())

# 2. Charts
# Chart 1: Distribution of sales (histogram, log x-axis)
fig, ax = plt.subplots()
ax.hist(
    df["sales"],
    bins=np.logspace(np.log10(max(df["sales"].min(), 0.5)), np.log10(df["sales"].max()), 40),
    color="#0F766E",
)
ax.set_xscale("log")
ax.set_title("Sales per order line are heavily right-skewed")
ax.set_xlabel("Sales (log scale)")
ax.set_ylabel("Number of lines")
fig.tight_layout()
fig.savefig(charts / "01_sales_distribution.png", dpi=150)

# Chart 2: Sales by category (box plot)
fig, ax = plt.subplots()
cats = sorted(df["category"].unique())
groups = [df.loc[df["category"] == c, "sales"].values for c in cats]
ax.boxplot(groups, showfliers=False)
ax.set_xticklabels(cats)
ax.set_title("Sales per line by category (outliers hidden)")
ax.set_ylabel("Sales")
fig.tight_layout()
fig.savefig(charts / "02_sales_by_category.png", dpi=150)

# Chart 3: Monthly sales trend
monthly = df.set_index("order_date")["sales"].resample("MS").sum()
fig, ax = plt.subplots()
ax.plot(monthly.index, monthly.values, marker="o", color="#1F3A5F")
ax.set_title("Monthly sales trend")
ax.set_ylabel("Total Sales")
fig.tight_layout()
fig.savefig(charts / "03_monthly_sales.png", dpi=150)

# Chart 4: Total sales by region
region_sales = df.groupby("region")["sales"].sum().sort_values(ascending=False)
fig, ax = plt.subplots()
ax.bar(region_sales.index.astype(str), region_sales.values, color="#0F766E")
ax.set_title("Total sales by region")
ax.set_ylabel("Total Sales")
fig.tight_layout()
fig.savefig(charts / "04_sales_by_region.png", dpi=150)

# Chart 5: Top 10 sub-categories by total sales
sub_sales = df.groupby("sub_category")["sales"].sum().sort_values(ascending=True).tail(10)
fig, ax = plt.subplots()
ax.barh(sub_sales.index.astype(str), sub_sales.values, color="#1F3A5F")
ax.set_title("Top 10 sub-categories by total sales")
ax.set_xlabel("Total Sales")
fig.tight_layout()
fig.savefig(charts / "05_top10_subcategories.png", dpi=150)

# 3. Hypothesis test: Corporate vs Consumer sales per line
corp = df.loc[df["segment"] == "Corporate", "sales"]
cons = df.loc[df["segment"] == "Consumer", "sales"]
print(f"\n--- HYPOTHESIS TEST: CORPORATE vs CONSUMER SALES ---")
print(f"Corporate: n={len(corp)}, mean={corp.mean():.2f}, median={corp.median():.2f}")
print(f"Consumer:  n={len(cons)}, mean={cons.mean():.2f}, median={cons.median():.2f}")

# Welch t-test & Mann-Whitney U test
t_stat, p_t = stats.ttest_ind(corp, cons, equal_var=False)
u_stat, p_u = stats.mannwhitneyu(corp, cons, alternative="two-sided")

# Cohen's d
pooled = np.sqrt((corp.var(ddof=1) + cons.var(ddof=1)) / 2)
d = (corp.mean() - cons.mean()) / pooled

# 95% confidence interval for difference in means
diff = corp.mean() - cons.mean()
se = np.sqrt(corp.var(ddof=1) / len(corp) + cons.var(ddof=1) / len(cons))
ci = (diff - 1.96 * se, diff + 1.96 * se)

print(f"Welch t-test: t={t_stat:.2f}, p={p_t:.4g}")
print(f"Mann-Whitney: U={u_stat:.0f}, p={p_u:.4g}")
print(f"Cohen's d={d:.2f}; difference in mean sales={diff:.2f}, 95% CI ({ci[0]:.2f}, {ci[1]:.2f})")
print("\nDone! 5 charts saved to images/")