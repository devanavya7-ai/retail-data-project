# Retail Data Cleaning & EDA (Projects 13 & 14)

End-to-end Python data cleaning, exploratory data analysis (EDA), and hypothesis testing on the Superstore retail dataset.

## Tools
Python (`pandas`, `numpy`, `matplotlib`, `scipy`), Git/GitHub

## What Was Done
- **Project 13 (`python/clean_data.py`):** Profiled raw data, standardised text and column names, parsed dates, kept postal codes as 5-digit text, handled missing values, removed duplicates, validated date/value rules, flagged outliers using the IQR rule, and saved `data/clean/cleaning_log.csv`.
- **Project 14 (`python/eda.py`):** Calculated summary statistics, generated 5 charts in `images/`, and ran Welch's t-test and a Mann-Whitney U test comparing **Corporate** vs. **Consumer** order-line sales.

## Key Findings
- **Hypothesis Test (Corporate vs. Consumer Sales):**
  - Corporate: `n=[X], mean=[X], median=[X]`
  - Consumer: `n=[X], mean=[X], median=[X]`
  - Welch t-test: `t=[X], p=[X]`
  - Mann-Whitney U: `U=[X], p=[X]`
  - Cohen's d: `[X]`, 95% CI: `([low], [high])`
- **Conclusion:** [Write 1–2 sentences stating whether there is strong evidence of a difference in average order-line sales between Corporate and Consumer segments.]

## Charts
![Sales Distribution](images/01_sales_distribution.png)
![Sales by Category](images/02_sales_by_category.png)
![Monthly Sales Trend](images/03_monthly_sales.png)
![Total Sales by Region](images/04_sales_by_region.png)
![Top 10 Sub-Categories](images/05_top10_subcategories.png)

## How to Run
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python python\clean_data.py "data\raw\Superstore.csv.csv"
python python\eda.py