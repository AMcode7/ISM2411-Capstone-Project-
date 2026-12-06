
# ISM2411 Capstone: Small Business Loan Portfolio Analysis
# Aidan Morris
# Professor Reed
# 12/1/2026

# Business Questions:
# 1. Which industry has the highest and lowest average loan profit?
# 2. How does loan status vary across industries and regions?
# 3. Is credit score associated with loan status or profit?

# AI Disclosure: I used AI to help me work through some issues I ran into with the codeing

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
CHARTS_DIR = PROJECT_DIR / "charts"
DATA_FILE = DATA_DIR / "capstone_finance.csv"
CLEAN_DATA_FILE = DATA_DIR / "clean_data.csv"

CHARTS_DIR.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid")


# --- 1. Load Data ---
df = pd.read_csv(DATA_FILE)
print("Raw shape:", df.shape)
print(df.head())
df.info()
print("\nMissing values before cleaning:")
print(df.isna().sum())
print("\nDescriptive statistics before cleaning:")
print(df.describe())

# Problems I noticed before cleaning:
# - The column names have capitals and spaces.
# - Some of the dates were blank, written wrong, or incorrect.
# - Loan amounts and profits are stored as currency text.
# - Negative profits are actually needed on the loans so I kept them.
# - Names had weird spacing and capitalization.
# - A few misspellings.
# - Region and credit score had blank values.
# - There were around 40 duplicate rows.
# - Three employee values are 9,999 which I think is unrealistic.


# --- 2. Clean ---

# I changed the headers to lowercase with underscores so they're easier to use.
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

# I removed exact duplicate rows so the same loan isn't counted twice. This removed around 40 rows and left 4,960.
df = df.drop_duplicates()

# I broke down the valid dates, including dates typed in different formats.
# Dates that were blank, placeholders, or impossible were left missing and removed because I can't use them in date based analysis.
df["application_date"] = pd.to_datetime(
    df["application_date"], format="mixed", errors="coerce"
)
df = df.dropna(subset=["application_date"]).copy()

# I removed the dollar signs and commas so these amounts work as numbers.
# I kept the negative values that were right.
for column in ("loan_amount", "profit"):
    df[column] = (
        df[column]
        .str.replace("$", "", regex=False)
        .str.replace(",", "", regex=False)
        .astype(float)
    )

# I kept the negative profits because they show the loan loosing money.
# In this dataset, the negative profits are from defaulted loans.
# I cleaned up spaces and capitalization first, then fixed the two remaining typos which were Resturants and Constrction.
df["industry"] = df["industry"].str.strip().str.title()
df["industry"] = df["industry"].replace(
    {"Resturants": "Restaurants", "Constrction": "Construction"}
)

# I labeled the 128 blank regions unknown instead of putting a wrong place.
df["region"] = df["region"].str.strip().str.title()
df["region"] = df["region"].fillna("Unknown")

# I convert these columns to numbers so they can be used in calculations.
# Anything that cannot be converted becomes missing, which I can handle below.
numeric_columns = (
    "interest_rate",
    "term_months",
    "credit_score",
    "employees",
)
for column in numeric_columns:
    df[column] = pd.to_numeric(df[column], errors="coerce")

# I filled the 91 missing credit scores with 689 which is the average so I wouldn't have to remove those loan records.
df["credit_score"] = df["credit_score"].fillna(
    df["credit_score"].median()
)

# I removed the three rows with 9,999 employees because that number isn't realistic for these small-business loans.
df = df[df["employees"] != 9999].copy()

# I kept zero employees since a business could be run by its owner alone.
print("Clean shape:", df.shape)


# --- 3. Derived Columns ---
df["month"] = df["application_date"].dt.month
df["quarter"] = df["application_date"].dt.quarter
df["profit_margin"] = df["profit"] / df["loan_amount"]


# --- 4. Descriptive Statistics ---
print("\nDescriptive stats (clean):")
print(df.describe())
print("\nProfit by industry:")
print(df.groupby("industry")["profit"].sum().sort_values(ascending=False))
print("\nLoan status distribution:")
print(df["loan_status"].value_counts())


# --- 5. Business Question 1 ---
# Which industry has the highest and lowest average loan profit?
avg_profit_by_industry = (
    df.groupby("industry")["profit"].mean().sort_values(ascending=False)
)
print("\nAverage profit by industry:")
print(avg_profit_by_industry)

fig, ax = plt.subplots(figsize=(10, 6))
avg_profit_by_industry.sort_values().plot(
    kind="barh", ax=ax, color="steelblue"
)
ax.set_title("Average Profit by Industry")
ax.set_xlabel("Average Profit ($)")
ax.set_ylabel("Industry")
ax.xaxis.set_major_formatter(
    plt.FuncFormatter(lambda value, _: f"${value:,.0f}")
)
plt.tight_layout()
plt.savefig(
    CHARTS_DIR / "q1_average_profit_by_industry.png",
    dpi=150,
    bbox_inches="tight",
)
plt.show()
plt.close(fig)


# --- 6. Business Question 2 ---
# How does loan status vary across industries and regions?
status_region_industry = (
    pd.crosstab(
        index=[df["industry"], df["region"]],
        columns=df["loan_status"],
        normalize="index",
    )
    * 100
)
default_rate = status_region_industry["Default"].unstack()
print("\nDefault rate (%) by industry and region:")
print(default_rate)

fig, ax = plt.subplots(figsize=(11, 7))
sns.heatmap(
    default_rate,
    annot=True,
    fmt=".1f",
    cmap="Reds",
    cbar_kws={"label": "Default Rate (%)"},
    ax=ax,
)
ax.set_title("Loan Default Rate by Industry and Region")
ax.set_xlabel("Region")
ax.set_ylabel("Industry")
plt.tight_layout()
plt.savefig(
    CHARTS_DIR / "q2_default_rate_industry_region.png",
    dpi=150,
    bbox_inches="tight",
)
plt.show()
plt.close(fig)


# --- 7. Business Question 3 ---
# Is credit score associated with loan status or profit?
status_order = ["Default", "Late", "Current", "Paid Off"]

print("\nAverage credit score by loan status:")
print(df.groupby("loan_status")["credit_score"].mean().reindex(status_order))

correlation = df["credit_score"].corr(df["profit"])
print(f"\nCredit score vs. profit correlation: {correlation:.4f}")

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

sns.boxplot(
    data=df,
    x="loan_status",
    y="credit_score",
    order=status_order,
    ax=axes[0],
)
axes[0].set_title("Credit Score Distribution by Loan Status")
axes[0].set_xlabel("Loan Status")
axes[0].set_ylabel("Credit Score")

sns.scatterplot(
    data=df,
    x="credit_score",
    y="profit",
    alpha=0.45,
    ax=axes[1],
)
axes[1].set_title("Credit Score vs. Profit")
axes[1].set_xlabel("Credit Score")
axes[1].set_ylabel("Profit ($)")
axes[1].yaxis.set_major_formatter(
    plt.FuncFormatter(lambda value, _: f"${value:,.0f}")
)
plt.tight_layout()
plt.savefig(
    CHARTS_DIR / "q3_credit_score_status_profit.png",
    dpi=150,
    bbox_inches="tight",
)
plt.show()
plt.close(fig)


# --- 8. Save Clean Data ---
df.to_csv(CLEAN_DATA_FILE, index=False)
print("\nCapstone complete. Clean data saved to", CLEAN_DATA_FILE)