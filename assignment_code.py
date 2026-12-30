"""
Introduction to Data Science (LAB) - Assignment: Weeks 10 to 15
Dataset: Sample Superstore Sales Dataset (superstore.csv)

Students:
    Muhammad Sadique   2k24/IT/24
    Ali Murtaza        2k24/IT/02
    Ubaid Ali          2k24/IT/37

Run this file in the same folder as superstore.csv:
    python assignment_code.py
All charts are saved as PNG files in the figures/ folder.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

os.makedirs("figures", exist_ok=True)
sns.set_theme(style="whitegrid")

# ---------------------------------------------------------------- load data
df = pd.read_csv("superstore.csv", encoding="utf-8")
df["Order Date"] = pd.to_datetime(df["Order Date"])
df["Ship Date"] = pd.to_datetime(df["Ship Date"])

print("Dataset shape (rows, columns):", df.shape)
print(df.head())
print("\nMissing values in whole dataset:", int(df.isna().sum().sum()))
print("Order Date range:", df["Order Date"].min().date(),
      "to", df["Order Date"].max().date())


def save(name):
    plt.tight_layout()
    plt.savefig(f"figures/{name}", dpi=200, bbox_inches="tight")
    plt.close()
    print("Saved figures/" + name)


# ================================================================ WEEK 10
# Data Visualization with Matplotlib: line, bar and scatter plots,
# titles, labels, legends, customized axes, saving figures.
print("\n--- WEEK 10: Matplotlib ---")

monthly_sales = df.resample("M", on="Order Date")["Sales"].sum()

# 10.1 Line plot - monthly sales trend
plt.figure(figsize=(10, 4.5))
plt.plot(monthly_sales.index, monthly_sales.values,
         color="steelblue", marker="o", markersize=3, label="Total Sales")
plt.title("Monthly Sales Trend (2014-2017)")
plt.xlabel("Month")
plt.ylabel("Sales ($)")
plt.grid(True, alpha=0.3)
plt.legend()
save("week10_line_monthly_sales.png")

# 10.2 Bar chart - sales by category
sales_by_category = df.groupby("Category")["Sales"].sum().sort_values(ascending=False)
print("\nSales by Category:\n", sales_by_category.round(2))
plt.figure(figsize=(8, 4.5))
plt.bar(sales_by_category.index, sales_by_category.values,
        color=["steelblue", "darkorange", "seagreen"], label="Total Sales")
plt.title("Total Sales by Category")
plt.xlabel("Category")
plt.ylabel("Sales ($)")
plt.legend()
save("week10_bar_sales_by_category.png")

# 10.3 Scatter plot - sales vs profit, saved with savefig()
plt.figure(figsize=(8, 5))
plt.scatter(df["Sales"], df["Profit"], alpha=0.4, color="steelblue", label="Orders")
plt.axhline(0, color="red", linewidth=1)
plt.title("Sales vs Profit")
plt.xlabel("Sales ($)")
plt.ylabel("Profit ($)")
plt.legend()
save("week10_scatter_sales_vs_profit.png")   # this is the savefig() step

# ================================================================ WEEK 11
# Statistical Visualization with Seaborn: count plot, histogram,
# box plot, scatter plot and heatmap.
print("\n--- WEEK 11: Seaborn ---")
print("\nOrders by Region:\n", df["Region"].value_counts())
print("\nOrders by Segment:\n", df["Segment"].value_counts())

# 11.1 Count plots (Region, and Segment as the lab task)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
sns.countplot(x="Region", data=df, ax=axes[0],
              order=df["Region"].value_counts().index)
axes[0].set_title("Number of Orders by Region")
sns.countplot(x="Segment", data=df, ax=axes[1],
              order=df["Segment"].value_counts().index)
axes[1].set_title("Number of Orders by Segment")
save("week11_count_plots.png")

# 11.2 Histograms (Sales, and Profit as the lab task)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
sns.histplot(df["Sales"], bins=30, kde=True, ax=axes[0], color="steelblue")
axes[0].set_xlim(0, 2000)
axes[0].set_title("Distribution of Sales")
sns.histplot(df["Profit"], bins=30, kde=True, ax=axes[1], color="darkorange")
axes[1].set_xlim(-500, 500)
axes[1].set_title("Distribution of Profit")
save("week11_histograms.png")

# 11.3 Box plots (Profit by Category, Sales by Region as the lab task)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
sns.boxplot(x="Category", y="Profit", data=df, ax=axes[0])
axes[0].set_ylim(-400, 400)
axes[0].axhline(0, color="red", linewidth=1)
axes[0].set_title("Profit by Category")
sns.boxplot(x="Region", y="Sales", data=df, ax=axes[1])
axes[1].set_ylim(0, 1000)
axes[1].set_title("Sales by Region")
save("week11_box_plots.png")

# 11.4 Scatter plot with hue
plt.figure(figsize=(9, 5.5))
sns.scatterplot(x="Sales", y="Profit", hue="Category", data=df, alpha=0.6)
plt.axhline(0, color="red", linewidth=1)
plt.title("Sales vs Profit by Category")
save("week11_scatter_by_category.png")

# 11.5 Correlation heatmap
corr = df[["Sales", "Quantity", "Discount", "Profit"]].corr()
print("\nCorrelation matrix:\n", corr.round(3))
plt.figure(figsize=(7, 5.5))
sns.heatmap(corr, annot=True, cmap="coolwarm", vmin=-1, vmax=1, fmt=".2f")
plt.title("Correlation Heatmap")
save("week11_heatmap.png")

# ================================================================ WEEK 12
# Advanced Data Visualization: subplots, combined charts, figure size,
# annotations, gridlines, tight_layout, readability.
print("\n--- WEEK 12: Advanced Visualization ---")
by_category = df.groupby("Category")[["Sales", "Profit"]].sum()
by_region = df.groupby("Region")[["Sales", "Profit"]].sum()
print("\nSales and Profit by Category:\n", by_category.round(2))
print("\nSales and Profit by Region:\n", by_region.round(2))

# 12.1 Subplots side by side
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
axes[0].bar(by_category.index, by_category["Sales"], color="steelblue")
axes[0].set_title("Sales by Category")
axes[0].set_ylabel("Sales ($)")
axes[0].grid(axis="y", alpha=0.3)
axes[1].bar(by_category.index, by_category["Profit"], color="darkorange")
axes[1].set_title("Profit by Category")
axes[1].set_ylabel("Profit ($)")
axes[1].grid(axis="y", alpha=0.3)
save("week12_subplots_category.png")

# 12.2 Combined chart with twin axis (bars + line, two scales)
fig, ax1 = plt.subplots(figsize=(9, 5))
ax1.bar(by_category.index, by_category["Sales"],
        color="lightblue", label="Sales")
ax1.set_ylabel("Sales ($)", color="steelblue")
ax2 = ax1.twinx()
ax2.plot(by_category.index, by_category["Profit"],
         color="red", marker="o", linewidth=2, label="Profit")
ax2.set_ylabel("Profit ($)", color="red")
ax1.set_title("Sales (bars) and Profit (line) by Category")
save("week12_combined_twin_axis.png")

# 12.3 Annotation on the highest-profit category
top_category = by_category["Profit"].idxmax()
plt.figure(figsize=(8, 5))
plt.bar(by_category.index, by_category["Profit"],
        color=["seagreen" if c == top_category else "steelblue"
               for c in by_category.index])
plt.annotate("Highest Profit: " + top_category,
             xy=(top_category, by_category.loc[top_category, "Profit"]),
             xytext=(0, 20), textcoords="offset points",
             ha="center", arrowprops={"arrowstyle": "->"})
plt.ylim(0, by_category["Profit"].max() * 1.18)
plt.title("Profit by Category (annotated)")
plt.ylabel("Profit ($)")
plt.grid(axis="y", alpha=0.3)
save("week12_annotation.png")

# 12.4 Lab task: Sales and Profit across Region, gridlines + savefig
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
axes[0].bar(by_region.index, by_region["Sales"], color="steelblue")
axes[0].set_title("Sales by Region")
axes[0].set_ylabel("Sales ($)")
axes[0].grid(axis="y", alpha=0.3)
axes[1].bar(by_region.index, by_region["Profit"], color="darkorange")
axes[1].set_title("Profit by Region")
axes[1].set_ylabel("Profit ($)")
axes[1].grid(axis="y", alpha=0.3)
best_region = by_region["Profit"].idxmax()
axes[1].set_ylim(0, by_region["Profit"].max() * 1.18)
axes[1].annotate("Best Profit: " + best_region,
                 xy=(best_region, by_region.loc[best_region, "Profit"]),
                 xytext=(0, 15), textcoords="offset points",
                 ha="center", arrowprops={"arrowstyle": "->"})
save("week12_subplots_region.png")

# ================================================================ WEEK 13
# Correlation and Relationship Analysis
print("\n--- WEEK 13: Correlation ---")
print("Correlation between Discount and Profit:",
      round(df["Discount"].corr(df["Profit"]), 3))
corr_matrix = df[["Sales", "Quantity", "Discount", "Profit"]].corr()
print("\nFull correlation matrix:\n", corr_matrix.round(3))

plt.figure(figsize=(7, 5.5))
sns.heatmap(corr_matrix, annot=True, cmap="coolwarm",
            vmin=-1, vmax=1, fmt=".2f")
plt.title("Correlation Matrix Heatmap")
save("week13_correlation_heatmap.png")

# Confirm the Discount-Profit relationship with a scatter plot
plt.figure(figsize=(9, 5.5))
sns.scatterplot(x="Discount", y="Profit", data=df, alpha=0.5)
plt.axhline(0, color="red", linewidth=1)
plt.title("Discount vs Profit")
save("week13_scatter_discount_profit.png")

print("\nAverage Profit at each Discount level:")
print(df.groupby("Discount")["Profit"].agg(["mean", "count"]).round(2))

# ================================================================ WEEK 14
# Time-Series Data Analysis and Visualization
print("\n--- WEEK 14: Time Series ---")
ts = df.set_index("Order Date").sort_index()
print("First order date:", ts.index.min().date(),
      "| Last order date:", ts.index.max().date())

monthly = ts["Sales"].resample("M").sum()          # monthly totals
quarterly = ts["Sales"].resample("Q").sum()        # quarterly totals (lab task)
print("\nMonthly Sales (first 6 months):\n", monthly.head(6).round(2))
print("\nQuarterly Sales:\n", quarterly.round(2))
print("\nBest month:", monthly.idxmax().strftime("%B %Y"),
      "=", round(monthly.max(), 2))
print("Weakest month:", monthly.idxmin().strftime("%B %Y"),
      "=", round(monthly.min(), 2))

monthly_avg = monthly.rolling(window=3).mean()     # 3-month moving average
plt.figure(figsize=(11, 5))
plt.plot(monthly.index, monthly.values, marker="o", markersize=3,
         label="Monthly Sales")
plt.plot(monthly_avg.index, monthly_avg.values, color="red", linewidth=2,
         label="3-Month Moving Average")
plt.title("Monthly Sales with 3-Month Moving Average")
plt.xlabel("Month")
plt.ylabel("Sales ($)")
plt.grid(True, alpha=0.3)
plt.legend()
save("week14_monthly_moving_average.png")

plt.figure(figsize=(11, 4.5))
plt.bar([d.strftime("%Y-Q%q") if False else f"{d.year}-Q{(d.month-1)//3+1}"
         for d in quarterly.index], quarterly.values, color="seagreen")
plt.title("Quarterly Sales Totals")
plt.xlabel("Quarter")
plt.ylabel("Sales ($)")
plt.xticks(rotation=45, ha="right")
plt.grid(axis="y", alpha=0.3)
save("week14_quarterly_sales.png")

print("\nYearly Sales and Profit:")
print(df.groupby(df["Order Date"].dt.year)[["Sales", "Profit"]].sum().round(2))

# ================================================================ WEEK 15
# Advanced Data Analysis with pandas: merge/join, concatenate,
# reshape (pivot + melt), multi-level grouping.
print("\n--- WEEK 15: Advanced pandas ---")

# 15.1 Split into customers and orders tables.
# drop_duplicates(subset="Customer ID") keeps ONE row per customer,
# so the merge below does not duplicate orders.
# Region is kept in the ORDERS table, not in customers: 766 of the 793
# customers have orders in more than one region, so Region belongs to
# each order. Customer Name and Segment never change for a customer.
customers = (df[["Customer ID", "Customer Name", "Segment"]]
             .drop_duplicates(subset="Customer ID"))
orders = df[["Order ID", "Order Date", "Customer ID", "Region",
             "Category", "Sales", "Profit", "Quantity"]]
customers.to_csv("customers.csv", index=False)
orders.to_csv("orders.csv", index=False)
print("customers.csv rows:", len(customers), "| orders.csv rows:", len(orders))

# 15.2 Merge (inner join) on the shared key Customer ID
merged = pd.merge(orders, customers, on="Customer ID", how="inner")
print("\nMerged table shape:", merged.shape)
print(merged.head())

# A left join keeps every order even if a customer record is missing:
merged_left = pd.merge(orders, customers, on="Customer ID", how="left")
print("Left-join shape:", merged_left.shape)

# 15.3 Concatenate two yearly batches with the same columns
orders_2016 = orders[orders["Order Date"].dt.year == 2016]
orders_2017 = orders[orders["Order Date"].dt.year == 2017]
combined = pd.concat([orders_2016, orders_2017], ignore_index=True)
print("\nConcatenated 2016 + 2017 orders:", len(orders_2016),
      "+", len(orders_2017), "=", len(combined))

# 15.4 Pivot table: Sales across Region (rows) and Category (columns)
pivot = merged.pivot_table(values="Sales", index="Region",
                           columns="Category", aggfunc="sum", margins=True)
print("\nPivot table - Total Sales by Region and Category:\n", pivot.round(2))

pivot_profit = merged.pivot_table(values="Profit", index="Region",
                                  columns="Category", aggfunc="sum")
print("\nPivot table - Total Profit by Region and Category:\n",
      pivot_profit.round(2))

# Reshape back: melt the pivot table into long form
pivot_long = pivot_profit.reset_index().melt(
    id_vars="Region", var_name="Category", value_name="Profit")
print("\nMelted (long) form of the profit pivot:\n", pivot_long.round(2))

plt.figure(figsize=(8, 5.5))
sns.heatmap(pivot_profit, annot=True, cmap="RdYlGn", fmt=",.0f")
plt.title("Total Profit by Region and Category")
save("week15_pivot_heatmap.png")

# 15.5 Multi-level grouping: Region + Category
grouped = merged.groupby(["Region", "Category"])["Sales"].sum()
print("\nMulti-level groupby (Region, Category) - top 5 by Sales:")
print(grouped.sort_values(ascending=False).head(5).round(2))

grouped_profit = (merged.groupby(["Region", "Category"])["Profit"]
                  .sum().sort_values())
print("\nLowest Profit combinations:")
print(grouped_profit.head(3).round(2))

# Multi-level grouping with two summary values at once
summary = (merged.groupby(["Region", "Segment"])
           .agg(Orders=("Order ID", "count"),
                Total_Sales=("Sales", "sum"),
                Total_Profit=("Profit", "sum"))
           .round(2))
print("\nRegion + Segment summary:\n", summary)

print("\nDone. All charts are in the figures/ folder.")
