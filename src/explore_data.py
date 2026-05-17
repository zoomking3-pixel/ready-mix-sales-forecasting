import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from pathlib import Path

IN_PATH = Path("data/processed/sales_cleaned.csv")
FIG_DIR = Path("reports/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 150,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.35,
    "font.size": 11,
})


def save(fig, name):
    path = FIG_DIR / name
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def main():
    df = pd.read_csv(IN_PATH, parse_dates=["Date"])

    # Period for monthly grouping (year-month)
    df["Period"] = df["Date"].dt.to_period("M")

    # ── 1. Monthly total quantity ────────────────────────────────────────────
    monthly_qty = df.groupby("Period")["Quantity"].sum().sort_index()
    periods = monthly_qty.index.to_timestamp()

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(periods, monthly_qty.values, marker="o", markersize=4, linewidth=1.8,
            color="#2563EB")
    ax.fill_between(periods, monthly_qty.values, alpha=0.12, color="#2563EB")
    ax.set_title("Monthly Total Quantity Sold (cy)", fontsize=13, fontweight="bold", pad=10)
    ax.set_ylabel("Cubic Yards")
    ax.xaxis.set_major_locator(mticker.MaxNLocator(12))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    fig.autofmt_xdate(rotation=30, ha="right")
    save(fig, "01_monthly_quantity.png")

    # ── 2. Monthly estimated revenue ────────────────────────────────────────
    monthly_rev = df.groupby("Period")["est_revenue"].sum().sort_index()
    periods_rev = monthly_rev.index.to_timestamp()

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(periods_rev, monthly_rev.values, marker="o", markersize=4, linewidth=1.8,
            color="#16A34A")
    ax.fill_between(periods_rev, monthly_rev.values, alpha=0.12, color="#16A34A")
    ax.set_title("Monthly Estimated Revenue ($)", fontsize=13, fontweight="bold", pad=10)
    ax.set_ylabel("Estimated Revenue ($)")
    ax.xaxis.set_major_locator(mticker.MaxNLocator(12))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    fig.autofmt_xdate(rotation=30, ha="right")
    save(fig, "02_monthly_revenue.png")

    # ── 3. Top 10 mix designs by total quantity ──────────────────────────────
    top10 = (
        df.groupby("Item Description")["Quantity"]
        .sum()
        .nlargest(10)
        .sort_values()          # ascending so longest bar is at top
    )

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(top10.index, top10.values, color="#7C3AED", height=0.6)
    ax.bar_label(bars, fmt=lambda x: f"{x:,.0f} cy", padding=6, fontsize=9)
    ax.set_title("Top 10 Mix Designs by Total Quantity Sold", fontsize=13,
                 fontweight="bold", pad=10)
    ax.set_xlabel("Total Cubic Yards")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax.set_xlim(right=top10.max() * 1.18)
    save(fig, "03_top10_mix_designs.png")

    # ── 4. Total quantity per calendar month averaged across years ───────────
    # Step 1: total cy per (Year, Month)
    monthly_totals = df.groupby(["Year", "Month"])["Quantity"].sum().reset_index()
    # Step 2: average those totals across years for each calendar month
    seasonality = monthly_totals.groupby("Month")["Quantity"].mean()
    month_labels = ["Jan","Feb","Mar","Apr","May","Jun",
                    "Jul","Aug","Sep","Oct","Nov","Dec"]

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(seasonality.index, seasonality.values, color="#EA580C",
           width=0.65, edgecolor="white")
    ax.set_title("Avg Total Quantity by Calendar Month (Seasonality, Averaged Across Years)",
                 fontsize=13, fontweight="bold", pad=10)
    ax.set_ylabel("Avg Total Cubic Yards")
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(month_labels)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    save(fig, "04_seasonality.png")

    print("\nAll 4 figures saved to", FIG_DIR)


if __name__ == "__main__":
    main()
