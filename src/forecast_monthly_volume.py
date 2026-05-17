import sys
import ssl
import os

# Prophet installed to short path to avoid Windows 260-char path limit
sys.path.insert(0, r"C:\plib")
ssl._create_default_https_context = ssl._create_unverified_context
os.environ["CMDSTAN"] = r"C:\cs\cmdstan-2.38.0"

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from pathlib import Path
from prophet import Prophet

IN_PATH = Path("data/processed/sales_cleaned.csv")
FIG_PATH = Path("reports/figures/05_forecast_vs_actual_2025.png")
FIG_PATH.parent.mkdir(parents=True, exist_ok=True)


# ── 1. Aggregate to monthly totals ──────────────────────────────────────────
df = pd.read_csv(IN_PATH, parse_dates=["Date"])
monthly = (
    df.groupby(df["Date"].dt.to_period("M"))["Quantity"]
    .sum()
    .reset_index()
)
monthly["Date"] = monthly["Date"].dt.to_timestamp()  # period → datetime
monthly = monthly.rename(columns={"Date": "ds", "Quantity": "y"})
monthly = monthly.sort_values("ds").reset_index(drop=True)

print(f"Monthly rows: {len(monthly)}  "
      f"({monthly['ds'].dt.year.min()}–{monthly['ds'].dt.year.max()})")

# ── 2. Train / test split ────────────────────────────────────────────────────
# Drop partial months from training — identified as months with volume far below
# the dataset median (Feb 2023 only has 747 cy; data collection started mid-month)
median_vol = monthly[monthly["ds"].dt.year <= 2024]["y"].median()
partial_threshold = median_vol * 0.3   # flag any month below 30% of median

train_raw = monthly[monthly["ds"].dt.year <= 2024].copy()
partial_train = train_raw[train_raw["y"] < partial_threshold]
if not partial_train.empty:
    print(f"Dropping {len(partial_train)} partial training month(s): "
          + ", ".join(partial_train["ds"].dt.strftime("%b %Y")))
train = train_raw[train_raw["y"] >= partial_threshold].copy()
test  = monthly[monthly["ds"].dt.year == 2025].copy()

print(f"Training months : {len(train)}  "
      f"({train['ds'].iloc[0].strftime('%b %Y')} - {train['ds'].iloc[-1].strftime('%b %Y')})")
print(f"Test months     : {len(test)}  "
      f"({test['ds'].iloc[0].strftime('%b %Y')} - {test['ds'].iloc[-1].strftime('%b %Y')})")

# ── 3. Fit Prophet ───────────────────────────────────────────────────────────
model = Prophet(
    yearly_seasonality=3,        # 3 Fourier pairs — enough for monthly data; default 10 overfits
    weekly_seasonality=False,
    daily_seasonality=False,
    seasonality_mode="additive",
    seasonality_prior_scale=5,   # mild regularisation on seasonal amplitude
    interval_width=0.80,
)
model.fit(train)

# ── 4. Forecast all 12 months of 2025 ───────────────────────────────────────
future = model.make_future_dataframe(periods=12, freq="MS")  # month-start freq
forecast = model.predict(future)

# Align forecast to test period
fc_2025 = forecast[forecast["ds"].dt.year == 2025][["ds", "yhat", "yhat_lower", "yhat_upper"]].copy()
merged = test.merge(fc_2025, on="ds", how="left")

# ── 5. Plot actual vs forecast ───────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(11, 5))

# Training actuals (faint, for context)
ax.plot(train["ds"], train["y"], color="#94A3B8", linewidth=1.2,
        linestyle="--", label="Training actuals (2023–2024)")

# Confidence interval
ax.fill_between(merged["ds"], merged["yhat_lower"], merged["yhat_upper"],
                alpha=0.18, color="#2563EB", label="80% confidence interval")

# Forecast line
ax.plot(merged["ds"], merged["yhat"], color="#2563EB", linewidth=2.2,
        marker="o", markersize=5, label="Prophet forecast (2025)")

# Actual 2025 line
ax.plot(merged["ds"], merged["y"], color="#DC2626", linewidth=2.2,
        marker="s", markersize=5, label="Actual 2025")

ax.set_title("Monthly Volume Forecast vs Actual — 2025", fontsize=13,
             fontweight="bold", pad=10)
ax.set_ylabel("Cubic Yards")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
ax.legend(loc="upper left", fontsize=9)

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(axis="y", alpha=0.3)

fig.autofmt_xdate(rotation=20, ha="right")
fig.tight_layout()
fig.savefig(FIG_PATH, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"\nChart saved: {FIG_PATH}")

# ── 6. MAPE ──────────────────────────────────────────────────────────────────
# Dec 2025 was downloaded on Dec 11 — only ~11 days of data, exclude from accuracy
partial_months = ["2025-12"]
full = merged[~merged["ds"].dt.to_period("M").astype(str).isin(partial_months)]
mape = (np.abs((full["y"] - full["yhat"]) / full["y"])).mean() * 100

print("\n-- Forecast accuracy (2025) ------------------------------------------")
print(f"{'Month':<12} {'Actual':>10} {'Forecast':>10} {'Error %':>9}")
print("-" * 46)
for _, row in merged.iterrows():
    partial = row["ds"].strftime("%Y-%m") in partial_months
    err = (row["y"] - row["yhat"]) / row["y"] * 100
    flag = "  [partial month]" if partial else ""
    print(f"{row['ds'].strftime('%b %Y'):<12} {row['y']:>10,.0f} {row['yhat']:>10,.0f} {err:>+8.1f}%{flag}")
print("-" * 46)
print(f"{'MAPE (11 full months)':<24} {mape:>8.1f}%")
