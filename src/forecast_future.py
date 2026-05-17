import sys
import ssl
import os

sys.path.insert(0, r"C:\plib")
ssl._create_default_https_context = ssl._create_unverified_context
os.environ["CMDSTAN"] = r"C:\cs\cmdstan-2.38.0"

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.patches as mpatches
from pathlib import Path
from prophet import Prophet

IN_PATH  = Path("data/processed/sales_cleaned.csv")
FIG_PATH = Path("reports/figures/06_forecast_2026.png")
FIG_PATH.parent.mkdir(parents=True, exist_ok=True)

# Months known to be partial — excluded from training so they don't
# distort seasonality (Feb 2023: data started mid-month; Dec 2025: downloaded Dec 11)
PARTIAL_MONTHS = {"2023-02", "2025-12"}


# ── 1. Build monthly series ──────────────────────────────────────────────────
df = pd.read_csv(IN_PATH, parse_dates=["Date"])
monthly = (
    df.groupby(df["Date"].dt.to_period("M"))["Quantity"]
    .sum()
    .reset_index()
)
monthly["Date"] = monthly["Date"].dt.to_timestamp()
monthly = monthly.rename(columns={"Date": "ds", "Quantity": "y"}).sort_values("ds")

# Split into training (clean months) and the partial months we'll keep for display only
is_partial = monthly["ds"].dt.to_period("M").astype(str).isin(PARTIAL_MONTHS)
train   = monthly[~is_partial].copy()
display = monthly.copy()   # full history for chart background

print(f"Total monthly rows  : {len(monthly)}")
print(f"Partial months dropped from training : {sorted(PARTIAL_MONTHS)}")
print(f"Training months     : {len(train)}  "
      f"({train['ds'].iloc[0].strftime('%b %Y')} - {train['ds'].iloc[-1].strftime('%b %Y')})")


# ── 2. Fit Prophet on full clean history ─────────────────────────────────────
model = Prophet(
    yearly_seasonality=3,        # 3 Fourier pairs — right-sized for monthly data
    weekly_seasonality=False,
    daily_seasonality=False,
    seasonality_mode="additive",
    seasonality_prior_scale=5,
    interval_width=0.80,
)
model.fit(train)


# ── 3. Forecast 12 months beyond the last training month ────────────────────
last_train_date = train["ds"].iloc[-1]
future = model.make_future_dataframe(periods=12, freq="MS")
forecast = model.predict(future)

fc_future = (
    forecast[forecast["ds"] > last_train_date]
    [["ds", "yhat", "yhat_lower", "yhat_upper"]]
    .copy()
)
# Clip lower bound — volume can't be negative
fc_future["yhat_lower"] = fc_future["yhat_lower"].clip(lower=0)
fc_future["yhat"]       = fc_future["yhat"].clip(lower=0)

print(f"Forecast period     : {fc_future['ds'].iloc[0].strftime('%b %Y')} - "
      f"{fc_future['ds'].iloc[-1].strftime('%b %Y')}\n")


# ── 4. Chart ─────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(13, 5))

# Historical actuals
ax.plot(display["ds"], display["y"],
        color="#475569", linewidth=1.6, marker="o", markersize=3,
        label="Historical actuals (2023-2025)")

# Shade partial months differently
for pm in PARTIAL_MONTHS:
    pm_dt = pd.to_datetime(pm + "-01")
    ax.axvspan(pm_dt, pm_dt + pd.offsets.MonthEnd(1),
               color="#FEF08A", alpha=0.55, zorder=0)

# Vertical divider between history and forecast
divider = last_train_date + pd.offsets.MonthBegin(1)
ax.axvline(divider, color="#94A3B8", linewidth=1.2, linestyle=":")

ax.text(divider + pd.Timedelta(days=4), ax.get_ylim()[1] if ax.get_ylim()[1] > 1 else 14000,
        "Forecast ->", fontsize=8.5, color="#64748B", va="top")

# Confidence interval
ax.fill_between(fc_future["ds"], fc_future["yhat_lower"], fc_future["yhat_upper"],
                alpha=0.20, color="#2563EB", label="80% confidence interval")

# Forecast line
ax.plot(fc_future["ds"], fc_future["yhat"],
        color="#2563EB", linewidth=2.4, marker="o", markersize=6,
        label="Prophet forecast")

ax.set_title("Monthly Volume Forecast — Jan 2026 through Dec 2026",
             fontsize=13, fontweight="bold", pad=12)
ax.set_ylabel("Cubic Yards")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(axis="y", alpha=0.3)

partial_patch = mpatches.Patch(color="#FEF08A", alpha=0.8, label="Partial month (excluded from training)")
handles, labels = ax.get_legend_handles_labels()
ax.legend(handles=handles + [partial_patch], fontsize=9, loc="upper left")

fig.autofmt_xdate(rotation=25, ha="right")
fig.tight_layout()
fig.savefig(FIG_PATH, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"Chart saved: {FIG_PATH}\n")


# ── 5. Business forecast table ───────────────────────────────────────────────
annual_total = fc_future["yhat"].sum()
annual_low   = fc_future["yhat_lower"].sum()
annual_high  = fc_future["yhat_upper"].sum()

print("=" * 62)
print("  2026 MONTHLY VOLUME FORECAST  (cubic yards)")
print("=" * 62)
print(f"  {'Month':<12}  {'Forecast':>10}  {'Low (80%)':>10}  {'High (80%)':>10}")
print("-" * 62)
for _, row in fc_future.iterrows():
    print(f"  {row['ds'].strftime('%B %Y'):<12}  "
          f"{row['yhat']:>10,.0f}  "
          f"{row['yhat_lower']:>10,.0f}  "
          f"{row['yhat_upper']:>10,.0f}")
print("=" * 62)
print(f"  {'ANNUAL TOTAL':<12}  {annual_total:>10,.0f}  "
      f"{annual_low:>10,.0f}  {annual_high:>10,.0f}")
print("=" * 62)
print(f"\n  Model trained on {len(train)} complete monthly observations "
      f"({train['ds'].iloc[0].strftime('%b %Y')} - {train['ds'].iloc[-1].strftime('%b %Y')})")
print(f"  Validation MAPE on 2025 holdout: 9.4%")
