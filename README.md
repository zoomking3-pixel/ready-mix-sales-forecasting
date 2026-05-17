# Ready-Mix Concrete Sales Forecasting

A time-series forecasting project that predicts monthly concrete delivery volume (cubic yards) for a ready-mix concrete operation using three years of order history and Facebook Prophet. The pipeline covers everything from raw data ingestion through a production-ready 12-month forward forecast, and is designed to give operations and sales teams an actionable monthly volume outlook they can plan equipment, staffing, and material procurement against.

---

## Business Problem

Ready-mix concrete operations are capacity-constrained: trucks, drivers, batch plants, and aggregate inventory must be committed weeks or months in advance. Without a reliable volume forecast, managers either over-staff (waste) or under-staff (lost pours, unhappy customers). This project replaces gut-feel estimates with a data-driven monthly forecast that quantifies both the expected volume and the uncertainty band around it, so decisions are made with explicit confidence rather than assumption.

---

## Data Description

The dataset contains three years of concrete order line items (2023–2025) exported from an operations management system. Each row represents a single delivery and includes:

- **Order date** — used as the time axis for forecasting
- **Customer and project identifiers** — anonymized codes
- **Mix design** — the concrete product type (e.g., 3000 PSI, 4000 FAE)
- **Quantity** — cubic yards delivered per order
- **Plant and salesman codes** — operational routing attributes

Raw data arrived as six CSVs (two per year — a quantity view and a pricing/detail view) exported from separate report tabs. The pricing view was joined to the quantity view at the Customer + Item level to derive estimated revenue per order. Sensitive fields (customer names, pricing) are not published in this repository. The processed files in `data/processed/` contain only the columns needed for modeling.

**Scale:** ~9,700 order line items aggregated to 33 complete monthly observations for model training.

---

## Methods

| Step | Tool / Library |
|---|---|
| Data ingestion & joining | `pandas` — multi-file concat, cross-file column verification, left-merge pricing lookup |
| Data cleaning | `pandas` — null fills, datetime parsing, partial-month detection |
| Exploratory analysis | `matplotlib` — time series, top-product bar chart, seasonality profile |
| Forecasting model | `Facebook Prophet` — additive yearly seasonality (3 Fourier pairs), 80% uncertainty intervals |
| Accuracy evaluation | MAPE on 2025 holdout (model trained on 2023–2024 only) |

**Modeling decisions worth noting:**

- Prophet's default 10 Fourier terms for yearly seasonality is designed for daily data. With only ~22 monthly training points, this over-fits badly. Reducing to 3 Fourier pairs produced well-behaved seasonal curves and eliminated the negative-forecast artifacts seen in the default configuration.
- Two partial months (February 2023, when data collection started mid-month, and December 2025, when data was exported on the 11th) were detected automatically and excluded from training to prevent distorted seasonality estimates.
- Additive rather than multiplicative seasonality was chosen because multiplicative mode can produce nonsensical negative forecasts with fewer than three full years of training data.

---

## Key Results

| Metric | Value |
|---|---|
| Holdout test period | Full year 2025 (11 complete months) |
| MAPE on 2025 holdout | **9.4%** |
| 2026 annual volume forecast | **~137,400 cubic yards** |
| 80% confidence range | 118,600 – 156,100 cy |
| Strongest forecast months | October, June, September (~12,500–13,000 cy) |
| Softest forecast months | December / January (~8,900–9,500 cy) |

At a 9.4% MAPE, the typical error on a ~11,000 cy month is roughly ±1,000 cubic yards — precise enough to inform staffing and procurement decisions one to three months out.

![Monthly Forecast vs Actual 2025](reports/figures/05_forecast_vs_actual_2025.png)

![2026 Forward Forecast](reports/figures/06_forecast_2026.png)

---

## Project Structure

```
sales_forecasting/
├── data/
│   ├── raw/                        # Original CSV exports (not published)
│   └── processed/
│       ├── sales_combined.csv      # Merged & joined dataset
│       └── sales_cleaned.csv       # Cleaned dataset used for modeling
├── src/
│   ├── combine_raw_data.py         # Ingest, verify, and join the 6 raw CSVs
│   ├── clean_data.py               # Null handling, date parsing, feature columns
│   ├── explore_data.py             # Exploratory charts (4 figures)
│   ├── forecast_monthly_volume.py  # Model validation: train 2023-24, test 2025
│   └── forecast_future.py          # Production forecast: train all data, predict 2026
└── reports/
    └── figures/                    # All saved chart PNGs
```

---

## How to Run

### Requirements

```
pandas
matplotlib
prophet
cmdstanpy
numpy
```

Install Prophet (Windows users: Prophet's Stan backend has long file paths that exceed the Windows 260-character default limit — install to a short target path):

```bash
pip install prophet --target C:\plib
```

Then install the Stan backend to a short path:

```python
import sys, ssl
sys.path.insert(0, r"C:\plib")
ssl._create_default_https_context = ssl._create_unverified_context  # if behind a corporate proxy
import cmdstanpy
cmdstanpy.install_cmdstan(dir=r"C:\cs")
```

On macOS/Linux, a standard `pip install prophet` works without the path workaround.

### Script Execution Order

Run from the project root directory:

```bash
# 1. Merge the 6 raw CSVs and join pricing data
python src/combine_raw_data.py

# 2. Clean nulls, parse dates, add Year/Month columns
python src/clean_data.py

# 3. Generate exploratory charts (saved to reports/figures/)
python src/explore_data.py

# 4. Validate the model: train on 2023-2024, evaluate on 2025
python src/forecast_monthly_volume.py

# 5. Production forecast: train on all data, predict next 12 months
python src/forecast_future.py
```

Each script reads from `data/processed/` and writes its outputs (CSVs or PNGs) back to `data/processed/` or `reports/figures/`. Scripts 4 and 5 require Prophet and cmdstan to be installed.

---

## About the Author

Built by a 20+ year ready-mix concrete operations leader transitioning into data science and analytics.
