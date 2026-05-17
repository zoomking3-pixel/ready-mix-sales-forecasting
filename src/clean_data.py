import pandas as pd
from pathlib import Path

IN_PATH = Path("data/processed/sales_combined.csv")
OUT_PATH = Path("data/processed/sales_cleaned.csv")


def main():
    df = pd.read_csv(IN_PATH)

    df["Project Code"] = df["Project Code"].fillna("UNASSIGNED")
    df["Project Name"] = df["Project Name"].fillna("UNASSIGNED")
    df["salesman"] = df["salesman"].fillna("UNKNOWN")

    df["Date"] = pd.to_datetime(df["Date"], format="%m/%d/%Y")
    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month

    # Drop the 'year' column added during the earlier summary step if present
    df = df.drop(columns=["year"], errors="ignore")

    df.to_csv(OUT_PATH, index=False)

    print(f"Saved {len(df):,} rows to {OUT_PATH}")
    print(f"\nNull check:")
    nulls = df.isnull().sum()
    nulls = nulls[nulls > 0]
    print("  None." if nulls.empty else nulls.to_string())

    print(f"\nFirst 5 rows:")
    print(df.head().to_string(index=False))


if __name__ == "__main__":
    main()
