import pandas as pd
from pathlib import Path

RAW_DIR = Path("data/raw")
OUT_PATH = Path("data/processed/sales_combined.csv")
HEADER_ROWS = 1  # the 6-line metadata block is one quoted multi-line CSV field

# Columns repeated as grand-total summaries on every row — drop them
GRAND_TOTAL_COLS = {"Total Quantity", "Quantity?", "Avg Price?", "Subtotal?", "Tax", "Total"}

JOIN_KEY = ["Customer Code", "Item Code"]


def load_base(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, skiprows=HEADER_ROWS, thousands=",")
    df = df.drop(columns=[c for c in GRAND_TOTAL_COLS if c in df.columns])
    df["source_file"] = path.name
    return df


def load_detail(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, skiprows=HEADER_ROWS, thousands=",")
    df = df.drop(columns=[c for c in GRAND_TOTAL_COLS if c in df.columns])
    return df


def build_pricing_lookup(detail_frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Aggregate all detail files to mean unit price + stable attributes per Customer+Item."""
    detail = pd.concat(detail_frames, ignore_index=True)

    # Take the mode (most common value) for categorical attributes
    def mode_first(s):
        m = s.dropna().mode()
        return m.iloc[0] if not m.empty else pd.NA

    agg = detail.groupby(JOIN_KEY, as_index=False).agg(
        avg_unit_price=("Avg Price", "mean"),
        plant_code=("Plant Code", mode_first),
        credit_code=("Credit Code", mode_first),
        salesman=("Salesman", mode_first),
    )
    return agg


def main():
    base_paths = sorted(RAW_DIR.glob("Sales Production [0-9][0-9][0-9][0-9].csv"))
    detail_paths = sorted(RAW_DIR.glob("Sales Production [0-9][0-9][0-9][0-9](2).csv"))

    if not base_paths:
        raise FileNotFoundError(f"No base CSV files found in {RAW_DIR}")
    if not detail_paths:
        raise FileNotFoundError(f"No detail (2) CSV files found in {RAW_DIR}")

    # --- Verify base files share the same columns ---
    base_frames = [load_base(p) for p in base_paths]
    base_col_sets = [set(df.columns) - {"source_file"} for df in base_frames]
    if len(set(frozenset(s) for s in base_col_sets)) > 1:
        for p, cols in zip(base_paths, base_col_sets):
            print(f"  {p.name}: {sorted(cols)}")
        raise ValueError("Base files do not share the same columns — inspect the files above.")
    print(f"Base file column check passed ({len(base_paths)} files).")

    # --- Verify detail files share the same columns ---
    detail_frames = [load_detail(p) for p in detail_paths]
    detail_col_sets = [set(df.columns) for df in detail_frames]
    if len(set(frozenset(s) for s in detail_col_sets)) > 1:
        for p, cols in zip(detail_paths, detail_col_sets):
            print(f"  {p.name}: {sorted(cols)}")
        raise ValueError("Detail files do not share the same columns — inspect the files above.")
    print(f"Detail file column check passed ({len(detail_paths)} files).")

    # --- Concatenate base rows (these carry Date) ---
    base = pd.concat(base_frames, ignore_index=True)

    # --- Build pricing lookup from detail files ---
    pricing = build_pricing_lookup(detail_frames)
    unmatched_in_pricing = len(pricing)

    # --- Left-join pricing onto base ---
    combined = base.merge(pricing, on=JOIN_KEY, how="left")

    # Add estimated revenue column
    combined["est_revenue"] = combined["Quantity"] * combined["avg_unit_price"]

    matched_rows = combined["avg_unit_price"].notna().sum()
    print(f"\nPricing match rate : {matched_rows:,} / {len(combined):,} rows "
          f"({matched_rows / len(combined) * 100:.1f}%)")
    print(f"Pricing lookup     : {unmatched_in_pricing} unique Customer+Item combinations")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(OUT_PATH, index=False)

    print(f"\nTotal rows         : {len(combined):,}")
    print(f"Columns            : {list(combined.columns)}")
    print(f"Saved to           : {OUT_PATH}")


if __name__ == "__main__":
    main()
