"""Register the SuperKart dataset: check it exists, validate its schema and print a summary.

Exit code is non-zero if validation fails, so the CI pipeline stops before any training happens.
Run from the repository root:  python src/data_register.py
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

DATA_PATH = Path("data/SuperKart.csv")
REGISTRY_PATH = Path("data/data_registry.json")

# Expected schema: column -> pandas dtype kind ("f" float, "i" integer, "O" text)
EXPECTED_COLUMNS = {
    "Product_Id": "O",
    "Product_Weight": "f",
    "Product_Sugar_Content": "O",
    "Product_Allocated_Area": "f",
    "Product_Type": "O",
    "Product_MRP": "f",
    "Store_Id": "O",
    "Store_Establishment_Year": "i",
    "Store_Size": "O",
    "Store_Location_City_Type": "O",
    "Store_Type": "O",
    "Product_Store_Sales_Total": "f",
}


def kind(series: pd.Series) -> str:
    """Return 'O' for any text column (object or the pandas string dtype), else the numpy kind."""
    if pd.api.types.is_string_dtype(series) or series.dtype == object:
        return "O"
    return series.dtype.kind


def validate(df: pd.DataFrame) -> list:
    errors = []
    missing = set(EXPECTED_COLUMNS) - set(df.columns)
    extra = set(df.columns) - set(EXPECTED_COLUMNS)
    if missing:
        errors.append(f"Missing columns: {sorted(missing)}")
    if extra:
        errors.append(f"Unexpected columns: {sorted(extra)}")
    for col, expected in EXPECTED_COLUMNS.items():
        if col in df.columns and kind(df[col]) != expected:
            errors.append(f"{col}: expected kind '{expected}', found '{kind(df[col])}'")
    if df.empty:
        errors.append("Dataset is empty")
    if "Product_Store_Sales_Total" in df.columns and (df["Product_Store_Sales_Total"] < 0).any():
        errors.append("Negative values found in target column")
    return errors


def main() -> None:
    if not DATA_PATH.exists():
        sys.exit(f"[FAIL] Dataset not found at {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    errors = validate(df)
    if errors:
        print("[FAIL] Validation errors:")
        for e in errors:
            print("  -", e)
        sys.exit(1)

    print("[OK] All", len(EXPECTED_COLUMNS), "expected columns present with the expected types")
    print(f"\nDataset summary  ->  {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"Missing values    ->  {int(df.isna().sum().sum())}")
    print(f"Duplicate rows    ->  {int(df.duplicated().sum())}")
    print("\nNumeric columns:")
    print(df.describe().T.round(2).to_string())
    print("\nCategorical columns (unique values):")
    for col in df.select_dtypes(exclude="number").columns:
        print(f"  {col:<28} {df[col].nunique():>5}")

    # Register the dataset: a small metadata record that is committed with the repo
    registry = {
        "dataset": DATA_PATH.name,
        "path": str(DATA_PATH),
        "registered_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "rows": int(df.shape[0]),
        "columns": list(df.columns),
        "target": "Product_Store_Sales_Total",
    }
    REGISTRY_PATH.write_text(json.dumps(registry, indent=2))
    print(f"\n[OK] Dataset registered -> {REGISTRY_PATH}")


if __name__ == "__main__":
    main()
