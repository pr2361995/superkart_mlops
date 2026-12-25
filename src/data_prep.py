"""Clean the registered dataset, drop unneeded columns and save train/test splits.

Run from the repository root:  python src/data_prep.py
Outputs: data/processed/train.csv and data/processed/test.csv
"""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

RAW_PATH = Path("data/SuperKart.csv")          # loaded directly from the repo's data folder
OUT_DIR = Path("data/processed")
TARGET = "Product_Store_Sales_Total"
RANDOM_STATE = 42
TEST_SIZE = 0.2


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # 1. Remove exact duplicate rows
    before = len(df)
    df = df.drop_duplicates()
    print(f"Duplicates removed: {before - len(df)}")

    # 2. Standardise inconsistent category labels ('reg' means 'Regular')
    df["Product_Sugar_Content"] = df["Product_Sugar_Content"].replace({"reg": "Regular"})

    # 3. Feature engineering: keep the product category code from the ID (FD / NC / DR)
    df["Product_Id_Prefix"] = df["Product_Id"].str[:2]

    # 4. Remove unnecessary columns
    #    - Product_Id: unique per row, an identifier with no predictive value
    #    - Store_Id:   one-to-one with the store attributes already present (size, tier, type, year)
    df = df.drop(columns=["Product_Id", "Store_Id"])

    # 5. Drop rows with a missing target (none in the current data, but keeps the pipeline safe)
    df = df.dropna(subset=[TARGET])
    return df


def main() -> None:
    df = pd.read_csv(RAW_PATH)
    print(f"Loaded {RAW_PATH}: {df.shape}")
    df = clean(df)
    print(f"Cleaned data: {df.shape}")
    print("Sugar content labels:", sorted(df["Product_Sugar_Content"].unique()))

    train, test = train_test_split(df, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train.to_csv(OUT_DIR / "train.csv", index=False)
    test.to_csv(OUT_DIR / "test.csv", index=False)
    print(f"Saved train {train.shape} -> {OUT_DIR / 'train.csv'}")
    print(f"Saved test  {test.shape} -> {OUT_DIR / 'test.csv'}")


if __name__ == "__main__":
    main()
