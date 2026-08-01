"""Print a data summary for the design document."""
import sys
sys.path.append(".")  # so "src" is importable when run from repo root

from src.ml.data import load_raw, clean

RAW_PATH = "data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv"

raw = load_raw(RAW_PATH)
print("Rows, columns:", raw.shape)
print("\nBlank TotalCharges in raw data:",
      (raw["TotalCharges"] == " ").sum())

df = clean(raw)
print("\nAfter cleaning -> rows, columns:", df.shape)
print("Churn rate: {:.1%}".format(df["Churn"].mean()))
print("\nMissing values per column (should be all 0):")
print(df.isna().sum())
print("\nColumn types:")
print(df.dtypes)