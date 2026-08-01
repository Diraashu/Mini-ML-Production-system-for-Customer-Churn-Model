"""Build the offline feature table from raw data."""
import sys
sys.path.append(".")

from src.ml.data import load_raw, clean
from src.ml.features import build_features

RAW_PATH = "data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv"
OUT_PATH = "data/features.csv"

df = build_features(clean(load_raw(RAW_PATH)))
df.to_csv(OUT_PATH, index=False)

print(f"Offline feature table saved to {OUT_PATH}")
print("Rows, columns:", df.shape)
print("\nNew feature preview:")
print(df[["tenure_bucket", "num_services", "avg_monthly_spend",
          "is_new_customer", "auto_payment", "spend_per_service"]].head())