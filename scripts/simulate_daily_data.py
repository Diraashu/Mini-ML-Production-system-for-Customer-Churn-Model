"""Split the raw CSV into 3 'daily' files to simulate data arriving."""
import sys
sys.path.append(".")
import pandas as pd

RAW_PATH = "data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv"

df = pd.read_csv(RAW_PATH)
chunks = [df.iloc[0:3000], df.iloc[3000:5500], df.iloc[5500:]]

for i, chunk in enumerate(chunks, start=1):
    out = f"data/incoming/day_{i}.csv"
    chunk.to_csv(out, index=False)
    print(f"Wrote {out}: {len(chunk)} rows")