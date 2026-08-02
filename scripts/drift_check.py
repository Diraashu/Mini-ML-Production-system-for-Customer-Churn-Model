"""Data drift / quality check (M5 pattern).
Compares a new batch of data against training data statistics."""
import sys
sys.path.append(".")
import json
import os

import pandas as pd

TRAIN_PATH = "data/training_data.csv"
NUMERIC_COLS = ["tenure", "MonthlyCharges"]
CAT_COL = "Contract"
Z_THRESHOLD = 3.0          # alert if new mean is >3 std errors away

new_batch_path = sys.argv[1] if len(sys.argv) > 1 else "data/incoming/day_3.csv"

train = pd.read_csv(TRAIN_PATH)
new = pd.read_csv(new_batch_path)

alerts = []
report = {"checked_file": new_batch_path, "n_rows": len(new), "checks": []}

# --- Check 1: missing values in the new batch ---
null_counts = new[NUMERIC_COLS + [CAT_COL]].isna().sum()
for col, n in null_counts.items():
    report["checks"].append({"check": f"nulls_{col}", "value": int(n)})
    if n > 0:
        alerts.append(f"DATA QUALITY: {n} missing values in {col}")

# --- Check 2: mean shift on numeric features ---
for col in NUMERIC_COLS:
    t_mean, t_std = train[col].mean(), train[col].std()
    n_mean = new[col].mean()
    # standard error of the new batch mean
    z = abs(n_mean - t_mean) / (t_std / len(new) ** 0.5)
    report["checks"].append({
        "check": f"mean_shift_{col}",
        "train_mean": round(t_mean, 2), "new_mean": round(n_mean, 2),
        "z_score": round(z, 1)})
    if z > Z_THRESHOLD:
        alerts.append(f"DRIFT: {col} mean moved {t_mean:.1f} -> {n_mean:.1f} "
                      f"(z={z:.1f})")

# --- Check 3: unseen categories ---
unseen = set(new[CAT_COL].dropna()) - set(train[CAT_COL].dropna())
if unseen:
    alerts.append(f"SCHEMA: unseen {CAT_COL} values: {unseen}")
report["checks"].append({"check": f"unseen_{CAT_COL}", "value": list(unseen)})

report["alerts"] = alerts
report["status"] = "ALERT" if alerts else "OK"

os.makedirs("artifacts/monitoring", exist_ok=True)
with open("artifacts/monitoring/drift_report.json", "w") as f:
    json.dump(report, f, indent=2)

print(json.dumps(report, indent=2))
print("\nSTATUS:", report["status"])