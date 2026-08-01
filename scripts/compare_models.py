"""Champion-vs-challenger evaluation with a guardrail promotion rule (M6)."""
import sys
sys.path.append(".")
import json
import os
import shutil
from datetime import datetime

import joblib
import pandas as pd
import yaml
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split

from src.ml.data import clean
from src.ml.features import build_features
from src.ml.train import make_pipeline

with open("configs/train_config.yaml") as f:
    cfg = yaml.safe_load(f)

target = cfg["data"]["target"]
df = build_features(clean(pd.read_csv(cfg["data"]["train_path"])))
X = df.drop(columns=[target])
y = df[target]

# Identical split for both models = fair comparison
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=cfg["data"]["test_size"],
    random_state=cfg["data"]["random_state"], stratify=y)

results = {}
for role in ["baseline", "candidate"]:
    mtype = cfg["promotion"][f"{role}_type"]
    pipe = make_pipeline(df, target, mtype)
    pipe.fit(X_train, y_train)
    proba = pipe.predict_proba(X_test)[:, 1]
    results[role] = {
        "model_type": mtype,
        "roc_auc": round(roc_auc_score(y_test, proba), 4),
        "accuracy": round(accuracy_score(y_test, (proba >= .5).astype(int)), 4),
    }
    joblib.dump(pipe, f"models/{role}_{mtype}.joblib")

b, c = results["baseline"], results["candidate"]
print(json.dumps(results, indent=2))

# --- guardrail rule ---
promote = (c["roc_auc"] >= cfg["promotion"]["min_auc"] and
           c["roc_auc"] >= b["roc_auc"] - cfg["promotion"]["max_auc_drop"])

decision = {
    "compared_at": datetime.now().isoformat(),
    "baseline": b, "candidate": c,
    "rule": (f"promote if candidate AUC >= {cfg['promotion']['min_auc']} "
             f"and >= baseline AUC - {cfg['promotion']['max_auc_drop']}"),
    "decision": "PROMOTE candidate" if promote else "KEEP baseline",
}
winner = "candidate" if promote else "baseline"
decision["production_model"] = results[winner]["model_type"]

# The promoted model becomes "current" - what the API will serve
shutil.copy(f"models/{winner}_{results[winner]['model_type']}.joblib",
            "models/model_current.joblib")
with open("models/current_version.json", "w") as f:
    json.dump({"model_version": "1.0.0",
               "model_type": results[winner]["model_type"]}, f, indent=2)

os.makedirs("artifacts/eval", exist_ok=True)
with open("artifacts/eval/comparison_report.json", "w") as f:
    json.dump(decision, f, indent=2)

print("\nDECISION:", decision["decision"])
print("models/model_current.joblib is now:", decision["production_model"])