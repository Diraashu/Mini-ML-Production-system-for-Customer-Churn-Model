"""Repeatable training pipeline: load -> split -> train -> evaluate -> save."""
import sys
sys.path.append(".")
import argparse
import json
import os
from datetime import datetime

import joblib
import pandas as pd
import yaml
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split

from src.ml.data import clean
from src.ml.features import build_features
from src.ml.train import make_pipeline

# --- read config ---
parser = argparse.ArgumentParser()
parser.add_argument("--config", default="configs/train_config.yaml")
args = parser.parse_args()
with open(args.config) as f:
    cfg = yaml.safe_load(f)

target = cfg["data"]["target"]

# --- load + prepare (same shared code the API will use) ---
df = build_features(clean(pd.read_csv(cfg["data"]["train_path"])))
X = df.drop(columns=[target])
y = df[target]

# --- split (stratify keeps 26.5% churn rate in both halves) ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=cfg["data"]["test_size"],
    random_state=cfg["data"]["random_state"], stratify=y)

# --- train ---
pipe = make_pipeline(df, target)
pipe.fit(X_train, y_train)

# --- evaluate ---
proba = pipe.predict_proba(X_test)[:, 1]
preds = (proba >= 0.5).astype(int)
metrics = {
    "model_version": cfg["model"]["version"],
    "model_type": cfg["model"]["type"],
    "trained_at": datetime.now().isoformat(),
    "n_train": len(X_train), "n_test": len(X_test),
    "roc_auc": round(roc_auc_score(y_test, proba), 4),
    "accuracy": round(accuracy_score(y_test, preds), 4),
}
print(json.dumps(metrics, indent=2))

# --- save artifacts ---
os.makedirs(cfg["paths"]["models_dir"], exist_ok=True)
os.makedirs(cfg["paths"]["eval_dir"], exist_ok=True)
version = cfg["model"]["version"]
joblib.dump(pipe, f"{cfg['paths']['models_dir']}/model_v{version}.joblib")
with open(f"{cfg['paths']['eval_dir']}/eval_v{version}.json", "w") as f:
    json.dump(metrics, f, indent=2)
print(f"\nSaved model_v{version}.joblib and eval_v{version}.json")