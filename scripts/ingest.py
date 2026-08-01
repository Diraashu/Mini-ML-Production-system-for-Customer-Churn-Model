"""Incremental batch ingestion (M10 pattern).
Appends new daily files to the master training table,
logs what was ingested, and never ingests a file twice."""
import sys
sys.path.append(".")
import glob
import json
import os
from datetime import datetime

import pandas as pd

INCOMING_DIR = "data/incoming"
MASTER_PATH = "data/training_data.csv"
STATE_PATH = "data/ingested_files.json"   # memory of what we already took
LOG_PATH = "data/ingestion_log.txt"

# 1. Load the "memory" of previously ingested files
if os.path.exists(STATE_PATH):
    with open(STATE_PATH) as f:
        already_ingested = set(json.load(f))
else:
    already_ingested = set()

# 2. Find new files
all_files = sorted(glob.glob(f"{INCOMING_DIR}/*.csv"))
new_files = [f for f in all_files if f not in already_ingested]

if not new_files:
    print("No new files to ingest.")
    sys.exit(0)

# 3. Append each new file to the master table
for path in new_files:
    new_data = pd.read_csv(path)
    if os.path.exists(MASTER_PATH):
        master = pd.read_csv(MASTER_PATH)
        master = pd.concat([master, new_data], ignore_index=True)
    else:
        master = new_data
    master.to_csv(MASTER_PATH, index=False)
    already_ingested.add(path)

    # 4. Log what happened (file, rows, timestamp)
    line = (f"{datetime.now().isoformat()} | ingested {path} | "
            f"{len(new_data)} rows | master now {len(master)} rows")
    print(line)
    with open(LOG_PATH, "a") as f:
        f.write(line + "\n")

# 5. Save updated memory
with open(STATE_PATH, "w") as f:
    json.dump(sorted(already_ingested), f, indent=2)