"""Append-only experiment registry (every run, including failures)."""
import os, json, csv, datetime
from .data import ROOT
REG = os.path.join(ROOT, "experiments", "registry.csv")
FIELDS = ["id", "time", "model", "stage", "description", "objective", "selection", "params", "metrics", "notes"]

def log(**kw):
    new = not os.path.exists(REG)
    row = {k: kw.get(k, "") for k in FIELDS}
    row["time"] = datetime.datetime.now().isoformat(timespec="seconds")
    for k in ("params", "metrics"):
        if not isinstance(row[k], str):
            row[k] = json.dumps(row[k], default=float)
    with open(REG, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new: w.writeheader()
        w.writerow(row)
