import json
import sys
from pathlib import Path

import pandas as pd

D = Path(__file__).resolve().parent
split = json.load(open(D / "results" / "train_test_split.json", encoding="utf-8"))
if "test_queries" not in split:
    print("Keys found in split file:", list(split.keys()))
    sys.exit("No 'test_queries' key - paste this output to Claude.")
test_q = {q["query"] for q in split["test_queries"] if q["query"]}
test_q |= {
    "Constraints: vibes=['beach'], budget=1200, days=4, group=solo, month=1",
    "Constraints: vibes=['heritage'], budget=1100, days=2, group=solo, month=2",
    "Constraints: vibes=['family', 'heritage'], budget=2500, days=4, group=family, month=12",
    "Constraints: vibes=['beach', 'party'], budget=2200, days=3, group=friends, month=12",
}

labels = pd.read_csv(D / "labels.csv")
proxy = pd.read_csv(D / "labels_proxy.csv")
mode = sys.argv[1] if len(sys.argv) > 1 else "split"

if mode == "split":
    t = labels[labels["query"].isin(test_q)].copy()
    t["relevant"] = ""
    t["labeled_by"] = ""
    t.to_csv(D / "labels_to_label.csv", index=False, encoding="utf-8-sig")
    print(len(t), "rows,", t["query"].nunique(), "queries -> labels_to_label.csv")

elif mode == "merge":
    h = pd.read_csv(D / "labels_to_label.csv", encoding="utf-8-sig")
    rel = pd.to_numeric(h["relevant"], errors="coerce")
    bad = h[~rel.isin([0, 1])]
    if len(bad) > 0:
        print("Rows with a blank or invalid 'relevant' value:", len(bad))
        print(bad.head(10).to_string())
        sys.exit("Fill every row with 0 or 1, then run merge again.")
    h["relevant"] = rel.astype(int)
    h["labeled_by"] = h["labeled_by"].fillna("human")
    train_rows = proxy[~proxy["query"].isin(test_q)].copy()
    train_rows["labeled_by"] = "PROXY_train_only"
    out = pd.concat([train_rows, h[["query", "destination_id", "relevant", "labeled_by"]]])
    if len(out) != len(labels):
        print("Warning: row count", len(out), "differs from labels.csv", len(labels))
    out.to_csv(D / "labels_hybrid.csv", index=False)
    print("Saved labels_hybrid.csv with", len(out), "rows;", len(h), "are human-labelled")
    print("Human labels: positive", int(h["relevant"].sum()), "negative", int((h["relevant"] == 0).sum()))