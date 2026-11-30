import json
from pathlib import Path

import pandas as pd

D = Path(__file__).resolve().parent
s = json.load(open(D / "results" / "train_test_split.json", encoding="utf-8"))
lq = set(pd.read_csv(D / "labels.csv")["query"])
print("test queries in split:", len(s["test_queries"]))
for q in s["test_queries"]:
    flag = "IN labels" if q["query"] in lq else "NOT IN labels"
    print(q["id"], q["group"], flag, "|", repr(q["query"]))
print("--- queries in labels.csv:", len(lq))
for q in sorted(lq):
    print(repr(q))