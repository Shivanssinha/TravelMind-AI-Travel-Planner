import json
from pathlib import Path

import pandas as pd

D = Path(__file__).resolve().parent
data = json.load(open(D.parent / "data" / "destinations.json", encoding="utf-8"))
if isinstance(data, dict) and "destinations" in data:
    data = data["destinations"]
elif isinstance(data, dict):
    data = list(data.values())
by_id = {d.get("id"): d for d in data}

labels = pd.read_csv(D / "labels.csv")
skip = {"id", "name", "state", "vibes", "description", "highlights", "food_specialties"}
rows = []
for i, r in labels.iterrows():
    d = by_id.get(r["destination_id"], {})
    v = d.get("vibes", "")
    vibes = ", ".join(v) if isinstance(v, list) else str(v)
    facts = {k: x for k, x in d.items() if k not in skip}
    rows.append({
        "row_id": i + 1,
        "query": r["query"],
        "destination": d.get("name", r["destination_id"]),
        "state": d.get("state", ""),
        "vibes": vibes,
        "description": str(d.get("description", ""))[:250],
        "facts": json.dumps(facts, ensure_ascii=False)[:350],
    })

out = pd.DataFrame(rows)
out.to_csv(D / "labels_all_for_gpt.csv", index=False, encoding="utf-8-sig")
print(len(out), "rows,", out["query"].nunique(), "queries -> labels_all_for_gpt.csv")