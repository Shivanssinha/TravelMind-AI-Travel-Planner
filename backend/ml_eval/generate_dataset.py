"""
Generates evaluation label templates:
1. backend/ml_eval/labels.csv (for human annotators, relevant column blank, candidates shuffled)
2. backend/ml_eval/labels_proxy.csv (automatic rule-based proxy labels for pipeline sanity checks)
"""
import sys
import json
import random
import csv
from pathlib import Path

# Add backend directory to sys.path
backend_dir = Path(__file__).parent.parent
sys.path.insert(0, str(backend_dir))

from search.minsearch import Index
from ranking.scorer import rank_destinations, score_destination
from ml_eval.queries import QUERIES

RANDOM_SEED = 42
random.seed(RANDOM_SEED)

DATA_PATH = backend_dir / "data" / "destinations.json"
with open(DATA_PATH, "r", encoding="utf-8") as f:
    DESTINATIONS = json.load(f)

# Fit minsearch
SEARCH_INDEX = Index(
    text_fields=["name", "description", "vibes", "highlights", "food_specialties", "state", "region"],
    keyword_fields=["state", "region"],
)
SEARCH_INDEX.fit(DESTINATIONS)

BOOST = {
    "name": 4.0,
    "vibes": 3.5,
    "description": 1.5,
    "highlights": 2.0,
    "food_specialties": 1.0,
    "state": 2.5,
    "region": 2.0,
}

SYNONYMS = {
    "mountains": ["mountains", "hill station", "snow", "trekking", "alpine", "hills"],
    "beach": ["beach", "coastal", "sea", "water sports", "island", "snorkeling", "scuba"],
    "heritage": ["heritage", "history", "architecture", "ruins", "fort", "temple", "palace"],
    "adventure": ["adventure", "trekking", "rafting", "paragliding", "skiing", "climbing"],
    "wildlife": ["wildlife", "safari", "tiger", "forest", "national park"],
    "spiritual": ["spiritual", "pilgrimage", "temple", "meditation", "yoga"],
    "offbeat": ["offbeat", "remote", "hidden", "backpacker", "unexplored"],
    "desert": ["desert", "sand dunes", "camel safari", "arid"],
    "backwaters": ["backwaters", "houseboat", "boat", "lagoon", "river"],
    "nature": ["nature", "forest", "waterfall", "biodiversity", "flora"],
    "honeymoon": ["honeymoon", "romantic", "couple"],
    "family": ["family", "kids"],
}


def compute_proxy_relevance(q_item: dict, dest: dict) -> int:
    """
    Computes rule-based PROXY relevance for pipeline benchmarking.
    NOTE: Circularity Warning:
    This relies on the same structured attributes (vibes, budget, month, group)
    used by scorer.py. Proxy scores measure system alignment with structured rules,
    NOT independent human ground truth!
    """
    group = q_item["group"]
    exact_target = q_item.get("exact_target")

    # 1. Exact query:
    if group == "exact" and exact_target:
        target_norm = exact_target.strip().lower()
        d_name = dest.get("name", "").strip().lower()
        d_id = dest.get("id", "").strip().lower()
        if target_norm == d_name or target_norm == d_id or target_norm in d_name:
            return 1
        return 0

    # 2. Vague / Constrained queries:
    req_vibes = [v.lower() for v in q_item.get("vibes", [])]
    dest_vibes = set(v.lower() for v in dest.get("vibes", []))

    # Vibe overlap check (exact or synonym match)
    vibe_ok = False
    if not req_vibes:
        vibe_ok = True
    else:
        for rv in req_vibes:
            if rv in dest_vibes:
                vibe_ok = True
                break
            syns = SYNONYMS.get(rv, [])
            if any(s in dest_vibes for s in syns):
                vibe_ok = True
                break

    if not vibe_ok:
        return 0

    # Budget check (allow up to 25% over budget)
    budget = q_item.get("budget", 0)
    if budget > 0:
        cost = dest.get("avg_cost_mid", 0)
        if cost > budget * 1.3:
            return 0

    # Season check
    month = q_item.get("month")
    best_months = dest.get("best_months", [])
    if month and best_months:
        # Accept if in best_months or adjacent month
        if month not in best_months:
            # Check adjacent month for flexibility
            adj = [(month - 2) % 12 + 1, month % 12 + 1]
            if not any(m in best_months for m in adj):
                return 0

    # Group fit check
    grp = q_item.get("group_type", "")
    if grp:
        suitability = dest.get("group_suitability", {}).get(grp.lower(), 0.5)
        if suitability < 0.5:
            return 0

    return 1


def main():
    dest_by_id = {d["id"]: d for d in DESTINATIONS}
    all_dest_ids = list(dest_by_id.keys())

    human_rows = []
    proxy_rows = []

    for q_item in QUERIES:
        q_id = q_item["id"]
        q_text = q_item["query"]
        vibes = q_item["vibes"]
        budget = q_item["budget"]
        days = q_item["days"]
        grp = q_item["group_type"]
        month = q_item["month"]

        # Run pipeline retrieval
        query_parts = vibes + ([q_text] if q_text else [])
        query_str = " ".join(query_parts)

        if query_str.strip():
            candidates = SEARCH_INDEX.search(query=query_str, boost=BOOST, top_k=len(DESTINATIONS))
        else:
            candidates = DESTINATIONS[:]

        ranked = rank_destinations(
            destinations=candidates,
            vibes=vibes,
            budget_per_day=budget,
            days=days,
            group_type=grp,
            travel_month=month,
            top_k=25,
        )

        top10 = [d["id"] for d in ranked[:10]]

        # Ensure exact target is in candidate pool for exact queries if present
        if q_item.get("exact_target"):
            exact_id = next((d["id"] for d in DESTINATIONS if d["name"].lower() == q_item["exact_target"].lower()), None)
            if exact_id and exact_id not in top10:
                top10.append(exact_id)

        # Sample 3 random negatives from outside top 20
        top20_set = set(d["id"] for d in ranked[:20])
        neg_candidates = [did for did in all_dest_ids if did not in top20_set]
        negatives = random.sample(neg_candidates, 3)

        combined_pool = list(set(top10 + negatives))
        # Shuffle candidates with fixed seed so annotators do not see system rank
        random.shuffle(combined_pool)

        # Format display query string
        display_q = q_text if q_text else f"Constraints: vibes={vibes}, budget={budget}, days={days}, group={grp}, month={month}"

        for did in combined_pool:
            d_name = dest_by_id[did]["name"]
            # Human label row (relevant blank, no scores)
            human_rows.append({
                "query": display_q,
                "destination_id": did,
                "relevant": "",
                "labeled_by": "",
            })

            # Proxy label row
            p_rel = compute_proxy_relevance(q_item, dest_by_id[did])
            proxy_rows.append({
                "query": display_q,
                "destination_id": did,
                "relevant": p_rel,
                "labeled_by": "PROXY_RULES",
            })

    # Write labels.csv
    labels_csv_path = backend_dir / "ml_eval" / "labels.csv"
    with open(labels_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["query", "destination_id", "relevant", "labeled_by"])
        writer.writeheader()
        writer.writerows(human_rows)

    # Write labels_proxy.csv
    proxy_csv_path = backend_dir / "ml_eval" / "labels_proxy.csv"
    with open(proxy_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["query", "destination_id", "relevant", "labeled_by"])
        writer.writeheader()
        writer.writerows(proxy_rows)

    print(f"Generated {len(human_rows)} evaluation pairs across {len(QUERIES)} queries.")
    print(f"Human label template: {labels_csv_path}")
    print(f"Proxy label dataset:  {proxy_csv_path}")


if __name__ == "__main__":
    main()

