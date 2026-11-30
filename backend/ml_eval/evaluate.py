import embed_init
"""
Evaluation Engine for TravelMind (Baselines & Ablation Study).
Computes:
  1. Baselines Comparison:
     (a) TF-IDF only
     (b) Embeddings only
     (c) Hand-weighted 8-signal scorer
     (d) Full two-stage pipeline
  2. Exact Destination Recovery (Rank of named destination)
  3. Ablation Study:
     Removing one signal at a time, reporting metric drops, top-3 drift %, and budget satisfaction %.

Outputs markdown tables and CSVs in results directory, marked with PROXY if using proxy labels.
"""
import sys
import os
import json
import argparse
import random
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd

backend_dir = Path(__file__).parent.parent
sys.path.insert(0, str(backend_dir))

from search.minsearch import Index
from ranking import scorer
from ml_eval.queries import QUERIES
from ml_eval.markdown_util import df_to_markdown

DEFAULT_SEED = 42

BOOST = {
    "name": 4.0,
    "vibes": 3.5,
    "description": 1.5,
    "highlights": 2.0,
    "food_specialties": 1.0,
    "state": 2.5,
    "region": 2.0,
}


def load_data():
    data_path = backend_dir / "data" / "destinations.json"
    with open(data_path, "r", encoding="utf-8") as f:
        destinations = json.load(f)

    search_index = Index(
        text_fields=["name", "description", "vibes", "highlights", "food_specialties", "state", "region"],
        keyword_fields=["state", "region"],
    )
    search_index.fit(destinations)
    return destinations, search_index


def get_train_test_split(seed=DEFAULT_SEED):
    random.seed(seed)
    # Stratified split by group
    exact_q = [q for q in QUERIES if q["group"] == "exact"]
    vague_q = [q for q in QUERIES if q["group"] == "vague"]
    constr_q = [q for q in QUERIES if q["group"] == "constrained"]

    random.shuffle(exact_q)
    random.shuffle(vague_q)
    random.shuffle(constr_q)

    # 70% train / 30% test
    # 14 -> 9 train, 5 test
    # 14 -> 9 train, 5 test
    # 14 -> 10 train, 4 test
    train_queries = exact_q[:9] + vague_q[:9] + constr_q[:10]
    test_queries = exact_q[9:] + vague_q[9:] + constr_q[10:]

    return train_queries, test_queries


def calculate_metrics(ranked_dest_ids: list[str], ground_truth: dict[str, int], k: int = 5):
    """
    Computes Precision@k, MRR, and NDCG@k given a ranked list and ground truth relevance.
    """
    top_k = ranked_dest_ids[:k]
    rel_scores = [ground_truth.get(did, 0) for did in top_k]

    # Precision@k
    prec_at_k = sum(rel_scores) / k

    # MRR (first relevant item)
    mrr = 0.0
    for idx, did in enumerate(ranked_dest_ids):
        if ground_truth.get(did, 0) == 1:
            mrr = 1.0 / (idx + 1)
            break

    # NDCG@k
    dcg = 0.0
    for i, rel in enumerate(rel_scores):
        if rel > 0:
            dcg += rel / np.log2(i + 2)  # i=0 -> log2(2)=1

    # Ideal DCG
    all_rels = sorted(ground_truth.values(), reverse=True)
    ideal_rels = all_rels[:k]
    idcg = 0.0
    for i, rel in enumerate(ideal_rels):
        if rel > 0:
            idcg += rel / np.log2(i + 2)

    ndcg = (dcg / idcg) if idcg > 0.0 else 0.0

    return {
        f"precision@{k}": prec_at_k,
        "mrr": mrr,
        f"ndcg@{k}": ndcg,
    }


def run_evaluation(labels_path: Path, results_dir: Path, seed=DEFAULT_SEED):
    results_dir.mkdir(parents=True, exist_ok=True)
    is_proxy = "proxy" in labels_path.name.lower()
    suffix = "_PROXY" if is_proxy else "_HUMAN"

    destinations, search_index = load_data()
    dest_by_id = {d["id"]: d for d in destinations}

    # Load labels
    df_labels = pd.read_csv(labels_path)
    df_labels = df_labels.dropna(subset=["relevant"])
    df_labels["relevant"] = df_labels["relevant"].astype(int)

    # Map: query_str -> {dest_id: rel}
    labels_map = defaultdict(dict)
    for _, row in df_labels.iterrows():
        labels_map[row["query"]][row["destination_id"]] = int(row["relevant"])

    train_q, test_q = get_train_test_split(seed=seed)

    # Save train/test split manifest
    split_manifest = {
        "random_seed": seed,
        "train_queries": [{"id": q["id"], "group": q["group"], "query": q["query"]} for q in train_q],
        "test_queries": [{"id": q["id"], "group": q["group"], "query": q["query"]} for q in test_q],
    }
    with open(results_dir / "train_test_split.json", "w", encoding="utf-8") as f:
        json.dump(split_manifest, f, indent=2)

    n_pos = int(df_labels["relevant"].sum())
    n_neg = int((df_labels["relevant"] == 0).sum())
    print(f"Total queries: {len(QUERIES)} | Train queries: {len(train_q)} | Held-out test queries: {len(test_q)}")
    print(f"Total labeled candidate rows: {len(df_labels)} ({n_pos} positive, {n_neg} negative)")
    if len(test_q) < 20:
        print(f"Note: Held-out test set has {len(test_q)} queries. Confidence intervals and metric variances should be interpreted with this sample size in mind.")

    # ── 1. Evaluate Baselines on Held-Out Test Queries ─────────────────────
    baseline_records = {
        "TF-IDF only": [],
        "Embeddings only": [],
        "Hand-weighted 8-signal": [],
        "Full two-stage pipeline": [],
    }

    exact_rank_records = []

    for q_item in test_q:
        q_text = q_item["query"]
        vibes = q_item["vibes"]
        budget = q_item["budget"]
        days = q_item["days"]
        grp = q_item["group_type"]
        month = q_item["month"]
        exact_target = q_item.get("exact_target")

        display_q = q_text if q_text else f"Constraints: vibes={vibes}, budget={budget}, days={days}, group={grp}, month={month}"
        gt = labels_map.get(display_q, {})

        query_parts = vibes + ([q_text] if q_text else [])
        query_str = " ".join(query_parts)

        # Baseline A: TF-IDF only
        if query_str.strip():
            tf_idf_cands = search_index.search(query=query_str, boost=BOOST, top_k=len(destinations))
        else:
            tf_idf_cands = destinations[:]
        ranked_tfidf = [d["id"] for d in tf_idf_cands]
        m_tfidf = calculate_metrics(ranked_tfidf, gt, k=5)
        m_tfidf["group"] = q_item["group"]
        baseline_records["TF-IDF only"].append(m_tfidf)

        # Baseline B: Embeddings only
        from rag.embedder import semantic_scores
        candidate_ids = [d["id"] for d in destinations]
        sem_map = semantic_scores(query_str, candidate_ids) if query_str else {}
        ranked_emb = sorted(destinations, key=lambda d: sem_map.get(d["id"], 0.5), reverse=True)
        ranked_emb_ids = [d["id"] for d in ranked_emb]
        m_emb = calculate_metrics(ranked_emb_ids, gt, k=5)
        m_emb["group"] = q_item["group"]
        baseline_records["Embeddings only"].append(m_emb)

        # Baseline C: Hand-weighted 8-signal (all destinations, no Stage 1 filter)
        ranked_8sig = scorer.rank_destinations(
            destinations=destinations,
            vibes=vibes,
            budget_per_day=budget,
            days=days,
            group_type=grp,
            travel_month=month,
            semantic_scores_map=sem_map,
            top_k=len(destinations),
        )
        ranked_8sig_ids = [d["id"] for d in ranked_8sig]
        m_8sig = calculate_metrics(ranked_8sig_ids, gt, k=5)
        m_8sig["group"] = q_item["group"]
        baseline_records["Hand-weighted 8-signal"].append(m_8sig)

        # Baseline D: Full two-stage pipeline (TF-IDF retrieval + 8-signal re-ranking)
        stage1_cands = tf_idf_cands if query_str.strip() else destinations[:]
        stage2_ranked = scorer.rank_destinations(
            destinations=stage1_cands,
            vibes=vibes,
            budget_per_day=budget,
            days=days,
            group_type=grp,
            travel_month=month,
            semantic_scores_map=sem_map,
            top_k=len(destinations),
        )
        stage2_ranked_ids = [d["id"] for d in stage2_ranked]
        m_full = calculate_metrics(stage2_ranked_ids, gt, k=5)
        m_full["group"] = q_item["group"]
        baseline_records["Full two-stage pipeline"].append(m_full)

        # Check Exact-Name Rank recovery if exact query
        if q_item["group"] == "exact" and exact_target:
            target_norm = exact_target.strip().lower()

            def find_rank(ranked_list):
                for rank_idx, did in enumerate(ranked_list, 1):
                    d_obj = dest_by_id[did]
                    if d_obj["name"].strip().lower() == target_norm or did.strip().lower() == target_norm:
                        return rank_idx
                return len(ranked_list) + 1

            r_emb = find_rank(ranked_emb_ids)
            r_two_stage = find_rank(stage2_ranked_ids)
            exact_rank_records.append({
                "query": q_text,
                "target_destination": exact_target,
                "rank_embeddings_only": r_emb,
                "rank_two_stage": r_two_stage,
            })

    # Summarize Baselines
    baseline_summary = []
    for method, metrics_list in baseline_records.items():
        p5 = np.mean([m["precision@5"] for m in metrics_list])
        mrr = np.mean([m["mrr"] for m in metrics_list])
        ndcg = np.mean([m["ndcg@5"] for m in metrics_list])
        baseline_summary.append({
            "Method": method,
            "Precision@5": round(p5, 4),
            "MRR": round(mrr, 4),
            "NDCG@5": round(ndcg, 4),
            "Is_Proxy": is_proxy,
        })

    df_base = pd.DataFrame(baseline_summary)
    df_base.to_csv(results_dir / f"baselines_summary{suffix}.csv", index=False)

    # Markdown table for baselines
    md_header = "> [!WARNING]\n> **DATASET NOTICE**: Generated using **PROXY LABELS** (`labels_proxy.csv`). Proxy labels share features with the scoring model (circularity). Real human label evaluation is required for final publication claims.\n\n" if is_proxy else ""
    md_table = md_header + "### Baselines Comparison on Held-Out Test Queries\n\n"
    md_table += df_to_markdown(df_base[["Method", "Precision@5", "MRR", "NDCG@5"]]) + "\n"
    with open(results_dir / f"baselines_table{suffix}.md", "w", encoding="utf-8") as f:
        f.write(md_table)

    # Exact Rank Recovery Table
    df_exact = pd.DataFrame(exact_rank_records)
    df_exact.to_csv(results_dir / f"exact_rank_summary{suffix}.csv", index=False)
    md_exact = "### Exact-Name Query Rank Recovery\n\n" + df_to_markdown(df_exact) + "\n"
    with open(results_dir / f"exact_rank_table{suffix}.md", "w", encoding="utf-8") as f:
        f.write(md_exact)

    # Baselines breakdown by query group (exact, vague, constrained)
    group_summary = []
    for grp in ["exact", "vague", "constrained"]:
        for method, metrics_list in baseline_records.items():
            grp_metrics = [m for m in metrics_list if m.get("group") == grp]
            if grp_metrics:
                group_summary.append({
                    "Query Group": grp,
                    "Method": method,
                    "Precision@5": round(float(np.mean([m["precision@5"] for m in grp_metrics])), 4),
                    "MRR": round(float(np.mean([m["mrr"] for m in grp_metrics])), 4),
                    "NDCG@5": round(float(np.mean([m["ndcg@5"] for m in grp_metrics])), 4),
                    "N_Queries": len(grp_metrics),
                })
    df_group = pd.DataFrame(group_summary)
    df_group.to_csv(results_dir / f"baselines_by_group{suffix}.csv", index=False)
    md_group = md_header + f"### Baselines Comparison by Query Group ({'PROXY' if is_proxy else 'HUMAN'})\n\n"
    md_group += df_to_markdown(df_group) + "\n"
    with open(results_dir / f"baselines_by_group{suffix}.md", "w", encoding="utf-8") as f:
        f.write(md_group)

    # ── 2. Ablation Study on All Evaluation Queries ────────────────────────
    ablation_signals = [
        ("Full model", None),
        ("Without vibe match", "vibe_match"),
        ("Without semantic", "semantic"),
        ("Without budget fit", "budget_fit"),
        ("Without group fit", "group_fit"),
        ("Without distance", "distance"),
        ("Without season fit", "season_fit"),
        ("Without popularity", "popularity"),
        ("Without duration fit", "duration_fit"),
    ]

    orig_weights = dict(scorer.DEFAULT_WEIGHTS)
    ablation_results = []

    # Precompute baseline top-3 lists for full model
    baseline_top3_lists = []
    baseline_metrics = []
    baseline_budget_count = 0
    total_spots = 0

    for q_item in test_q:
        q_text = q_item["query"]
        vibes = q_item["vibes"]
        budget = q_item["budget"]
        days = q_item["days"]
        grp = q_item["group_type"]
        month = q_item["month"]
        display_q = q_text if q_text else f"Constraints: vibes={vibes}, budget={budget}, days={days}, group={grp}, month={month}"
        gt = labels_map.get(display_q, {})

        query_parts = vibes + ([q_text] if q_text else [])
        query_str = " ".join(query_parts)
        cands = search_index.search(query=query_str, boost=BOOST, top_k=len(destinations)) if query_str.strip() else destinations[:]
        from rag.embedder import semantic_scores
        sem_map = semantic_scores(query_str, [d["id"] for d in cands]) if query_str else {}

        scorer.WEIGHTS = dict(orig_weights)
        ranked = scorer.rank_destinations(
            destinations=cands, vibes=vibes, budget_per_day=budget, days=days, group_type=grp, travel_month=month, semantic_scores_map=sem_map, top_k=len(destinations)
        )
        ranked_ids = [d["id"] for d in ranked]
        baseline_top3_lists.append(ranked_ids[:3])
        baseline_metrics.append(calculate_metrics(ranked_ids, gt, k=5))

        # Check budget fit for top-3
        for d in ranked[:3]:
            total_spots += 1
            if d.get("avg_cost_mid", 0) <= budget * 1.15 or budget == 0:
                baseline_budget_count += 1

    base_p5 = np.mean([m["precision@5"] for m in baseline_metrics])
    base_mrr = np.mean([m["mrr"] for m in baseline_metrics])
    base_ndcg = np.mean([m["ndcg@5"] for m in baseline_metrics])
    base_budget_pct = (baseline_budget_count / total_spots) * 100 if total_spots else 100.0

    ablation_results.append({
        "Configuration": "Full model",
        "Precision@5": round(base_p5, 4),
        "MRR": round(base_mrr, 4),
        "NDCG@5": round(base_ndcg, 4),
        "Top-3 changed (%)": "–",
        "Budget satisfied (%)": f"{base_budget_pct:.1f}%",
    })

    for config_name, dropped_signal in ablation_signals[1:]:
        # Rescale remaining weights to sum to 1.0
        w = dict(orig_weights)
        del w[dropped_signal]
        w_sum = sum(w.values())
        rescaled_w = {k: v / w_sum for k, v in w.items()}
        rescaled_w[dropped_signal] = 0.0
        scorer.WEIGHTS = rescaled_w

        ablated_top3_lists = []
        ablated_metrics = []
        ablated_budget_count = 0
        cur_total_spots = 0

        for q_item in test_q:
            q_text = q_item["query"]
            vibes = q_item["vibes"]
            budget = q_item["budget"]
            days = q_item["days"]
            grp = q_item["group_type"]
            month = q_item["month"]
            display_q = q_text if q_text else f"Constraints: vibes={vibes}, budget={budget}, days={days}, group={grp}, month={month}"
            gt = labels_map.get(display_q, {})

            query_parts = vibes + ([q_text] if q_text else [])
            query_str = " ".join(query_parts)
            cands = search_index.search(query=query_str, boost=BOOST, top_k=len(destinations)) if query_str.strip() else destinations[:]
            from rag.embedder import semantic_scores
            sem_map = semantic_scores(query_str, [d["id"] for d in cands]) if query_str else {}

            ranked = scorer.rank_destinations(
                destinations=cands, vibes=vibes, budget_per_day=budget, days=days, group_type=grp, travel_month=month, semantic_scores_map=sem_map, top_k=len(destinations)
            )
            ranked_ids = [d["id"] for d in ranked]
            ablated_top3_lists.append(ranked_ids[:3])
            ablated_metrics.append(calculate_metrics(ranked_ids, gt, k=5))

            for d in ranked[:3]:
                cur_total_spots += 1
                if d.get("avg_cost_mid", 0) <= budget * 1.15 or budget == 0:
                    ablated_budget_count += 1

        p5 = np.mean([m["precision@5"] for m in ablated_metrics])
        mrr = np.mean([m["mrr"] for m in ablated_metrics])
        ndcg = np.mean([m["ndcg@5"] for m in ablated_metrics])
        b_pct = (ablated_budget_count / cur_total_spots) * 100 if cur_total_spots else 100.0

        # Frequency of top-3 changed
        changed_queries = sum(1 for b3, a3 in zip(baseline_top3_lists, ablated_top3_lists) if b3 != a3)
        top3_drift_pct = (changed_queries / len(test_q)) * 100

        ablation_results.append({
            "Configuration": config_name,
            "Precision@5": round(p5, 4),
            "MRR": round(mrr, 4),
            "NDCG@5": round(ndcg, 4),
            "Top-3 changed (%)": f"{top3_drift_pct:.1f}%",
            "Budget satisfied (%)": f"{b_pct:.1f}%",
        })

    # Restore default weights
    scorer.WEIGHTS = dict(orig_weights)

    df_ablation = pd.DataFrame(ablation_results)
    df_ablation.to_csv(results_dir / f"ablation_summary{suffix}.csv", index=False)

    md_ablation = md_header + "### Ranking Signal Ablation Study (Held-Out Test Queries)\n\n"
    md_ablation += df_to_markdown(df_ablation) + "\n"
    with open(results_dir / f"ablation_table{suffix}.md", "w", encoding="utf-8") as f:
        f.write(md_ablation)

    print(f"Evaluations complete. Results saved in: {results_dir}")
    return df_base, df_ablation, df_exact


def main():
    parser = argparse.ArgumentParser(description="Run baseline and ablation evaluation.")
    parser.add_argument(
        "--labels",
        type=str,
        default=str(backend_dir / "ml_eval" / "labels_proxy.csv"),
        help="Path to evaluation labels CSV (default: labels_proxy.csv)",
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default=str(backend_dir / "ml_eval" / "results"),
        help="Directory to save evaluation results",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed for query split")
    args = parser.parse_args()

    run_evaluation(
        labels_path=Path(args.labels),
        results_dir=Path(args.results_dir),
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
