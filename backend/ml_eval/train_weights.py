import embed_init
"""
Learn Feature Weights for TravelMind using Group-K-Fold Logistic Regression.
Extracts 8 sub-scores as features, tunes regularisation C using GroupKFold (grouped by query),
converts coefficients to normalised non-negative weights, compares with hand-set weights,
generates a comparison bar chart, and evaluates on held-out test queries with bootstrap 95% CIs.
"""
import sys
import os
import json
import argparse
import tempfile
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd

# Set Matplotlib temp directory to avoid Windows permissions warnings
os.environ["MPLCONFIGDIR"] = tempfile.gettempdir()
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

backend_dir = Path(__file__).parent.parent
sys.path.insert(0, str(backend_dir))

from ranking import scorer
from ml_eval.queries import QUERIES
from ml_eval.evaluate import load_data, get_train_test_split, calculate_metrics, BOOST
from ml_eval.markdown_util import df_to_markdown

FEATURE_NAMES = [
    "vibe_match",
    "semantic",
    "budget_fit",
    "group_fit",
    "distance",
    "season_fit",
    "popularity",
    "duration_fit",
]

DEFAULT_SEED = 42


def extract_features(queries_list, labels_map, destinations, search_index):
    """
    Extracts 8 sub-score features for all labeled (query, destination) pairs.
    """
    dest_by_id = {d["id"]: d for d in destinations}
    X = []
    y = []
    groups = []
    pair_meta = []

    for q_item in queries_list:
        q_id = q_item["id"]
        q_text = q_item["query"]
        vibes = q_item["vibes"]
        budget = q_item["budget"]
        days = q_item["days"]
        grp = q_item["group_type"]
        month = q_item["month"]

        display_q = q_text if q_text else f"Constraints: vibes={vibes}, budget={budget}, days={days}, group={grp}, month={month}"
        q_labels = labels_map.get(display_q, {})
        if not q_labels:
            continue

        query_parts = vibes + ([q_text] if q_text else [])
        query_str = " ".join(query_parts)

        from rag.embedder import semantic_scores
        candidate_ids = list(q_labels.keys())
        sem_map = semantic_scores(query_str, candidate_ids) if query_str else {}

        for did, label in q_labels.items():
            dest = dest_by_id.get(did)
            if not dest:
                continue

            sem = sem_map.get(did, 0.5)
            vm  = scorer.vibe_match_score(dest, vibes)
            bf  = scorer.budget_fit_score(dest, budget, days)
            gf  = scorer.group_fit_score(dest, grp)
            ds  = scorer.distance_score(dest, None, None)
            sf  = scorer.season_fit_score(dest, month)
            pop = scorer.popularity_score(dest)
            dur = scorer.duration_fit_score(dest, days)

            feat = [vm, sem, bf, gf, ds, sf, pop, dur]
            X.append(feat)
            y.append(label)
            groups.append(q_id)
            pair_meta.append({"query_id": q_id, "dest_id": did})

    return np.array(X), np.array(y), np.array(groups), pair_meta


def train_and_evaluate_weights(labels_path: Path, results_dir: Path, seed=DEFAULT_SEED):
    results_dir.mkdir(parents=True, exist_ok=True)
    is_proxy = "proxy" in labels_path.name.lower()
    suffix = "_PROXY" if is_proxy else "_HUMAN"

    destinations, search_index = load_data()
    train_q, test_q = get_train_test_split(seed=seed)

    # Load labels
    df_labels = pd.read_csv(labels_path).dropna(subset=["relevant"])
    df_labels["relevant"] = df_labels["relevant"].astype(int)

    labels_map = defaultdict(dict)
    for _, row in df_labels.iterrows():
        labels_map[row["query"]][row["destination_id"]] = int(row["relevant"])

    # 1. Feature Extraction on Training Queries
    X_train, y_train, groups_train, _ = extract_features(train_q, labels_map, destinations, search_index)
    n_pos = int((y_train == 1).sum())
    n_neg = int((y_train == 0).sum())
    print(f"Extracted {len(X_train)} training feature vectors across {len(np.unique(groups_train))} query groups ({n_pos} positive, {n_neg} negative).")
    print(f"Total labeled candidate rows in labels file: {len(df_labels)}")

    # 2. GroupKFold Cross-Validation for tuning C
    gkf = GroupKFold(n_splits=5)
    param_grid = [0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0]
    best_c = 1.0
    best_auc = -1.0

    for c in param_grid:
        fold_aucs = []
        for train_idx, val_idx in gkf.split(X_train, y_train, groups=groups_train):
            X_tr, y_tr = X_train[train_idx], y_train[train_idx]
            X_va, y_val = X_train[val_idx], y_train[val_idx]

            # If val has only 1 class, skip ROC-AUC calculation
            if len(np.unique(y_val)) < 2 or len(np.unique(y_tr)) < 2:
                continue

            clf = LogisticRegression(C=c, penalty="l2", solver="lbfgs", random_state=seed, max_iter=500)
            clf.fit(X_tr, y_tr)
            preds = clf.predict_proba(X_va)[:, 1]
            fold_aucs.append(roc_auc_score(y_val, preds))

        mean_auc = np.mean(fold_aucs) if fold_aucs else 0.5
        if mean_auc > best_auc:
            best_auc = mean_auc
            best_c = c

    print(f"Best regularization C: {best_c} (GroupKFold CV ROC-AUC: {best_auc:.4f})")

    # Fit on all training data with best C
    final_clf = LogisticRegression(C=best_c, penalty="l2", solver="lbfgs", random_state=seed, max_iter=1000)
    final_clf.fit(X_train, y_train)

    raw_coefs = final_clf.coef_[0]
    # Clip negative coefficients to 0 (ranking signals must not penalize relevance)
    clipped = np.maximum(0.0, raw_coefs)
    if np.sum(clipped) > 0:
        norm_weights = clipped / np.sum(clipped)
    else:
        norm_weights = np.ones(len(clipped)) / len(clipped)

    learned_weights_dict = {
        name: round(float(weight), 4) for name, weight in zip(FEATURE_NAMES, norm_weights)
    }

    # Save learned weights to JSON
    learned_json_path = results_dir / f"learned_weights{suffix}.json"
    weights_payload = {
        "weights": learned_weights_dict,
        "metadata": {
            "best_C": best_c,
            "cv_roc_auc": round(float(best_auc), 4),
            "n_training_samples": len(X_train),
            "is_proxy": is_proxy,
            "seed": seed,
        },
    }
    with open(learned_json_path, "w", encoding="utf-8") as f:
        json.dump(weights_payload, f, indent=2)
    # Also write learned_weights.json for compatibility
    with open(results_dir / "learned_weights.json", "w", encoding="utf-8") as f:
        json.dump(weights_payload, f, indent=2)
    print(f"Saved learned weights to: {learned_json_path}")

    # Compare Hand Weights vs Learned Weights
    comparison_rows = []
    for name in FEATURE_NAMES:
        hand_w = scorer.DEFAULT_WEIGHTS.get(name, 0.0)
        lr_w = learned_weights_dict.get(name, 0.0)
        comparison_rows.append({
            "Signal": name,
            "Hand-Crafted (%)": f"{hand_w * 100:.1f}%",
            "Learned (LR) (%)": f"{lr_w * 100:.1f}%",
            "Delta (%)": f"{(lr_w - hand_w) * 100:+.1f}%",
        })

    df_comp = pd.DataFrame(comparison_rows)
    df_comp.to_csv(results_dir / f"weights_comparison{suffix}.csv", index=False)

    md_header = "> [!WARNING]\n> **DATASET NOTICE**: Generated using **PROXY LABELS** (`labels_proxy.csv`). Proxy labels share features with the scoring model (circularity). Real human label evaluation is required for final publication claims.\n\n" if is_proxy else ""
    md_comp = md_header + "### Hand-Crafted vs. Machine-Learned Ranking Weights\n\n"
    md_comp += df_to_markdown(df_comp) + "\n"
    with open(results_dir / f"weights_comparison_table{suffix}.md", "w", encoding="utf-8") as f:
        f.write(md_comp)

    # 3. Bar Chart Plot: Hand vs Learned Weights
    plt.figure(figsize=(10, 5))
    x = np.arange(len(FEATURE_NAMES))
    width = 0.35

    hand_vals = [scorer.DEFAULT_WEIGHTS[name] * 100 for name in FEATURE_NAMES]
    lr_vals = [learned_weights_dict[name] * 100 for name in FEATURE_NAMES]

    plt.bar(x - width/2, hand_vals, width, label="Hand-Crafted Weights", color="#4A90E2", edgecolor="black", linewidth=0.8)
    plt.bar(x + width/2, lr_vals, width, label="Learned Logistic Regression Weights", color="#50E3C2", edgecolor="black", linewidth=0.8)

    plt.ylabel("Weight Percentage (%)", fontsize=11)
    title_suffix = " (PROXY LABELS - CIRCULARITY WARNING)" if is_proxy else ""
    plt.title(f"TravelMind Signal Weights Comparison{title_suffix}", fontsize=12, fontweight="bold")
    plt.xticks(x, [n.replace("_", "\n") for n in FEATURE_NAMES], fontsize=9)
    plt.legend(frameon=True)
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()

    plot_path = results_dir / f"weights_comparison{suffix}.png"
    plt.savefig(plot_path, dpi=200)
    plt.close()
    print(f"Saved weights comparison plot to: {plot_path}")

    # 4. Evaluate Hand vs Learned on Held-Out Test Queries with Bootstrap 95% CI
    print("Evaluating Hand vs. Learned weights on held-out test queries...")
    hand_eval_records = []
    learned_eval_records = []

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

        # Hand weights evaluation
        scorer.WEIGHTS = dict(scorer.DEFAULT_WEIGHTS)
        ranked_hand = scorer.rank_destinations(
            destinations=cands, vibes=vibes, budget_per_day=budget, days=days, group_type=grp, travel_month=month, semantic_scores_map=sem_map, top_k=len(destinations)
        )
        m_hand = calculate_metrics([d["id"] for d in ranked_hand], gt, k=5)
        hand_eval_records.append(m_hand)

        # Learned weights evaluation
        scorer.WEIGHTS = dict(learned_weights_dict)
        ranked_lr = scorer.rank_destinations(
            destinations=cands, vibes=vibes, budget_per_day=budget, days=days, group_type=grp, travel_month=month, semantic_scores_map=sem_map, top_k=len(destinations)
        )
        m_lr = calculate_metrics([d["id"] for d in ranked_lr], gt, k=5)
        learned_eval_records.append(m_lr)

    # Restore default weights
    scorer.WEIGHTS = dict(scorer.DEFAULT_WEIGHTS)

    # Bootstrap 95% Confidence Intervals (1000 iterations over test queries)
    np.random.seed(seed)
    n_boot = 1000
    n_test = len(test_q)

    metrics_keys = ["precision@5", "mrr", "ndcg@5"]
    eval_comparison_rows = []

    for m_key in metrics_keys:
        hand_vals = np.array([r[m_key] for r in hand_eval_records])
        lr_vals = np.array([r[m_key] for r in learned_eval_records])

        hand_mean = np.mean(hand_vals)
        lr_mean = np.mean(lr_vals)

        # Bootstrap sampling
        boot_diffs = []
        for _ in range(n_boot):
            boot_idx = np.random.choice(n_test, size=n_test, replace=True)
            b_hand = np.mean(hand_vals[boot_idx])
            b_lr = np.mean(lr_vals[boot_idx])
            boot_diffs.append(b_lr - b_hand)

        ci_low, ci_high = np.percentile(boot_diffs, [2.5, 97.5])
        delta = lr_mean - hand_mean

        eval_comparison_rows.append({
            "Metric": m_key.upper(),
            "Hand Weights": f"{hand_mean:.4f}",
            "Learned Weights": f"{lr_mean:.4f}",
            "Delta (Learned - Hand)": f"{delta:+.4f}",
            "Bootstrap 95% CI of Delta": f"[{ci_low:+.4f}, {ci_high:+.4f}]",
            "Statistically Significant": "Yes (p < 0.05)" if (ci_low > 0 or ci_high < 0) else "No (CI spans 0)",
        })

    df_eval = pd.DataFrame(eval_comparison_rows)
    df_eval.to_csv(results_dir / f"learned_vs_hand_summary{suffix}.csv", index=False)

    md_eval = md_header + "### Learned Weights vs. Hand-Crafted Weights Evaluation on Test Set\n\n"
    md_eval += df_to_markdown(df_eval) + "\n\n"
    md_eval += "> **Interpretation Note**: When 95% Bootstrap CI spans 0, the difference between learned and hand-crafted weights is not statistically significant at alpha = 0.05 on the test set.\n"

    with open(results_dir / f"learned_vs_hand_table{suffix}.md", "w", encoding="utf-8") as f:
        f.write(md_eval)

    print(f"Task 3 complete. Results saved in: {results_dir}")
    return df_comp, df_eval


def main():
    parser = argparse.ArgumentParser(description="Train logistic regression weights and evaluate.")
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
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed")
    args = parser.parse_args()

    train_and_evaluate_weights(
        labels_path=Path(args.labels),
        results_dir=Path(args.results_dir),
        seed=args.seed,
    )


if __name__ == "__main__":
    main()

