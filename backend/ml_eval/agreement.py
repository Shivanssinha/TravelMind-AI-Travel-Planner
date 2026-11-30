"""
Inter-annotator agreement calculator for TravelMind query-destination relevance.
Computes:
  1. Percentage raw agreement
  2. Cohen's Kappa coefficient (kappa)
  3. Positive and negative specific agreement
  4. 2x2 Confusion matrix

Usage:
  python agreement.py annotator1.csv annotator2.csv
"""
import sys
import argparse
import pandas as pd
import numpy as np


def compute_cohens_kappa(labels1: list[int], labels2: list[int]) -> dict:
    """
    Computes Cohen's kappa between two binary rating series.
    """
    assert len(labels1) == len(labels2), "Label sets must have equal length"
    n = len(labels1)
    if n == 0:
        return {"n": 0, "raw_agreement": 0.0, "kappa": 0.0}

    # Confusion matrix: rows = rater 1 (0, 1), cols = rater 2 (0, 1)
    a = sum(1 for y1, y2 in zip(labels1, labels2) if y1 == 1 and y2 == 1)
    b = sum(1 for y1, y2 in zip(labels1, labels2) if y1 == 1 and y2 == 0)
    c = sum(1 for y1, y2 in zip(labels1, labels2) if y1 == 0 and y2 == 1)
    d = sum(1 for y1, y2 in zip(labels1, labels2) if y1 == 0 and y2 == 0)

    p_observed = (a + d) / n

    # Expected marginal probabilities
    p1_yes = (a + b) / n
    p1_no  = (c + d) / n
    p2_yes = (a + c) / n
    p2_no  = (b + d) / n

    p_expected = (p1_yes * p2_yes) + (p1_no * p2_no)

    if p_expected == 1.0:
        kappa = 1.0
    else:
        kappa = (p_observed - p_expected) / (1.0 - p_expected)

    # Standard error for kappa
    se_kappa = np.sqrt(p_observed * (1 - p_observed) / (n * (1 - p_expected) ** 2)) if p_expected < 1 else 0.0

    return {
        "n_samples": n,
        "raw_agreement_pct": round(p_observed * 100, 2),
        "cohens_kappa": round(kappa, 4),
        "se_kappa": round(se_kappa, 4),
        "contingency_matrix": {
            "both_relevant (1,1)": a,
            "rater1_only (1,0)": b,
            "rater2_only (0,1)": c,
            "both_irrelevant (0,0)": d,
        },
        "pos_agreement_pct": round(2 * a / (2 * a + b + c) * 100, 2) if (2 * a + b + c) > 0 else 0.0,
        "neg_agreement_pct": round(2 * d / (2 * d + b + c) * 100, 2) if (2 * d + b + c) > 0 else 0.0,
    }


def main():
    parser = argparse.ArgumentParser(description="Compute agreement between two annotators.")
    parser.add_argument("file1", nargs="?", help="Path to first labeled CSV")
    parser.add_argument("file2", nargs="?", help="Path to second labeled CSV")
    args = parser.parse_args()

    if not args.file1 or not args.file2:
        print("Usage: python agreement.py <file1.csv> <file2.csv>")
        print("\nRunning demonstration with synthetic test data:")
        synth1 = [1, 1, 0, 0, 1, 0, 1, 0, 0, 1]
        synth2 = [1, 0, 0, 0, 1, 0, 1, 1, 0, 1]
        res = compute_cohens_kappa(synth1, synth2)
        print(f"Sample Agreement: {res['raw_agreement_pct']}% | Cohen's Kappa: {res['cohens_kappa']}")
        return

    df1 = pd.read_csv(args.file1)
    df2 = pd.read_csv(args.file2)

    # Clean values
    df1 = df1.dropna(subset=["relevant"])
    df2 = df2.dropna(subset=["relevant"])

    # Merge on query and destination_id
    merged = pd.merge(
        df1, df2,
        on=["query", "destination_id"],
        suffixes=("_rater1", "_rater2"),
    )

    if merged.empty:
        print("Error: No common (query, destination_id) pairs found between the two files.")
        sys.exit(1)

    labels1 = merged["relevant_rater1"].astype(int).tolist()
    labels2 = merged["relevant_rater2"].astype(int).tolist()

    stats = compute_cohens_kappa(labels1, labels2)

    print("==================================================")
    print("      INTER-ANNOTATOR AGREEMENT REPORT")
    print("==================================================")
    print(f"Common labeled pairs (N) : {stats['n_samples']}")
    print(f"Raw Observed Agreement   : {stats['raw_agreement_pct']}%")
    print(f"Cohen's Kappa (kappa)    : {stats['cohens_kappa']} (SE: {stats['se_kappa']})")
    print(f"Positive Agreement       : {stats['pos_agreement_pct']}%")
    print(f"Negative Agreement       : {stats['neg_agreement_pct']}%")
    print("\nContingency Matrix:")
    for k, v in stats['contingency_matrix'].items():
        print(f"  {k:24s}: {v}")
    print("==================================================")


if __name__ == "__main__":
    main()

