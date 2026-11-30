"""
merge_labels.py — Merge two annotator label files for TravelMind ML evaluation.

Features:
  1. Validates that both annotators labeled every single pair (no blanks or NaNs).
  2. Enforces that all labels are binary (0 or 1). Refuses to run if any value is invalid.
  3. Reuses agreement.py to compute percent agreement and Cohen's Kappa.
  4. Keeps rows where both annotators agree and saves them to labels_human_merged.csv.
  5. Extracts rows with disagreements into labels_disagreements.csv for third-party adjudication.
  6. Optionally merges an adjudicated disagreements file (--resolved) into the final dataset.

Usage:
  python backend/ml_eval/merge_labels.py annotator1.csv annotator2.csv
  python backend/ml_eval/merge_labels.py annotator1.csv annotator2.csv --output backend/ml_eval/labels_human_merged.csv
  python backend/ml_eval/merge_labels.py annotator1.csv annotator2.csv --resolved backend/ml_eval/labels_disagreements_resolved.csv
"""

import sys
import argparse
from pathlib import Path
import pandas as pd
import numpy as np

# Ensure ml_eval directory is importable
THIS_DIR = Path(__file__).parent.resolve()
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from agreement import compute_cohens_kappa


def validate_label_dataframe(df: pd.DataFrame, filename: str) -> pd.DataFrame:
    """Validates that a dataframe has all required columns and valid 0/1 labels."""
    required_cols = ["query", "destination_id", "relevant"]
    for col in required_cols:
        if col not in df.columns:
            print(f"[ERROR] Missing required column '{col}' in {filename}")
            sys.exit(1)

    # Check for NaN / blank in 'relevant'
    null_rows = df[df["relevant"].isna() | (df["relevant"].astype(str).str.strip() == "")]
    if not null_rows.empty:
        idx_sample = null_rows.index.tolist()[:5]
        print(f"\n[ERROR] Found {len(null_rows)} blank/unlabeled rows in '{filename}'!")
        print(f"  First invalid row indices: {idx_sample}")
        for idx in idx_sample:
            q = df.loc[idx, "query"]
            d = df.loc[idx, "destination_id"]
            print(f"    Row {idx}: query='{q}', destination_id='{d}'")
        print("  All rows must be labeled with 0 or 1 before merging.")
        sys.exit(1)

    # Check that values are strictly 0 or 1
    valid_vals = {0, 1, "0", "1", 0.0, 1.0}
    invalid_mask = ~df["relevant"].isin(valid_vals)
    invalid_rows = df[invalid_mask]
    if not invalid_rows.empty:
        idx_sample = invalid_rows.index.tolist()[:5]
        print(f"\n[ERROR] Found {len(invalid_rows)} invalid non-binary values in '{filename}'!")
        for idx in idx_sample:
            val = df.loc[idx, "relevant"]
            print(f"    Row {idx}: relevant='{val}' (expected 0 or 1)")
        print("  All values must be strictly 0 or 1.")
        sys.exit(1)

    # Cast to int
    df["relevant"] = df["relevant"].astype(int)
    return df


def merge_two_labelers(
    file1_path: Path,
    file2_path: Path,
    output_path: Path,
    disagreements_path: Path,
    resolved_path: Path = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Merges two label files, runs agreement, and outputs agreed and disagreed sets."""
    print("==================================================")
    print("      TRAVELMIND HUMAN LABELS MERGER")
    print("==================================================")
    print(f"Annotator 1 : {file1_path}")
    print(f"Annotator 2 : {file2_path}")

    if not file1_path.exists():
        print(f"[ERROR] File does not exist: {file1_path}")
        sys.exit(1)
    if not file2_path.exists():
        print(f"[ERROR] File does not exist: {file2_path}")
        sys.exit(1)

    df1 = pd.read_csv(file1_path)
    df2 = pd.read_csv(file2_path)

    df1 = validate_label_dataframe(df1, file1_path.name)
    df2 = validate_label_dataframe(df2, file2_path.name)

    # Extract annotator identifiers if present
    name1 = df1["labeled_by"].dropna().iloc[0] if "labeled_by" in df1.columns and not df1["labeled_by"].dropna().empty else "Annotator1"
    name2 = df2["labeled_by"].dropna().iloc[0] if "labeled_by" in df2.columns and not df2["labeled_by"].dropna().empty else "Annotator2"

    # Merge on query and destination_id
    merged = pd.merge(
        df1,
        df2,
        on=["query", "destination_id"],
        suffixes=(f"_{name1}", f"_{name2}"),
        how="inner",
    )

    if len(merged) != len(df1) or len(merged) != len(df2):
        print(f"[WARNING] Row count mismatch between files!")
        print(f"  {file1_path.name}: {len(df1)} rows")
        print(f"  {file2_path.name}: {len(df2)} rows")
        print(f"  Common pairs matched : {len(merged)} rows")
        if len(merged) == 0:
            print("[ERROR] No common (query, destination_id) pairs found. Aborting.")
            sys.exit(1)

    col1 = f"relevant_{name1}"
    col2 = f"relevant_{name2}"
    labels1 = merged[col1].tolist()
    labels2 = merged[col2].tolist()

    # Run Cohen's Kappa agreement
    stats = compute_cohens_kappa(labels1, labels2)

    print("\n---------------- Agreement Metrics ----------------")
    print(f"Total evaluated pairs     : {stats['n_samples']}")
    print(f"Raw Observed Agreement    : {stats['raw_agreement_pct']}%")
    print(f"Cohen's Kappa (kappa)     : {stats['cohens_kappa']} (SE: {stats['se_kappa']})")
    print(f"Positive Specific Agmt    : {stats['pos_agreement_pct']}%")
    print(f"Negative Specific Agmt    : {stats['neg_agreement_pct']}%")
    print("\nContingency Matrix:")
    for k, v in stats["contingency_matrix"].items():
        print(f"  {k:24s}: {v}")
    print("---------------------------------------------------\n")

    # Split into Agreed vs Disagreed
    mask_agreed = merged[col1] == merged[col2]
    agreed_df = merged[mask_agreed].copy()
    disagreed_df = merged[~mask_agreed].copy()

    # Format agreed dataframe
    output_agreed = pd.DataFrame({
        "query": agreed_df["query"],
        "destination_id": agreed_df["destination_id"],
        "relevant": agreed_df[col1],
        "labeled_by": f"{name1}+{name2}",
    })

    # Format disagreements dataframe
    output_disagreed = pd.DataFrame({
        "query": disagreed_df["query"],
        "destination_id": disagreed_df["destination_id"],
        f"label_{name1}": disagreed_df[col1],
        f"label_{name2}": disagreed_df[col2],
        "relevant": "",  # Blank for 3rd annotator adjudication
        "labeled_by": "",  # Blank for adjudicator name
    })

    output_path.parent.mkdir(parents=True, exist_ok=True)
    disagreements_path.parent.mkdir(parents=True, exist_ok=True)

    # Check if an adjudicated file was provided to resolve disagreements
    final_output_df = output_agreed
    if resolved_path and resolved_path.exists():
        print(f"Loading adjudicated resolutions from: {resolved_path}")
        df_res = pd.read_csv(resolved_path)
        df_res = validate_label_dataframe(df_res, resolved_path.name)
        resolved_rows = pd.DataFrame({
            "query": df_res["query"],
            "destination_id": df_res["destination_id"],
            "relevant": df_res["relevant"],
            "labeled_by": df_res["labeled_by"] if "labeled_by" in df_res.columns else "adjudicator",
        })
        final_output_df = pd.concat([output_agreed, resolved_rows], ignore_index=True)
        print(f"  Successfully incorporated {len(resolved_rows)} adjudicated rows.")

    # Save outputs
    final_output_df.to_csv(output_path, index=False)
    output_disagreed.to_csv(disagreements_path, index=False)

    print(f"Agreed pairs saved to        : {output_path} ({len(final_output_df)} rows)")
    print(f"Disagreements saved for review: {disagreements_path} ({len(output_disagreed)} rows)")
    print("==================================================\n")

    return final_output_df, output_disagreed


def main():
    parser = argparse.ArgumentParser(description="Merge two annotator label files and report agreement.")
    parser.add_argument("file1", help="Path to first annotator CSV")
    parser.add_argument("file2", help="Path to second annotator CSV")
    parser.add_argument(
        "--output",
        default=str(THIS_DIR / "labels_human_merged.csv"),
        help="Path for agreed/merged output CSV",
    )
    parser.add_argument(
        "--disagreements",
        default=str(THIS_DIR / "labels_disagreements.csv"),
        help="Path for disagreeing pairs CSV",
    )
    parser.add_argument(
        "--resolved",
        default=None,
        help="Optional path to third-party resolved disagreements CSV",
    )
    args = parser.parse_args()

    merge_two_labelers(
        file1_path=Path(args.file1),
        file2_path=Path(args.file2),
        output_path=Path(args.output),
        disagreements_path=Path(args.disagreements),
        resolved_path=Path(args.resolved) if args.resolved else None,
    )


if __name__ == "__main__":
    main()

