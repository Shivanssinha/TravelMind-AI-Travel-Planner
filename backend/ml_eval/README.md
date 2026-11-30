# TravelMind ML Evaluation Suite

This directory contains the machine learning evaluation pipeline for TravelMind's hybrid two-stage retrieval and ranking engine. It evaluates search and ranking quality across exact, vague, and constrained query sets, compares baselines, ablates ranking signals, trains machine-learned weights via Logistic Regression, benchmarks component latencies, and evaluates RAG grounding and fallback behavior.

---

> [!WARNING]
> ### PROXY LABELS CIRCULARITY NOTICE
> Any evaluation run against `labels_proxy.csv` uses labels generated programmatically from destination structured attributes (`vibes`, `best_months`, `budget_tier`, `group_rating`).
> Because the 8-signal scoring model (`backend/ranking/scorer.py`) uses these exact same attributes as ranking signals, **proxy label metrics are inherently circular**. They measure how well the ranker aligns with its own heuristic criteria, **not** genuine user relevance.
> 
> Proxy results should be treated strictly as an **end-to-end pipeline sanity check**. For valid, publishable results in an academic report, evaluate on human-annotated labels (`labels_human_merged.csv`).

---

## 1. Environment Setup

Evaluation dependencies are kept isolated in `backend/ml_eval/requirements-eval.txt`. Install them using:

```bash
pip install -r backend/ml_eval/requirements-eval.txt
```

- Dependencies: `scikit-learn`, `matplotlib`, `pandas`, `numpy`.
- **Target Docker Environment**: The backend Docker container runs **`python:3.12-slim`** (Python 3.12).

---

## 2. Query Set & Candidate Generation

The dataset covers **42 queries** across three distinct categories:
- **14 Exact-Name Queries**: Explicit destination lookups (e.g., `"Goa"`, `"Hampi"`, `"Manali"`).
- **14 Vague-Intent Queries**: Natural language moods and preferences (e.g., `"quiet spiritual retreat"`, `"chilly hill station"`).
- **14 Constrained Queries**: Queries with explicit constraints (budget, season/month, group type).

To generate candidate pairs:

```bash
python backend/ml_eval/generate_dataset.py
```

This generates:
1. `labels.csv`: 550 candidate pairs across all 42 queries. For each query, candidates are retrieved, combined with random negative samples, and **shuffled** with candidate ranks/scores omitted to prevent human annotator bias. The `relevant` column is left blank for human labeling.
2. `labels_proxy.csv`: The same candidate pairs with programmatic proxy labels (`0` or `1`) derived from rule-based feature matching.

---

## 3. Human Annotation & Merging Workflow

Detailed instructions for teammates are provided in [`HOW_TO_LABEL.md`](file:///c:/Users/7105s/Travel-Agent/backend/ml_eval/HOW_TO_LABEL.md).

### Step-by-Step Human Workflow:
1. Two independent annotators each complete a copy of `labels.csv`:
   - Set `relevant` to `1` (relevant) or `0` (irrelevant) for every single row (no blanks permitted).
   - Set `labeled_by` to your name (e.g., `labels_rahul.csv`, `labels_priya.csv`).
2. Merge the two files and compute inter-annotator agreement:
   ```bash
   python backend/ml_eval/merge_labels.py labels_rahul.csv labels_priya.csv --output backend/ml_eval/labels_human_merged.csv --disagreements backend/ml_eval/labels_disagreements.csv
   ```
   - Automatically computes raw percent agreement, Cohen's Kappa ($\kappa$), and contingency matrix.
   - Saves agreed pairs to `labels_human_merged.csv`.
   - Extracts disagreeing pairs into `labels_disagreements.csv` for a 3rd teammate to adjudicate.
3. (Optional) Incorporate adjudicated disagreements:
   ```bash
   python backend/ml_eval/merge_labels.py labels_rahul.csv labels_priya.csv --resolved backend/ml_eval/labels_disagreements_resolved.csv --output backend/ml_eval/labels_human_merged.csv
   ```

---

## 4. Train / Test Split & Statistical Honesty

- **Split Level**: Partitioned strictly by **query** (not candidate row) to avoid data leakage.
- **Stratification**: 70/30 split stratified across query groups (exact, vague, constrained).
- **Configuration**: Seed `42` yields 28 training queries (367 candidate pairs) and 14 held-out test queries (183 candidate pairs), saved in `backend/ml_eval/results/train_test_split.json`.
- **Sample Size Consideration**: With $N=14$ held-out test queries, confidence intervals are relatively broad ($\pm 0.15$ to $\pm 0.20$). All scripts report total train/test queries and candidate row counts, and results are broken down by query group (`baselines_by_group_*.csv`).

---

## 5. Running Evaluations

### One-Command Full Pipeline (Tasks 2–4)

```bash
# Run with proxy labels (sanity check):
python backend/ml_eval/run_all.py --labels backend/ml_eval/labels_proxy.csv

# Run with merged human labels (final report):
python backend/ml_eval/run_all.py --labels backend/ml_eval/labels_human_merged.csv
```

*Note on Human Run Routing*: When run with human labels, `run_all.py` automatically routes all outputs to `backend/ml_eval/results/human/` with the **`_HUMAN`** suffix, guaranteeing proxy outputs in `backend/ml_eval/results/` are never overwritten.

### Running Individual Tasks
- **Task 2 — Baselines & Signal Ablation**:
  ```bash
  python backend/ml_eval/evaluate.py --labels backend/ml_eval/labels_proxy.csv
  ```
- **Task 3 — Weight Learning (Logistic Regression with GroupKFold CV)**:
  ```bash
  python backend/ml_eval/train_weights.py --labels backend/ml_eval/labels_proxy.csv
  ```
- **Task 4 — Component Latency Benchmarks (25 runs each)**:
  ```bash
  python backend/ml_eval/latency_bench.py
  ```
- **Task 5 — Fallback Robustness & RAG Grounding Check**:
  ```bash
  python backend/ml_eval/grounding_check.py
  ```

---

## 6. Output Artifacts

### Proxy Results (`backend/ml_eval/results/`)
- `baselines_summary_PROXY.csv` & `baselines_table_PROXY.md`: Overall comparison (TF-IDF, Embeddings, 8-Signal, Two-Stage).
- `baselines_by_group_PROXY.csv` & `baselines_by_group_PROXY.md`: Performance broken down by query category (exact, vague, constrained).
- `exact_rank_summary_PROXY.csv` & `exact_rank_table_PROXY.md`: Exact-name target destination recovery rank.
- `ablation_summary_PROXY.csv` & `ablation_table_PROXY.md`: Drop-one signal ablation reporting metric drops and top-3 ranking shifts.
- `learned_weights.json` & `learned_weights_PROXY.json`: Learned signal weights formatted for loading into `scorer.py`.
- `weights_comparison_PROXY.csv`, `weights_comparison_table_PROXY.md`, and `weights_comparison_PROXY.png`: Hand-crafted vs. learned weights.
- `learned_vs_hand_summary_PROXY.csv` & `learned_vs_hand_table_PROXY.md`: Held-out test evaluation with 95% bootstrap confidence intervals.
- `latency_benchmark.csv` & `latency_table.md`: Wall-clock benchmark timings (mean ± std).
- `grounding_claims.csv` & `grounding_summary.md`: 100 checkable claims across 5 destinations (`with_rag` vs `without_rag`) and fallback verification.
- `results.md`: Complete compilation of all results with paste-ready tables for IEEE publication.

### Human Results (`backend/ml_eval/results/human/`)
When run on human labels, identical files are generated with the **`_HUMAN`** suffix inside `backend/ml_eval/results/human/`.

---

## 7. Limitations & Honest Disclosures

1. **Proxy Label Circularity**: Proxy labels are generated using destination attributes that overlap directly with ranking signals. Proxy numbers must not be reported as unbiased system performance.
2. **Missing `sentence-transformers`**: The local evaluation environment did not have `sentence-transformers` installed; consequently, `rag/embedder.py` safely fell back to returning neutral semantic scores (`0.5`). This depresses the standalone "Embeddings only" baseline and gives `semantic` a 0% learned weight.
3. **Groq Model Availability**: In `backend/rag/generator.py`, the model identifier `openai/gpt-oss-20b` was successfully verified and called on the Groq API for the RAG Grounding and Fallback checks.
4. **Sample Size**: 42 queries (14 held-out test queries) offer directional insight; confidence intervals reflect query-level variance.
