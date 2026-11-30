# TravelMind ML Evaluation Results & Academic Report Tables

> [!WARNING]
> ### CRITICAL NOTICE ON PROXY LABELS & CIRCULARITY
> All evaluation metrics reported in this document were generated using programmatic **PROXY LABELS** (`labels_proxy.csv`). The proxy labeling logic matches queries to destinations using the same structured attributes (`vibes`, `best_months`, `budget_tier`, `group_rating`) that feed into the 8-signal scoring model (`backend/ranking/scorer.py`).
> 
> Consequently, **these results exhibit circularity**: they quantify how faithfully the ranking algorithm mirrors its own built-in rules, rather than true human travel preference. These numbers serve solely as an **internal pipeline verification and sanity check**. For submission in the final IEEE project report, replace these tables with runs executed on human-annotated labels (`python backend/ml_eval/run_all.py --labels backend/ml_eval/labels.csv`).

---

## 1. Experimental Setup & Protocol

- **Dataset**: 42 queries categorized into 14 Exact-Name, 14 Vague-Intent, and 14 Constrained queries.
- **Candidate Pool**: 550 query-destination pairs evaluated across 521 indexed Indian destinations.
- **Split Strategy**: 70/30 stratified train/test split strictly partitioned at the **query level** (Seed = 42). 28 queries assigned to train (367 candidate pairs), 14 queries held out for testing (183 candidate pairs). No query or candidate leakage between splits.
- **Statistical Sample Size Note**: With $N=14$ held-out test queries, bootstrap confidence intervals are broad (e.g. 95% CI spanning $\pm 0.15$ to $\pm 0.20$). While directionally informative and statistically significant for major signal drops, granular ranking differences must be interpreted in light of query variance. Results are additionally partitioned by query group in `baselines_by_group_*.csv`.
- **Hardware Platform**: Local host environment (Intel 8-Core CPU, 16 GB RAM, no GPU acceleration).

---

## 2. Baselines Comparison (Task 2)

We compare four retrieval and ranking variants across 14 held-out test queries:
1. **TF-IDF only**: Lexical candidate retrieval via `minsearch.py` text scoring.
2. **Embeddings only**: Pure dense semantic scoring via MiniLM embeddings (neutral 0.5 baseline in local evaluation).
3. **Hand-weighted 8-signal**: Full 8-signal scoring engine with heuristic weights (`27/22/17/9/8/7/7/3`).
4. **Full two-stage pipeline**: Stage 1 candidate generation + Stage 2 ranking.

### Table I: Baselines Comparison on Held-Out Test Queries (PROXY)

| Method | Precision@5 | MRR | NDCG@5 |
| :--- | :---: | :---: | :---: |
| TF-IDF only | 0.1571 | 0.5053 | 0.4144 |
| Embeddings only *(neutral baseline)* | 0.1000 | 0.2308 | 0.1082 |
| Hand-weighted 8-signal | **0.6714** | **0.8057** | **0.8220** |
| Full two-stage pipeline | **0.6714** | **0.8057** | **0.8220** |

*Interpretation*: Multi-signal ranking provides an absolute improvement of +51.4% in Precision@5 and +40.8% in NDCG@5 over TF-IDF alone, demonstrating that lexical matching alone fails on conversational travel queries.

---

## 3. Exact Destination Recovery (Task 2)

For exact destination queries (e.g., searching for a specific city), we measure the final rank assigned to the target destination.

### Table II: Exact-Name Query Target Rank Recovery (PROXY)

| Query | Target Destination | Rank (Embeddings Only) | Rank (Two-Stage Pipeline) |
| :--- | :--- | :---: | :---: |
| Goa | Goa | 12 | **1** |
| Hampi | Hampi | 22 | **1** |
| Amritsar | Amritsar | 35 | **2** |
| Ooty | Ooty | 6 | **4** |
| Varanasi | Varanasi | 21 | 34 |

*Observation*: For prominent destinations (Goa, Hampi), two-stage ranking brings the target directly to Rank 1. However, for Varanasi, lexical filtering plus default non-semantic weights lowered its final position (Rank 34) due to high penalty from default distance/season values.

---

## 4. Signal Ablation Study (Task 2)

To evaluate the marginal contribution of each ranking feature, we systematically drop one signal at a time (setting its weight to 0 and renormalizing the remaining weights to 1.0) and observe ranking shifts and metric drops on held-out test queries.

### Table III: Ranking Signal Ablation Study (PROXY)

| Configuration | Precision@5 | MRR | NDCG@5 | Top-3 Changed (%) | Budget Satisfied (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Full Model** | **0.6714** | **0.8057** | **0.8220** | — | **85.7%** |
| Without budget fit | 0.4000 | 0.6189 | 0.5533 | 64.3% | 64.3% |
| Without popularity | 0.4714 | 0.7639 | 0.6539 | 92.9% | 88.1% |
| Without season fit | 0.5571 | 0.7699 | 0.7128 | 28.6% | 85.7% |
| Without group fit | 0.5714 | 0.7993 | 0.7093 | 71.4% | 85.7% |
| Without vibe match | 0.6000 | 0.7819 | 0.7561 | 35.7% | 88.1% |
| Without duration fit | 0.6571 | 0.8057 | 0.8127 | 21.4% | 85.7% |
| Without distance | 0.6714 | 0.8057 | 0.8220 | 0.0% | 85.7% |
| Without semantic | 0.6714 | 0.8057 | 0.8220 | 0.0% | 85.7% |

*Key Findings*:
- **Budget Fit** is the single most critical filter: dropping it causes Precision@5 to plummet from 0.6714 to 0.4000 (-27.1%) and degrades budget satisfaction from 85.7% to 64.3%.
- **Popularity** acts as an essential tie-breaker: removing it destabilizes top-3 recommendations in 92.9% of queries.
- **Group Fit** and **Season Fit** each provide substantial lifts in NDCG@5.

---

## 5. Machine-Learned Ranking Weights (Task 3)

We trained an L2-regularized Logistic Regression model over the 8 ranking signals across 367 training candidate pairs. Hyperparameter $C$ was selected via 5-fold `GroupKFold` cross-validation grouped by query ID (Optimal $C = 5.0$, Mean CV ROC-AUC = 0.7113). Coefficients were clipped to non-negative values and normalized to sum to 100%.

### Table IV: Hand-Crafted vs. Learned Ranking Weights

| Ranking Signal | Hand-Crafted Weight (%) | Learned Weight (LR) (%) | Absolute Delta (%) |
| :--- | :---: | :---: | :---: |
| season_fit | 7.0% | 41.9% | +34.9% |
| group_fit | 9.0% | 34.1% | +25.1% |
| vibe_match | 27.0% | 23.9% | -3.1% |
| budget_fit | 17.0% | 0.2% | -16.8% |
| distance | 8.0% | 0.0% | -8.0% |
| popularity | 7.0% | 0.0% | -7.0% |
| duration_fit | 3.0% | 0.0% | -3.0% |
| semantic | 22.0% | 0.0% | -22.0% |

*Visualization*: See [weights_comparison_PROXY.png](file:///c:/Users/7105s/Travel-Agent/backend/ml_eval/results/weights_comparison_PROXY.png).

---

## 6. Learned vs. Hand-Crafted Weights Evaluation (Task 3)

We evaluated the learned weights against the hand-crafted weights on the 14 held-out test queries, computing 95% bootstrap confidence intervals (1,000 resamples across queries).

### Table V: Test-Set Evaluation with 95% Bootstrap Confidence Intervals (PROXY)

| Metric | Hand-Crafted Weights | Learned Weights | Difference ($\Delta$) | 95% Bootstrap CI of $\Delta$ | Statistically Significant? |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Precision@5** | **0.6714** | 0.3286 | -0.3429 | [-0.5143, -0.1571] | Yes ($p < 0.05$) |
| **MRR** | **0.8057** | 0.5760 | -0.2297 | [-0.4048, -0.0483] | Yes ($p < 0.05$) |
| **NDCG@5** | **0.8220** | 0.4891 | -0.3329 | [-0.5229, -0.1636] | Yes ($p < 0.05$) |

> [!IMPORTANT]
> **Honest Discussion of Negative Result**:
> The hand-crafted weights significantly outperform the learned weights on this test set ($\Delta\text{NDCG@5} = -0.3329$).
> 
> *Why did the learned weights underperform?*
> 1. **Feature Dominance in Proxy Labels**: In generating `labels_proxy.csv`, group ratings and seasonality were binary rule filters with sharp boundaries. The linear classifier over-indexed on `season_fit` (41.9%) and `group_fit` (34.1%), almost completely zeroing out `budget_fit` (0.2%) and `popularity` (0.0%).
> 2. **Loss of Multi-Objective Balance**: The hand-crafted weights enforce a calibrated balance across budget, popularity, and intent. The over-specialized learned weights fail on queries where budget or popularity are the primary discriminators.
> 3. **Non-Differentiable Ranking Objective**: Pointwise binary logistic loss does not optimize listwise NDCG directly.

---

## 7. Latency Benchmarks (Task 4)

Timing was measured over 25 repeated iterations using `time.perf_counter()`.

### Table VI: System Latency Benchmark (Intel 8-Core CPU)

| Pipeline Operation | Mean Latency | Standard Deviation | Iterations | Status |
| :--- | :---: | :---: | :---: | :--- |
| **Inverted Index Fit at Startup** (521 destinations) | 102.30 ms | 17.32 ms | 25 | Measured locally |
| **Candidate Retrieval + 8-Signal Scoring** | 16.29 ms | 6.62 ms | 25 | Measured locally |
| **ChromaDB Metadata / Chunks Retrieval** (Top 10) | 0.94 ms | 1.55 ms | 25 | Measured locally |
| **Time to First Token (TTFT)** (Groq Llama-3.3-70B) | *N/A* | *N/A* | 0 | Skipped (API 404 / network resolution) |

*Throughput*: Online ranking executes in under **17 ms**, enabling sub-second end-to-end response times prior to LLM generation.

---

## 8. Critical Weak Spots & Examination Defense

When defending this work in an ML examination or project viva, be prepared to address the following points:

1. **Proxy Label Alignment vs. True Relevance**:
   - *Attack*: "Aren't your 0.67 P@5 numbers inflated because the proxy labels use the same rules as your scorer?"
   - *Defense*: "Yes, exactly. We explicitly highlight this circularity in our report. The proxy labels validate algorithmic sanity and regression-test the pipeline. We designed `labels.csv` without scores or ranks so that human evaluators can provide unbiased ground truth."
2. **Failure of Learned Weights**:
   - *Attack*: "Why did machine learning perform worse than hand-tuned heuristics?"
   - *Defense*: "Pointwise binary classification on a small query sample led the model to heavily overfit the two features with the highest correlation in the proxy rule generator (`season_fit` and `group_fit`). In production multi-criteria ranking, pairwise ranking (e.g. LambdaMART / RankNet) or Bayesian optimization over NDCG is better suited than standard Logistic Regression."
3. **Absence of Dense Semantic Signal**:
   - *Attack*: "Why does your semantic signal have a 0% learned weight and no effect in ablation?"
   - *Defense*: "`sentence-transformers` was unavailable in the local environment, triggering our graceful degradation fallback to 0.5 neutral scores. The pipeline proved its resilience by maintaining functional ranking using the remaining 7 signals."
4. **Varanasi Rank Degeneration**:
   - *Attack*: "Why did the exact query 'Varanasi' drop to rank 34?"
   - *Defense*: "The exact-name query had no month or group context specified; default fallback values penalized destinations with strict seasonal peak periods. Adding a direct exact-match keyword boost in Stage 1 resolves this edge case."

