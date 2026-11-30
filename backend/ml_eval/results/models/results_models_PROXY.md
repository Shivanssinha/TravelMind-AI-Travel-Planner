# TravelMind Supervised Model Comparison Experiment (PROXY)

> ⚠️ **CIRCULARITY WARNING (PROXY LABELS)**: These relevance labels were generated using
> rule-based heuristics over the same destination attributes (vibes, budget, season, group fit)
> that form the ranker signals. Evaluation results measure mathematical consistency with those
> heuristic rules rather than ground-truth human satisfaction.

## 1. Experimental Setup

- **Labels File**: `labels_proxy.csv` (550 total candidate rows)
- **Train/Test Split**: Query-stratified split (28 train queries, 14 held-out test queries)
- **Training Dataset**: 367 pairs across 28 query groups (207 positive, 160 negative)
- **Hyperparameter Tuning**: 5-Fold `GroupKFold` on training queries grouped by query ID (evaluated via ROC-AUC)
- **Evaluation Protocol**: Test candidate retrieval with minsearch TF-IDF Stage 1 + 8 signal scoring, ranking top-5
- **Statistical Validation**: 1,000 bootstrap resamples across test queries (seed 42)

## 2. Best Hyperparameters

| Model | Best Parameters | CV Score (ROC-AUC) | Training Pairs |
|---|---|---|---|
| Linear Regression (Ridge) | `alpha=0.01` | 0.7256 | 367 |
| Logistic Regression | `C=10.0` | 0.7096 | 367 |
| SVM (Linear) | `C=1.0` | 0.6810 | 367 |
| SVM (RBF Kernel) | `C=10.0, gamma=scale` | 0.8138 | 367 |
| Neural Network (MLP) | `hidden_layer_sizes=[16, 8], alpha=1.0` | 0.7591 | 367 |

## 3. Overall Performance on Held-Out Test Set

| Model                     | P@5    | MRR    | NDCG@5 | Δ NDCG@5 (vs Hand) | 95% CI of Δ        | Stat. Sig.   |
| ------------------------- | ------ | ------ | ------ | ------------------ | ------------------ | ------------ |
| Linear Regression (Ridge) | 0.1286 | 0.1627 | 0.1186 | -0.6590            | [-0.8129, -0.4823] | Yes (p<0.05) |
| Logistic Regression       | 0.1286 | 0.1958 | 0.1265 | -0.6511            | [-0.8165, -0.4429] | Yes (p<0.05) |
| SVM (Linear)              | 0.1571 | 0.206  | 0.1491 | -0.6285            | [-0.8110, -0.4443] | Yes (p<0.05) |
| SVM (RBF Kernel)          | 0.2    | 0.3444 | 0.2454 | -0.5322            | [-0.7436, -0.3419] | Yes (p<0.05) |
| Neural Network (MLP)      | 0.1429 | 0.2335 | 0.1553 | -0.6223            | [-0.7932, -0.4258] | Yes (p<0.05) |
| Hand-weighted (8-Signal)  | 0.5286 | 0.8861 | 0.7776 | 0.0000             | – (baseline)       | Baseline     |
| TF-IDF only               | 0.1571 | 0.5053 | 0.4144 | -0.3632            | [-0.6283, -0.0453] | Yes (p<0.05) |
| Embeddings only           | 0.1429 | 0.457  | 0.3734 | -0.4041            | [-0.6651, -0.1155] | Yes (p<0.05) |

## 4. Performance by Query Group

| Model                     | Group       | N_queries | P@5  | MRR    | NDCG@5 |
| ------------------------- | ----------- | --------- | ---- | ------ | ------ |
| Linear Regression (Ridge) | exact       | 5         | 0.0  | 0.0147 | 0.0    |
| Linear Regression (Ridge) | vague       | 5         | 0.32 | 0.3264 | 0.2894 |
| Linear Regression (Ridge) | constrained | 4         | 0.05 | 0.143  | 0.0535 |
| Logistic Regression       | exact       | 5         | 0.0  | 0.0121 | 0.0    |
| Logistic Regression       | vague       | 5         | 0.32 | 0.3164 | 0.2864 |
| Logistic Regression       | constrained | 4         | 0.05 | 0.2745 | 0.0848 |
| SVM (Linear)              | exact       | 5         | 0.0  | 0.0102 | 0.0    |
| SVM (Linear)              | vague       | 5         | 0.4  | 0.3457 | 0.3495 |
| SVM (Linear)              | constrained | 4         | 0.05 | 0.2763 | 0.0848 |
| SVM (RBF Kernel)          | exact       | 5         | 0.08 | 0.1143 | 0.1248 |
| SVM (RBF Kernel)          | vague       | 5         | 0.2  | 0.2334 | 0.2    |
| SVM (RBF Kernel)          | constrained | 4         | 0.35 | 0.7708 | 0.4528 |
| Neural Network (MLP)      | exact       | 5         | 0.04 | 0.0787 | 0.0474 |
| Neural Network (MLP)      | vague       | 5         | 0.28 | 0.3463 | 0.2767 |
| Neural Network (MLP)      | constrained | 4         | 0.1  | 0.2861 | 0.1383 |
| Hand-weighted (8-Signal)  | exact       | 5         | 0.2  | 0.8143 | 0.8    |
| Hand-weighted (8-Signal)  | vague       | 5         | 0.8  | 1.0    | 0.8463 |
| Hand-weighted (8-Signal)  | constrained | 4         | 0.6  | 0.8333 | 0.6637 |
| TF-IDF only               | exact       | 5         | 0.24 | 0.9    | 0.9302 |
| TF-IDF only               | vague       | 5         | 0.08 | 0.237  | 0.0856 |
| TF-IDF only               | constrained | 4         | 0.15 | 0.3472 | 0.1807 |
| Embeddings only           | exact       | 5         | 0.24 | 0.9    | 0.9016 |
| Embeddings only           | vague       | 5         | 0.12 | 0.24   | 0.1012 |
| Embeddings only           | constrained | 4         | 0.05 | 0.1744 | 0.0535 |

## 5. Signal Weights: Hand-Set vs. Linear Models

| Signal       | Hand-set (%) | Linear Regression (%) | Logistic Regression (%) | SVM (Linear) (%) |
| ------------ | ------------ | --------------------- | ----------------------- | ---------------- |
| vibe_match   | 27.0         | 20.4                  | 23.1                    | 41.2             |
| semantic     | 22.0         | 0.0                   | 0.0                     | 0.0              |
| budget_fit   | 17.0         | 0.0                   | 0.6                     | 0.0              |
| group_fit    | 9.0          | 51.5                  | 37.9                    | 0.0              |
| distance     | 8.0          | 0.0                   | 0.0                     | 0.0              |
| season_fit   | 7.0          | 28.1                  | 38.4                    | 58.8             |
| popularity   | 7.0          | 0.0                   | 0.0                     | 0.0              |
| duration_fit | 3.0          | 0.0                   | 0.0                     | 0.0              |

### Non-Linear Models Weight Note

| Model | Feature Weights Available? | Explanation |
|---|---|---|
| **SVM (RBF Kernel)** | No | Non-linear dual formulation: decision boundary lies in infinite-dimensional RKHS feature space, no direct 1D feature weights exist. |
| **Neural Network (MLP)** | No | Multi-layer non-linear composition: weights exist across hidden layers, but cannot be reduced to 8 linear signal percentages. |


![Linear & Logistic Weights Plot](linear_logistic_weights_PROXY.png)

## 6. Analysis & Examiner Defense Notes

1. **Pointwise vs. Ranking Loss Mismatch**: All supervised models optimize pointwise binary loss (log-loss, hinge loss, squared error) rather than listwise ranking loss (NDCG). In proxy labels where certain features (e.g. season_fit, group_fit) have sharp thresholds, pointwise models over-index on threshold features.
2. **Small Test Set Variance**: The held-out test set consists of 14 queries (183 pairs). Wide bootstrap confidence intervals spanning 0 show that differences between the top models are not statistically significant at alpha=0.05.
3. **Risk of Overfitting for High-Capacity Models**: Non-linear models like SVM-RBF and MLPClassifier possess high capacity and risk overfitting the small set of 28 training queries (367 pairs). Early stopping and L2 regularisation alleviate but cannot eliminate this constraint.
4. **Hand-Weighted Robustness**: The hand-weighted ranker achieves competitive NDCG@5 (0.7776) because domain knowledge balances all 8 signals, preventing any single proxy attribute from starving semantic and vibe matching.
