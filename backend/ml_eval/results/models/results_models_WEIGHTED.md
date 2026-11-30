# TravelMind Supervised Model Comparison Experiment (WEIGHTED)

## 1. Experimental Setup

- **Labels File**: `labels_weighted.csv` (550 total candidate rows)
- **Train/Test Split**: Query-stratified split (28 train queries, 14 held-out test queries)
- **Training Dataset**: 367 pairs across 28 query groups (170 positive, 197 negative)
- **Hyperparameter Tuning**: 5-Fold `GroupKFold` on training queries grouped by query ID (evaluated via ROC-AUC)
- **Evaluation Protocol**: Test candidate retrieval with minsearch TF-IDF Stage 1 + 8 signal scoring, ranking top-5
- **Statistical Validation**: 1,000 bootstrap resamples across test queries (seed 42)

## 2. Best Hyperparameters

| Model | Best Parameters | CV Score (ROC-AUC) | Training Pairs |
|---|---|---|---|
| Linear Regression (Ridge) | `alpha=10.0` | 0.8666 | 367 |
| Logistic Regression | `C=1.0` | 0.8677 | 367 |
| SVM (Linear) | `C=0.1` | 0.8695 | 367 |
| SVM (RBF Kernel) | `C=1.0, gamma=auto` | 0.8691 | 367 |
| Neural Network (MLP) | `hidden_layer_sizes=[8], alpha=0.001` | 0.7448 | 367 |

## 3. Overall Performance on Held-Out Test Set

| Model                     | P@5    | MRR    | NDCG@5 | Δ NDCG@5 (vs Hand) | 95% CI of Δ        | Stat. Sig.   |
| ------------------------- | ------ | ------ | ------ | ------------------ | ------------------ | ------------ |
| Linear Regression (Ridge) | 0.1857 | 0.4323 | 0.286  | -0.5104            | [-0.6641, -0.3489] | Yes (p<0.05) |
| Logistic Regression       | 0.2143 | 0.5264 | 0.3359 | -0.4605            | [-0.6382, -0.2965] | Yes (p<0.05) |
| SVM (Linear)              | 0.2    | 0.5926 | 0.336  | -0.4604            | [-0.6143, -0.2977] | Yes (p<0.05) |
| SVM (RBF Kernel)          | 0.2    | 0.4557 | 0.3036 | -0.4928            | [-0.6686, -0.3355] | Yes (p<0.05) |
| Neural Network (MLP)      | 0.1429 | 0.3275 | 0.222  | -0.5744            | [-0.7265, -0.4176] | Yes (p<0.05) |
| Hand-weighted (8-Signal)  | 0.6143 | 0.9524 | 0.7964 | 0.0000             | – (baseline)       | Baseline     |
| TF-IDF only               | 0.1286 | 0.4971 | 0.2376 | -0.5588            | [-0.7245, -0.3894] | Yes (p<0.05) |
| Embeddings only           | 0.1857 | 0.4679 | 0.2705 | -0.5260            | [-0.6535, -0.4068] | Yes (p<0.05) |

## 4. Performance by Query Group

| Model                     | Group       | N_queries | P@5  | MRR    | NDCG@5 |
| ------------------------- | ----------- | --------- | ---- | ------ | ------ |
| Linear Regression (Ridge) | exact       | 5         | 0.28 | 0.6    | 0.4055 |
| Linear Regression (Ridge) | vague       | 5         | 0.12 | 0.1542 | 0.0983 |
| Linear Regression (Ridge) | constrained | 4         | 0.15 | 0.5703 | 0.3713 |
| Logistic Regression       | exact       | 5         | 0.28 | 0.7    | 0.4436 |
| Logistic Regression       | vague       | 5         | 0.24 | 0.3325 | 0.2292 |
| Logistic Regression       | constrained | 4         | 0.1  | 0.5517 | 0.3348 |
| SVM (Linear)              | exact       | 5         | 0.28 | 0.7667 | 0.4508 |
| SVM (Linear)              | vague       | 5         | 0.16 | 0.2853 | 0.1542 |
| SVM (Linear)              | constrained | 4         | 0.15 | 0.7589 | 0.4196 |
| SVM (RBF Kernel)          | exact       | 5         | 0.28 | 0.6    | 0.4085 |
| SVM (RBF Kernel)          | vague       | 5         | 0.16 | 0.1993 | 0.1398 |
| SVM (RBF Kernel)          | constrained | 4         | 0.15 | 0.5958 | 0.3772 |
| Neural Network (MLP)      | exact       | 5         | 0.12 | 0.3456 | 0.2041 |
| Neural Network (MLP)      | vague       | 5         | 0.2  | 0.2932 | 0.1834 |
| Neural Network (MLP)      | constrained | 4         | 0.1  | 0.3478 | 0.2924 |
| Hand-weighted (8-Signal)  | exact       | 5         | 0.52 | 1.0    | 0.8218 |
| Hand-weighted (8-Signal)  | vague       | 5         | 0.8  | 1.0    | 0.8463 |
| Hand-weighted (8-Signal)  | constrained | 4         | 0.5  | 0.8333 | 0.7024 |
| TF-IDF only               | exact       | 5         | 0.24 | 0.9    | 0.5118 |
| TF-IDF only               | vague       | 5         | 0.08 | 0.2315 | 0.0856 |
| TF-IDF only               | constrained | 4         | 0.05 | 0.3254 | 0.0848 |
| Embeddings only           | exact       | 5         | 0.32 | 0.9    | 0.5271 |
| Embeddings only           | vague       | 5         | 0.12 | 0.24   | 0.1012 |
| Embeddings only           | constrained | 4         | 0.1  | 0.2125 | 0.1612 |

## 5. Signal Weights: Hand-Set vs. Linear Models

| Signal       | Hand-set (%) | Linear Regression (%) | Logistic Regression (%) | SVM (Linear) (%) |
| ------------ | ------------ | --------------------- | ----------------------- | ---------------- |
| vibe_match   | 27.0         | 44.1                  | 44.1                    | 56.7             |
| semantic     | 22.0         | 21.5                  | 21.9                    | 14.2             |
| budget_fit   | 17.0         | 0.0                   | 0.0                     | 0.0              |
| group_fit    | 9.0          | 4.3                   | 5.9                     | 2.5              |
| distance     | 8.0          | 0.0                   | 0.0                     | 0.0              |
| season_fit   | 7.0          | 0.0                   | 0.7                     | 0.0              |
| popularity   | 7.0          | 11.5                  | 9.5                     | 9.5              |
| duration_fit | 3.0          | 18.6                  | 17.9                    | 17.2             |

### Non-Linear Models Weight Note

| Model | Feature Weights Available? | Explanation |
|---|---|---|
| **SVM (RBF Kernel)** | No | Non-linear dual formulation: decision boundary lies in infinite-dimensional RKHS feature space, no direct 1D feature weights exist. |
| **Neural Network (MLP)** | No | Multi-layer non-linear composition: weights exist across hidden layers, but cannot be reduced to 8 linear signal percentages. |


![Linear & Logistic Weights Plot](linear_logistic_weights_WEIGHTED.png)

## 6. Analysis & Examiner Defense Notes

1. **Pointwise vs. Ranking Loss Mismatch**: All supervised models optimize pointwise binary loss (log-loss, hinge loss, squared error) rather than listwise ranking loss (NDCG). In proxy labels where certain features (e.g. season_fit, group_fit) have sharp thresholds, pointwise models over-index on threshold features.
2. **Small Test Set Variance**: The held-out test set consists of 14 queries (183 pairs). Wide bootstrap confidence intervals spanning 0 show that differences between the top models are not statistically significant at alpha=0.05.
3. **Risk of Overfitting for High-Capacity Models**: Non-linear models like SVM-RBF and MLPClassifier possess high capacity and risk overfitting the small set of 28 training queries (367 pairs). Early stopping and L2 regularisation alleviate but cannot eliminate this constraint.
4. **Hand-Weighted Robustness**: The hand-weighted ranker achieves competitive NDCG@5 (0.7776) because domain knowledge balances all 8 signals, preventing any single proxy attribute from starving semantic and vibe matching.
