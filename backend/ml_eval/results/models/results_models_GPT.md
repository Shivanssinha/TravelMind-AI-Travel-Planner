# TravelMind Supervised Model Comparison Experiment (GPT)

## 1. Experimental Setup

- **Labels File**: `labels_gpt.csv.` (550 total candidate rows)
- **Train/Test Split**: Query-stratified split (28 train queries, 14 held-out test queries)
- **Training Dataset**: 367 pairs across 28 query groups (211 positive, 156 negative)
- **Hyperparameter Tuning**: 5-Fold `GroupKFold` on training queries grouped by query ID (evaluated via ROC-AUC)
- **Evaluation Protocol**: Test candidate retrieval with minsearch TF-IDF Stage 1 + 8 signal scoring, ranking top-5
- **Statistical Validation**: 1,000 bootstrap resamples across test queries (seed 42)

## 2. Best Hyperparameters

| Model | Best Parameters | CV Score (ROC-AUC) | Training Pairs |
|---|---|---|---|
| Linear Regression (Ridge) | `alpha=1.0` | 0.9384 | 367 |
| Logistic Regression | `C=10.0` | 0.9406 | 367 |
| SVM (Linear) | `C=10.0` | 0.9423 | 367 |
| SVM (RBF Kernel) | `C=10.0, gamma=auto` | 0.9418 | 367 |
| Neural Network (MLP) | `hidden_layer_sizes=[8], alpha=0.001` | 0.7867 | 367 |

## 3. Overall Performance on Held-Out Test Set

| Model                     | P@5    | MRR    | NDCG@5 | Δ NDCG@5 (vs Hand) | 95% CI of Δ        | Stat. Sig.   |
| ------------------------- | ------ | ------ | ------ | ------------------ | ------------------ | ------------ |
| Linear Regression (Ridge) | 0.1143 | 0.4674 | 0.2093 | -0.5886            | [-0.7254, -0.4262] | Yes (p<0.05) |
| Logistic Regression       | 0.3    | 0.7556 | 0.4079 | -0.3900            | [-0.5088, -0.2758] | Yes (p<0.05) |
| SVM (Linear)              | 0.3571 | 0.7655 | 0.4572 | -0.3407            | [-0.4700, -0.2122] | Yes (p<0.05) |
| SVM (RBF Kernel)          | 0.3714 | 0.8651 | 0.4914 | -0.3065            | [-0.4097, -0.2118] | Yes (p<0.05) |
| Neural Network (MLP)      | 0.1429 | 0.3275 | 0.1948 | -0.6031            | [-0.7426, -0.4559] | Yes (p<0.05) |
| Hand-weighted (8-Signal)  | 0.7    | 0.9524 | 0.7979 | 0.0000             | – (baseline)       | Baseline     |
| TF-IDF only               | 0.1286 | 0.4971 | 0.1774 | -0.6205            | [-0.7666, -0.4779] | Yes (p<0.05) |
| Embeddings only           | 0.1857 | 0.4679 | 0.2263 | -0.5716            | [-0.6827, -0.4621] | Yes (p<0.05) |

## 4. Performance by Query Group

| Model                     | Group       | N_queries | P@5  | MRR    | NDCG@5 |
| ------------------------- | ----------- | --------- | ---- | ------ | ------ |
| Linear Regression (Ridge) | exact       | 5         | 0.2  | 0.6286 | 0.2505 |
| Linear Regression (Ridge) | vague       | 5         | 0.0  | 0.0747 | 0.0    |
| Linear Regression (Ridge) | constrained | 4         | 0.15 | 0.7569 | 0.4196 |
| Logistic Regression       | exact       | 5         | 0.4  | 0.9    | 0.4619 |
| Logistic Regression       | vague       | 5         | 0.24 | 0.6067 | 0.2725 |
| Logistic Regression       | constrained | 4         | 0.25 | 0.7614 | 0.5096 |
| SVM (Linear)              | exact       | 5         | 0.44 | 0.9    | 0.4929 |
| SVM (Linear)              | vague       | 5         | 0.28 | 0.6333 | 0.3195 |
| SVM (Linear)              | constrained | 4         | 0.35 | 0.7625 | 0.5848 |
| SVM (RBF Kernel)          | exact       | 5         | 0.44 | 0.9    | 0.4958 |
| SVM (RBF Kernel)          | vague       | 5         | 0.32 | 0.9    | 0.4124 |
| SVM (RBF Kernel)          | constrained | 4         | 0.35 | 0.7778 | 0.5848 |
| Neural Network (MLP)      | exact       | 5         | 0.12 | 0.3456 | 0.128  |
| Neural Network (MLP)      | vague       | 5         | 0.2  | 0.2932 | 0.1834 |
| Neural Network (MLP)      | constrained | 4         | 0.1  | 0.3478 | 0.2924 |
| Hand-weighted (8-Signal)  | exact       | 5         | 0.76 | 1.0    | 0.826  |
| Hand-weighted (8-Signal)  | vague       | 5         | 0.8  | 1.0    | 0.8463 |
| Hand-weighted (8-Signal)  | constrained | 4         | 0.5  | 0.8333 | 0.7024 |
| TF-IDF only               | exact       | 5         | 0.24 | 0.9    | 0.3433 |
| TF-IDF only               | vague       | 5         | 0.08 | 0.2315 | 0.0856 |
| TF-IDF only               | constrained | 4         | 0.05 | 0.3254 | 0.0848 |
| Embeddings only           | exact       | 5         | 0.32 | 0.9    | 0.4035 |
| Embeddings only           | vague       | 5         | 0.12 | 0.24   | 0.1012 |
| Embeddings only           | constrained | 4         | 0.1  | 0.2125 | 0.1612 |

## 5. Signal Weights: Hand-Set vs. Linear Models

| Signal       | Hand-set (%) | Linear Regression (%) | Logistic Regression (%) | SVM (Linear) (%) |
| ------------ | ------------ | --------------------- | ----------------------- | ---------------- |
| vibe_match   | 27.0         | 24.8                  | 31.7                    | 43.2             |
| semantic     | 22.0         | 45.4                  | 41.2                    | 33.8             |
| budget_fit   | 17.0         | 0.0                   | 3.1                     | 4.5              |
| group_fit    | 9.0          | 0.0                   | 0.0                     | 0.0              |
| distance     | 8.0          | 0.0                   | 0.0                     | 0.0              |
| season_fit   | 7.0          | 0.0                   | 0.1                     | 0.0              |
| popularity   | 7.0          | 9.8                   | 5.3                     | 4.9              |
| duration_fit | 3.0          | 20.1                  | 18.7                    | 13.6             |

### Non-Linear Models Weight Note

| Model | Feature Weights Available? | Explanation |
|---|---|---|
| **SVM (RBF Kernel)** | No | Non-linear dual formulation: decision boundary lies in infinite-dimensional RKHS feature space, no direct 1D feature weights exist. |
| **Neural Network (MLP)** | No | Multi-layer non-linear composition: weights exist across hidden layers, but cannot be reduced to 8 linear signal percentages. |


![Linear & Logistic Weights Plot](linear_logistic_weights_GPT.png)

## 6. Analysis & Examiner Defense Notes

1. **Pointwise vs. Ranking Loss Mismatch**: All supervised models optimize pointwise binary loss (log-loss, hinge loss, squared error) rather than listwise ranking loss (NDCG). In proxy labels where certain features (e.g. season_fit, group_fit) have sharp thresholds, pointwise models over-index on threshold features.
2. **Small Test Set Variance**: The held-out test set consists of 14 queries (183 pairs). Wide bootstrap confidence intervals spanning 0 show that differences between the top models are not statistically significant at alpha=0.05.
3. **Risk of Overfitting for High-Capacity Models**: Non-linear models like SVM-RBF and MLPClassifier possess high capacity and risk overfitting the small set of 28 training queries (367 pairs). Early stopping and L2 regularisation alleviate but cannot eliminate this constraint.
4. **Hand-Weighted Robustness**: The hand-weighted ranker achieves competitive NDCG@5 (0.7776) because domain knowledge balances all 8 signals, preventing any single proxy attribute from starving semantic and vibe matching.
