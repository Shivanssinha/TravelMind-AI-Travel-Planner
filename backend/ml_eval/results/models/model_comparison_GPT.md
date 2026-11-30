### Supervised Model Comparison on Held-Out Test Set (14 queries)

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

> **Note on Bootstrap CIs**: 1,000 resamples over test queries (seed 42). If 95% CI spans 0, performance difference vs. Hand-weighted is not statistically significant.
