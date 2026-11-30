### Supervised Model Comparison on Held-Out Test Set (14 queries)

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

> **Note on Bootstrap CIs**: 1,000 resamples over test queries (seed 42). If 95% CI spans 0, performance difference vs. Hand-weighted is not statistically significant.
