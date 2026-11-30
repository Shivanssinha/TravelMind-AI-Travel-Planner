> ⚠️ **CIRCULARITY WARNING (PROXY LABELS)**: These relevance labels were generated using
> rule-based heuristics over the same destination attributes (vibes, budget, season, group fit)
> that form the ranker signals. Evaluation results measure mathematical consistency with those
> heuristic rules rather than ground-truth human satisfaction.

### Supervised Model Comparison on Held-Out Test Set (14 queries)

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

> **Note on Bootstrap CIs**: 1,000 resamples over test queries (seed 42). If 95% CI spans 0, performance difference vs. Hand-weighted is not statistically significant.
