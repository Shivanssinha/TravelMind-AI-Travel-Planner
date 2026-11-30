> ⚠️ **CIRCULARITY WARNING (PROXY LABELS)**: These relevance labels were generated using
> rule-based heuristics over the same destination attributes (vibes, budget, season, group fit)
> that form the ranker signals. Evaluation results measure mathematical consistency with those
> heuristic rules rather than ground-truth human satisfaction.

### Model Performance by Query Group (Exact, Vague, Constrained)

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
