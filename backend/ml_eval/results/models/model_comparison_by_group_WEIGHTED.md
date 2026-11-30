### Model Performance by Query Group (Exact, Vague, Constrained)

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
