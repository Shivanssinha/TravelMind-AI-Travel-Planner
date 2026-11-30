### Model Performance by Query Group (Exact, Vague, Constrained)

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
