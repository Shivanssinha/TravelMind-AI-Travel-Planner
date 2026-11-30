### Baselines Comparison by Query Group (HUMAN)

| Query Group | Method                  | Precision@5 | MRR    | NDCG@5 | N_Queries |
| ----------- | ----------------------- | ----------- | ------ | ------ | --------- |
| exact       | TF-IDF only             | 0.24        | 0.9    | 0.3433 | 5         |
| exact       | Embeddings only         | 0.32        | 0.9    | 0.4035 | 5         |
| exact       | Hand-weighted 8-signal  | 0.76        | 1.0    | 0.826  | 5         |
| exact       | Full two-stage pipeline | 0.76        | 1.0    | 0.826  | 5         |
| vague       | TF-IDF only             | 0.08        | 0.2315 | 0.0856 | 5         |
| vague       | Embeddings only         | 0.12        | 0.24   | 0.1012 | 5         |
| vague       | Hand-weighted 8-signal  | 0.8         | 1.0    | 0.8463 | 5         |
| vague       | Full two-stage pipeline | 0.8         | 1.0    | 0.8463 | 5         |
| constrained | TF-IDF only             | 0.05        | 0.3254 | 0.0848 | 4         |
| constrained | Embeddings only         | 0.1         | 0.2125 | 0.1612 | 4         |
| constrained | Hand-weighted 8-signal  | 0.5         | 0.8333 | 0.7024 | 4         |
| constrained | Full two-stage pipeline | 0.5         | 0.8333 | 0.7024 | 4         |
