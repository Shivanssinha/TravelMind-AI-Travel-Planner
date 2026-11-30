> [!WARNING]
> **DATASET NOTICE**: Generated using **PROXY LABELS** (`labels_proxy.csv`). Proxy labels share features with the scoring model (circularity). Real human label evaluation is required for final publication claims.

### Baselines Comparison by Query Group (PROXY)

| Query Group | Method                  | Precision@5 | MRR    | NDCG@5 | N_Queries |
| ----------- | ----------------------- | ----------- | ------ | ------ | --------- |
| exact       | TF-IDF only             | 0.24        | 0.9    | 0.9302 | 5         |
| exact       | Embeddings only         | 0.24        | 0.9    | 0.9016 | 5         |
| exact       | Hand-weighted 8-signal  | 0.2         | 0.8143 | 0.8    | 5         |
| exact       | Full two-stage pipeline | 0.2         | 0.8143 | 0.8    | 5         |
| vague       | TF-IDF only             | 0.08        | 0.237  | 0.0856 | 5         |
| vague       | Embeddings only         | 0.12        | 0.24   | 0.1012 | 5         |
| vague       | Hand-weighted 8-signal  | 0.8         | 1.0    | 0.8463 | 5         |
| vague       | Full two-stage pipeline | 0.8         | 1.0    | 0.8463 | 5         |
| constrained | TF-IDF only             | 0.15        | 0.3472 | 0.1807 | 4         |
| constrained | Embeddings only         | 0.05        | 0.1744 | 0.0535 | 4         |
| constrained | Hand-weighted 8-signal  | 0.6         | 0.8333 | 0.6637 | 4         |
| constrained | Full two-stage pipeline | 0.6         | 0.8333 | 0.6637 | 4         |
