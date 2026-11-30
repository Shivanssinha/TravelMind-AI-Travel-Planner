> [!WARNING]
> **DATASET NOTICE**: Generated using **PROXY LABELS** (`labels_proxy.csv`). Proxy labels share features with the scoring model (circularity). Real human label evaluation is required for final publication claims.

### Baselines Comparison on Held-Out Test Queries

| Method                  | Precision@5 | MRR    | NDCG@5 |
| ----------------------- | ----------- | ------ | ------ |
| TF-IDF only             | 0.1571      | 0.5053 | 0.4144 |
| Embeddings only         | 0.1429      | 0.457  | 0.3734 |
| Hand-weighted 8-signal  | 0.5286      | 0.8861 | 0.7776 |
| Full two-stage pipeline | 0.5286      | 0.8861 | 0.7776 |
