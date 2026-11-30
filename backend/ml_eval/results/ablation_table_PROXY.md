> [!WARNING]
> **DATASET NOTICE**: Generated using **PROXY LABELS** (`labels_proxy.csv`). Proxy labels share features with the scoring model (circularity). Real human label evaluation is required for final publication claims.

### Ranking Signal Ablation Study (Held-Out Test Queries)

| Configuration        | Precision@5 | MRR    | NDCG@5 | Top-3 changed (%) | Budget satisfied (%) |
| -------------------- | ----------- | ------ | ------ | ----------------- | -------------------- |
| Full model           | 0.5286      | 0.8861 | 0.7776 | –                 | 85.7%                |
| Without vibe match   | 0.4857      | 0.8146 | 0.7246 | 28.6%             | 88.1%                |
| Without semantic     | 0.6714      | 0.8057 | 0.822  | 92.9%             | 85.7%                |
| Without budget fit   | 0.3429      | 0.764  | 0.6347 | 57.1%             | 69.0%                |
| Without group fit    | 0.5429      | 0.8881 | 0.7735 | 71.4%             | 85.7%                |
| Without distance     | 0.5286      | 0.8861 | 0.7776 | 0.0%              | 85.7%                |
| Without season fit   | 0.4286      | 0.8146 | 0.6698 | 21.4%             | 85.7%                |
| Without popularity   | 0.4429      | 0.789  | 0.6727 | 85.7%             | 85.7%                |
| Without duration fit | 0.5286      | 0.8854 | 0.7749 | 35.7%             | 85.7%                |
