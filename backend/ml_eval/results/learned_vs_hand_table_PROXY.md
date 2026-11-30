> [!WARNING]
> **DATASET NOTICE**: Generated using **PROXY LABELS** (`labels_proxy.csv`). Proxy labels share features with the scoring model (circularity). Real human label evaluation is required for final publication claims.

### Learned Weights vs. Hand-Crafted Weights Evaluation on Test Set

| Metric      | Hand Weights | Learned Weights | Delta (Learned - Hand) | Bootstrap 95% CI of Delta | Statistically Significant |
| ----------- | ------------ | --------------- | ---------------------- | ------------------------- | ------------------------- |
| PRECISION@5 | 0.5286       | 0.3286          | -0.2000                | [-0.3429, -0.0571]        | Yes (p < 0.05)            |
| MRR         | 0.8861       | 0.5760          | -0.3101                | [-0.4850, -0.1190]        | Yes (p < 0.05)            |
| NDCG@5      | 0.7776       | 0.4891          | -0.2885                | [-0.4646, -0.1199]        | Yes (p < 0.05)            |

> **Interpretation Note**: When 95% Bootstrap CI spans 0, the difference between learned and hand-crafted weights is not statistically significant at alpha = 0.05 on the test set.
