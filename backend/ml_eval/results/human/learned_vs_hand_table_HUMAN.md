### Learned Weights vs. Hand-Crafted Weights Evaluation on Test Set

| Metric      | Hand Weights | Learned Weights | Delta (Learned - Hand) | Bootstrap 95% CI of Delta | Statistically Significant |
| ----------- | ------------ | --------------- | ---------------------- | ------------------------- | ------------------------- |
| PRECISION@5 | 0.7000       | 0.3571          | -0.3429                | [-0.4286, -0.2429]        | Yes (p < 0.05)            |
| MRR         | 0.9524       | 0.8488          | -0.1036                | [-0.2227, +0.0000]        | No (CI spans 0)           |
| NDCG@5      | 0.7979       | 0.4698          | -0.3281                | [-0.4296, -0.2317]        | Yes (p < 0.05)            |

> **Interpretation Note**: When 95% Bootstrap CI spans 0, the difference between learned and hand-crafted weights is not statistically significant at alpha = 0.05 on the test set.
