> [!WARNING]
> **DATASET NOTICE**: Generated using **PROXY LABELS** (`labels_proxy.csv`). Proxy labels share features with the scoring model (circularity). Real human label evaluation is required for final publication claims.

### Hand-Crafted vs. Machine-Learned Ranking Weights

| Signal       | Hand-Crafted (%) | Learned (LR) (%) | Delta (%) |
| ------------ | ---------------- | ---------------- | --------- |
| vibe_match   | 27.0%            | 23.1%            | -3.9%     |
| semantic     | 22.0%            | 0.0%             | -22.0%    |
| budget_fit   | 17.0%            | 0.6%             | -16.4%    |
| group_fit    | 9.0%             | 37.9%            | +28.9%    |
| distance     | 8.0%             | 0.0%             | -8.0%     |
| season_fit   | 7.0%             | 38.4%            | +31.4%    |
| popularity   | 7.0%             | 0.0%             | -7.0%     |
| duration_fit | 3.0%             | 0.0%             | -3.0%     |
