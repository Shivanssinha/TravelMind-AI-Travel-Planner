### Ranking Signal Ablation Study (Held-Out Test Queries)

| Configuration        | Precision@5 | MRR    | NDCG@5 | Top-3 changed (%) | Budget satisfied (%) |
| -------------------- | ----------- | ------ | ------ | ----------------- | -------------------- |
| Full model           | 0.7         | 0.9524 | 0.7979 | –                 | 85.7%                |
| Without vibe match   | 0.6143      | 0.7988 | 0.644  | 28.6%             | 88.1%                |
| Without semantic     | 0.8143      | 0.9524 | 0.889  | 92.9%             | 85.7%                |
| Without budget fit   | 0.5143      | 0.8661 | 0.6225 | 57.1%             | 69.0%                |
| Without group fit    | 0.6429      | 0.9524 | 0.7258 | 71.4%             | 85.7%                |
| Without distance     | 0.7         | 0.9524 | 0.7979 | 0.0%              | 85.7%                |
| Without season fit   | 0.6         | 0.881  | 0.6901 | 21.4%             | 85.7%                |
| Without popularity   | 0.5714      | 0.8333 | 0.6348 | 85.7%             | 85.7%                |
| Without duration fit | 0.7         | 0.9464 | 0.7935 | 35.7%             | 85.7%                |
