# Supervised Model Comparison Experiment for TravelMind

This module evaluates standard supervised machine learning models trained on TravelMind's 8 ranking signals against the hand-crafted ranking baseline, TF-IDF lexical search, and neural sentence embeddings.

---

## ⚠️ Circularity Warning (Proxy Labels)
When running with `labels_proxy.csv`, relevance labels are computed via heuristic threshold rules on destination attributes (vibes, budget, season, group fit). Because these are the identical attributes underlying the 8 ranker signals:
- Results measure mathematical consistency with proxy rules, **not** real human preference.
- Classifiers with pointwise loss (Logistic Regression, Linear SVM) overfit to sharp threshold boundaries in proxy rules (e.g. `season_fit` and `group_fit`).
- True user evaluation requires human annotation (`labels.csv` or `labels_gpt.csv`).

---

## Models Evaluated

1. **Hand-Weighted (8-Signal) Baseline**:
   - Fixed weights: Vibe (27%), Semantic (22%), Budget (17%), Group (9%), Distance (8%), Season (7%), Popularity (7%), Duration (3%).
2. **Linear Regression (Ridge)**:
   - Pointwise continuous prediction of 0/1 relevance, tuned L2 regularisation `alpha`.
3. **Logistic Regression**:
   - Pointwise binary probability prediction, tuned regularisation `C`.
4. **Support Vector Machine (Linear Kernel)**:
   - Maximum-margin hyperplane in 8D feature space, tuned penalty `C`.
5. **Support Vector Machine (RBF Kernel)**:
   - Non-linear kernel mapping into infinite-dimensional RKHS, tuned `C` and `gamma`.
6. **Small Neural Network (MLP)**:
   - Multi-Layer Perceptron (1-2 hidden layers, e.g. 16 or 16-8), early stopping, tuned hidden layer sizes and L2 `alpha`.
7. **TF-IDF Only (Baseline)**:
   - Stage 1 candidate retrieval ranking.
8. **Embeddings Only (Baseline)**:
   - Dense cosine similarity with 384-d `all-MiniLM-L6-v2`.

---

## Exact Execution Commands

Run from repository root:

```powershell
# 1. Run model comparison on proxy labels
python backend/ml_eval/compare_models.py --labels backend/ml_eval/labels_proxy.csv --results-dir backend/ml_eval/results/models

# 2. Run on GPT labels (if available)
python backend/ml_eval/compare_models.py --labels backend/ml_eval/labels_gpt.csv --results-dir backend/ml_eval/results/models
```

---

## Output Files (in `backend/ml_eval/results/models/`)

- `model_comparison_<TAG>.csv` and `.md`: Paste-ready table reporting P@5, MRR, NDCG@5, Delta vs. Hand, and 95% bootstrap confidence intervals.
- `model_comparison_by_group_<TAG>.csv` and `.md`: Metric breakdown across query groups (exact, vague, constrained).
- `best_params_<TAG>.json`: Cross-validation scores and optimal hyperparameters selected via 5-Fold GroupKFold on training queries.
- `linear_logistic_weights_<TAG>.png`: Grouped bar chart comparing normalized learned weights with hand-set weights.
- `results_models_<TAG>.md`: Complete evaluation report and defense notes for academic examination.
