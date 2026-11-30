# TravelMind — Instructions for Human Evaluators

Thank you for helping evaluate the TravelMind destination search and recommendation engine! Your ground-truth judgments are critical for evaluating retrieval accuracy in our academic course project.

---

## 1. What You Are Labeling

You have been given `labels.csv` containing candidate pairs:
- **`query`**: What the user searched for (e.g. an exact city `"Goa"`, a vibe `"quiet spiritual retreat"`, or a budget trip `"budget ₹1500 per day in December with friends"`).
- **`destination_id`**: An Indian travel destination retrieved by the search system.
- **`relevant`**: Currently blank. **Fill this with `1` or `0`.**
- **`labeled_by`**: Currently blank. **Enter your name or identifier.**

The order of candidates has been randomized and system scores/ranks have been omitted so that you can evaluate each pair without bias.

---

## 2. Judgment Criteria: What 1 and 0 Mean

Ask yourself: **"If a traveler typed this query, would this destination be a satisfying, sensible recommendation?"**

- **Mark `1` (Relevant)**:
  - The destination genuinely satisfies the core intent of the query.
  - *Exact query* (e.g., `"Hampi"`): The destination is Hampi itself or directly part of the Hampi heritage complex.
  - *Vague query* (e.g., `"chilly hill station"`): The destination is widely recognized as a hill station with cold climate (e.g., Manali, Ooty, Munnar).
  - *Constrained query* (e.g., `"beach vacation in November under ₹2000"`): The destination has beaches, is suitable to visit in November, and matches a reasonable budget tier.

- **Mark `0` (Irrelevant)**:
  - The destination does not fit the query intent (e.g., recommending a desert for a beach query, or an expensive luxury resort for a backpacker budget).
  - Minor or accidental keyword overlap that is not a meaningful match (e.g., a query about temples returning a wildlife sanctuary that happens to have a small shrine nearby).
  - If you are unsure or the connection is too weak, default to `0`.

---

## 3. Ground Rules

1. **Independent Evaluation**: Do **NOT** discuss queries or answers with teammates before submitting. We compute inter-annotator agreement (Cohen's Kappa $\kappa$), which requires completely independent judgments.
2. **Every Row Must Be Labeled**: Do not leave any row in the `relevant` column blank. Only `0` or `1` are accepted.
3. **Save Your File**:
   - Save your completed file as `labels_<your_name>.csv` (e.g., `labels_rahul.csv`, `labels_priya.csv`).
   - Send your file back to the repository owner.

---

## 4. What Happens Next?

Once two annotators submit their files:
1. `merge_labels.py` computes raw agreement % and Cohen's Kappa.
2. Rows where both annotators agreed are automatically kept.
3. Any disagreements are extracted to `labels_disagreements.csv` for third-party adjudication.
4. The final merged dataset is evaluated by running:
   ```bash
   python backend/ml_eval/run_all.py --labels backend/ml_eval/labels_human_merged.csv
   ```

