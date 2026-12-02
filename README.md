# Credit Card Fraud Prediction — Kaggle Playground Series S6E11

**Public leaderboard: rank 1,059 of 3,769 teams (top 29%) · best public ROC AUC 0.95244 · best private ROC AUC 0.94924**

- Competition: [Kaggle Playground Series S6E11 — Predicting Credit Card Fraud](https://www.kaggle.com/competitions/playground-series-s6e11)
- Kaggle profile: [kaggle.com/avinash069](https://www.kaggle.com/avinash069)

A binary classification project: predict the probability that a card transaction is fraudulent, scored by ROC AUC on 300,000 unseen transactions. The work went from 0.9495 on my first submission to 0.9524 on the public leaderboard through target-encoded features, very shallow gradient-boosted trees, logistic-regression "GLM-boost" models and nested-CV stacking of 100+ models.

## The problem

| | |
|---|---|
| Task | Predict `is_fraud` (probability) for each transaction |
| Metric | Area under the ROC curve (AUC) |
| Data | 699,960 training rows, 299,984 test rows, 24 features (amounts, velocity, merchant risk, device, auth method, flags) |
| Class balance | 1.67% fraud |
| Source | Synthetic data generated from the public *Credit Card Fraud Detection 2026* dataset (20,000 rows) |

## Results

| Stage | What changed | CV AUC | Public LB |
|---|---|---|---|
| v1 | LightGBM / XGBoost / CatBoost + frequency features, 5-fold CV | 0.9479 | — |
| v2 | Digit features + in-fold target encoding of exact numeric values, 10 folds | 0.9497 | 0.94947 |
| v3 | 96 target-encoded "keys" (values, digit-trie, GPT-2 tokens), encoding-seed bags, full-data refit, joint GLM | 0.9516 (blend) | — |
| v4 | GLM-boost trees and residual MLPs started from a logistic regression's logit | 0.9511 (single model) | — |
| Pool | Nested-CV stacking of own models + public out-of-fold prediction banks (same folds) | 0.9522 | **0.95244** |

Final ranking uses the private leaderboard (the other 80% of test rows); the best private score was 0.94924.

## Techniques

- **Validation first.** Stratified 5-fold CV with a fixed seed throughout, so every model's out-of-fold predictions line up and can be stacked; blend methods are chosen by *nested* CV (weights fitted on 4 folds, scored on the 5th).
- **Target encoding inside each fold.** Fraud rate per exact value, digit prefix and GPT-2 token of each number, computed with an inner split so a row never sees its own label (fast `np.bincount` implementation).
- **Very shallow trees.** Depth-2 XGBoost and 4-leaf LightGBM beat deeper models, because the label is close to an additive (logistic) function of the features.
- **GLM-boost.** Fit a logistic regression first, then let trees or a small PyTorch MLP learn only the residual (`init_score` / `base_margin`).
- **Bagging and refits.** Several encoding/model seeds averaged per model; test predictions from a full-data refit.
- **Stacking.** Rank-normalised members combined by hill climbing, L2 logistic stacking on logits, and their mix; duplicates and weak members dropped automatically.
- **Experiment discipline.** Every idea ran as an A/B test on the same folds and was kept only if CV improved; GPU training (RTX 3070 Ti) for XGBoost, CatBoost and the MLPs.

## What I learned

- **Know the ceiling.** Even the original data is only ~0.943 AUC predictable, so the leaderboard tops out near 0.953. Effort is better spent on small, verified gains than on chasing an impossible target.
- **Synthetic data leaves fingerprints.** The biggest single gain (+0.001) came from encoding exact values and digits, not from model tuning.
- **Simple models can win.** A logistic regression on good encodings scored 0.950; trees mainly add the residual interactions.
- **Diversity beats more of the same.** After a point, extra tree variants added nothing; a different model family (a GPT-2 text classifier) was what still moved the stack.
- **Trust CV over the public board.** The public leaderboard covers 20% of the test set and is noisy (±0.0003); several leaderboard-tuned blends did not hold up privately.

## Problems faced

| Problem | Fix |
|---|---|
| Public leaderboard far above my first CV estimate | Measured the CV-to-LB relation instead of assuming it; CV tracked the LB closely |
| Ideas that look good but leak or overfit (pair encodings, adding the original rows, pseudo-labels) | Kept every change behind a same-fold CV check; dropped the ones that did not hold |
| 16 GB RAM vs. ~1M rows × 96 encoded columns | Trained all models of one encoding seed fold by fold; no full encoding cache |
| Stacking 200+ prediction files from different sources | Automatic fold check, ID alignment, duplicate removal (rank corr ≥ 0.99995) and a fast histogram AUC for hill climbing |
| Long GPU runs interrupted | Every member saved to disk on completion; reruns skip finished work |

## Repository layout

```
src/
  s6e11_fraud.py        v1: GBDT ensemble, automatic feature ablation, hill-climb/stack blend
  s6e11_fraud_v2.py     v2: digit features + in-fold value target encoding, 10 folds
  s6e11_v3.py           v3: 96-key target encoding, seed bags, full refit, joint sparse GLM, nested blend
  s6e11_v4_glmboost.py  v4: GLM-boost LightGBM/XGBoost and residual MLP (reuses v3 data code)
  pool_blend.py         pools own + public OOF/test predictions and picks the blend by nested CV
  gpt_tf.py             GPT-2 target-first text classifier (experimental)
notebooks/              v1 and v2 as Kaggle notebooks
experiments/            quick A/B experiments (shallow trees, digit features, value target encoding)
```

## How to run

1. Download the competition data (`kaggle competitions download -c playground-series-s6e11`) into `data/comp/` and the original dataset (`uditjain13/credit-card-fraud-detection-2026`) into `inputs/orig/`.
2. `pip install -r requirements.txt`
3. Run a version, for example:
   ```
   COMP_DIR=data/comp INPUT_DIR=inputs OUT_DIR=work_v3 python src/s6e11_v3.py
   ```
   `QUICK=1` runs a 60k-row smoke test first.

Data and prediction files are not included (competition rules and size).

## Credits

Ideas built on public Kaggle work for this competition, re-implemented here: digit-trie and GPT-2 token target encoding, GLM-boost (megayak, goodpjw2008, lazyyeou, Nilanjan_Saha123) and the target-first GPT-2 classifier (Chris Deotte, S6E10; Masaya Kawamata). Public out-of-fold banks used in the final stack are credited to their authors on Kaggle.
