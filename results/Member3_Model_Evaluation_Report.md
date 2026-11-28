# Member 3: Classical Model Evaluation Report

## Summary

This report compares Logistic Regression, K-Nearest Neighbors (KNN), and Gaussian Naive Bayes using out-of-fold predictions on the development data. **Logistic Regression achieved the highest out-of-fold Average Precision (0.7272) among these three configurations.** This is a useful leading result for the imbalanced dataset, not proof that one model is best for every operational goal. Logistic Regression and Gaussian Naive Bayes tied for highest recall (0.8850), and K-Nearest Neighbors had the highest F1-score (0.6186).

## Model configurations

- Logistic Regression: StandardScaler; class_weight='balanced'; solver='lbfgs'; max_iter=2000; random_state=42.
- KNN: StandardScaler; n_neighbors=5; uniform voting (scikit-learn default).
- Gaussian Naive Bayes: StandardScaler; scikit-learn defaults (priors=None, var_smoothing=1e-9).

Every model used the shared `make_training_pipeline()` with median imputation, constant-feature removal, and StandardScaler. Missing-value indicators and SMOTE were disabled. The only classification threshold used for predicted labels was 0.5.

## Methodology

- Loaded the original 60,000-row Scania training CSV through `load_aps_csv()`. Labels are encoded as non-APS (`neg`) = 0 and APS failure (`pos`) = 1.
- Called `split_development_data()` for the agreed 80/20 stratified split (`random_state=42`). Only the 48,000 development records (47,200 non-APS and 800 APS failures) were used here.
- Ran 5-fold `StratifiedKFold` with `shuffle=True` and `random_state=42` on the original, unprocessed development features.
- Fitted preprocessing only within each training fold via the pipeline. Validation records were not resampled; the holdout and official test set were not used for model selection.
- Calculated precision, recall, F1-score, ROC-AUC and Average Precision from each fold, plus pooled out-of-fold metrics across all development records. ROC-AUC and Average Precision use probabilities; thresholded metrics use the 0.5 probability threshold.
- Average Precision is used as the PR-AUC summary. It is not the trapezoidal area under the precision-recall curve.

## Pooled out-of-fold results

| Model | Precision | Recall | F1 | ROC-AUC | Average Precision | TN | FP | FN | TP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression | 0.3909 | 0.8850 | 0.5423 | 0.9531 | 0.7272 | 46097 | 1103 | 92 | 708 |
| K-Nearest Neighbors | 0.8012 | 0.5038 | 0.6186 | 0.9038 | 0.6398 | 47100 | 100 | 397 | 403 |
| Gaussian Naive Bayes | 0.2995 | 0.8850 | 0.4475 | 0.9586 | 0.2957 | 45544 | 1656 | 92 | 708 |

The confusion counts are pooled out-of-fold counts, so each development record contributes exactly once. Positive class means an APS failure.

## Cross-validation results (mean and standard deviation across folds)

| Model | Precision mean | Precision SD | Recall mean | Recall SD | F1 mean | F1 SD | ROC-AUC mean | ROC-AUC SD | AP mean | AP SD |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression | 0.3921 | 0.0217 | 0.8850 | 0.0163 | 0.5430 | 0.0200 | 0.9533 | 0.0165 | 0.7293 | 0.0206 |
| K-Nearest Neighbors | 0.8018 | 0.0290 | 0.5037 | 0.0267 | 0.6183 | 0.0229 | 0.9038 | 0.0056 | 0.6402 | 0.0140 |
| Gaussian Naive Bayes | 0.3014 | 0.0288 | 0.8850 | 0.0288 | 0.4491 | 0.0331 | 0.9584 | 0.0053 | 0.2977 | 0.0284 |

The fold summary describes variation among the five validation folds. It can differ slightly from the pooled out-of-fold metrics because pooled metrics calculate scores across all predictions together.

## Findings and model comparison

- Highest Average Precision: **Logistic Regression** (0.7272); Average Precision is particularly informative for a rare positive class.
- Highest recall: **Logistic Regression and Gaussian Naive Bayes** (0.8850, tied), meaning these models found the largest share of APS failures at the chosen threshold.
- Highest F1-score: **K-Nearest Neighbors** (0.6186), balancing precision and recall at the chosen threshold.
- Precision and recall trade-offs matter: false alarms and missed failures have different consequences. The confusion matrices and probability-based metrics should be considered alongside a threshold-specific score.
- These results compare only the three Member 3 models and do not establish the team's final best model. Member 4 should add their model's results using the same development split, five-fold protocol, metrics, and threshold before making a team-wide comparison.

## Limitations

- Results are cross-validation estimates from development data, not a final score on the untouched official test set.
- Each model uses one specified configuration; there was no hyperparameter search or threshold tuning.
- The 0.5 threshold is a consistent comparison rule, but the operationally preferred threshold may differ depending on the relative costs of false alarms and missed failures.
- Class imbalance is substantial. Logistic Regression uses balanced class weights as requested, while KNN and Gaussian Naive Bayes use their standard defaults; no resampling was used.
- Gaussian Naive Bayes assumes conditional feature independence and Gaussian feature distributions. KNN relies on distances in a high-dimensional feature space. These assumptions can limit their performance.

## Handover for Member 4

Use this report's pooled out-of-fold metrics and confusion counts for the three classical baselines. For a fair final comparison, evaluate the other model with the same 48,000 development records, shuffled five-fold stratification (`random_state=42`), pipeline-contained preprocessing, 0.5 threshold, and the same five metrics. Keep holdout and official test data out of model selection. Then compare precision/recall trade-offs and Average Precision as well as F1; do not infer a single winner from accuracy alone.

## Output files

- `results/member3_model_comparison.csv`: pooled out-of-fold results and fold mean/standard deviation.
- `results/member3_cv_results.csv`: fold-level results, confusion counts, and fold summaries.
- `results/member3_confusion_matrices.png`: pooled out-of-fold confusion matrices.
- `results/Member3_Model_Evaluation_Report.md`: this report.
