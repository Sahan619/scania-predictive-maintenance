# Member 3: Classical Model Evaluation Report

## Summary

The five classical models were evaluated on the 48,000-record development split. **Logistic Regression had the highest pooled out-of-fold Average Precision (0.7272) among the tested configurations.** The highest recall (0.8850) was shared by Logistic Regression and Gaussian Naive Bayes; K-Nearest Neighbors had the highest F1-score (0.6186). These rankings reflect different metrics and do not alone determine the operationally preferred model.

## Model configurations

- Logistic Regression: class_weight='balanced', max_iter=2000; scaled features.
- KNN: n_neighbors=5; scaled features.
- Gaussian Naive Bayes: scikit-learn defaults; scaled features.
- Decision Tree: class_weight='balanced', max_depth=12, min_samples_leaf=2.
- Random Forest: 300 trees, max_depth=12, min_samples_leaf=2, class_weight='balanced_subsample'.

All models use the shared preprocessing pipeline: median imputation and constant-feature removal. Scaling is enabled for Logistic Regression, KNN, and Gaussian Naive Bayes. Preprocessing is fitted inside each CV training fold. SMOTE and missingness indicators are disabled; class weights are applied to Logistic Regression, Decision Tree, and Random Forest. Thresholded metrics use 0.5.

## Methodology

- Used the official UCI APS training set and shared stratified 80/20 split (`random_state=42`). Only development data was used; holdout and official test data were excluded.
- Evaluated models with shuffled five-fold stratified CV (`random_state=42`) and pooled out-of-fold predictions.
- Reported precision, recall, F1, ROC-AUC, and Average Precision. Average Precision summarizes the precision-recall curve; it is not trapezoidal PR-AUC.
- Learning curves use three-fold stratified CV and five training sizes (20% to 100%), scored with Average Precision. This separate diagnostic uses development data only.

## Pooled out-of-fold results

| Model | Precision | Recall | F1 | ROC-AUC | Average Precision | TN | FP | FN | TP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression | 0.3909 | 0.8850 | 0.5423 | 0.9531 | 0.7272 | 46097 | 1103 | 92 | 708 |
| Random Forest | 0.4686 | 0.8287 | 0.5986 | 0.9790 | 0.6751 | 46448 | 752 | 137 | 663 |
| K-Nearest Neighbors | 0.8012 | 0.5038 | 0.6186 | 0.9038 | 0.6398 | 47100 | 100 | 397 | 403 |
| Decision Tree | 0.3567 | 0.8263 | 0.4983 | 0.8786 | 0.4898 | 46008 | 1192 | 139 | 661 |
| Gaussian Naive Bayes | 0.2995 | 0.8850 | 0.4475 | 0.9586 | 0.2957 | 45544 | 1656 | 92 | 708 |

## Cross-validation results (mean and standard deviation)

| Model | Precision mean | Precision SD | Recall mean | Recall SD | F1 mean | F1 SD | ROC-AUC mean | ROC-AUC SD | AP mean | AP SD |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression | 0.3921 | 0.0217 | 0.8850 | 0.0163 | 0.5430 | 0.0200 | 0.9533 | 0.0165 | 0.7293 | 0.0206 |
| Random Forest | 0.4696 | 0.0309 | 0.8287 | 0.0260 | 0.5993 | 0.0303 | 0.9803 | 0.0066 | 0.6803 | 0.0379 |
| K-Nearest Neighbors | 0.8018 | 0.0290 | 0.5037 | 0.0267 | 0.6183 | 0.0229 | 0.9038 | 0.0056 | 0.6402 | 0.0140 |
| Decision Tree | 0.3592 | 0.0293 | 0.8262 | 0.0223 | 0.4998 | 0.0253 | 0.8741 | 0.0491 | 0.4654 | 0.0755 |
| Gaussian Naive Bayes | 0.3014 | 0.0288 | 0.8850 | 0.0288 | 0.4491 | 0.0331 | 0.9584 | 0.0053 | 0.2977 | 0.0284 |

## Learning-curve summary

| Model | Final training AP | Final validation AP | Final AP gap | Validation AP change (first to last) |
| --- | --- | --- | --- | --- |
| Logistic Regression | 0.8172 | 0.7284 | 0.0889 | 0.2025 |
| Random Forest | 0.9001 | 0.6617 | 0.2384 | 0.1299 |
| K-Nearest Neighbors | 0.8391 | 0.6335 | 0.2055 | 0.1426 |
| Decision Tree | 0.6529 | 0.4367 | 0.2162 | 0.1748 |
| Gaussian Naive Bayes | 0.3012 | 0.2973 | 0.0039 | 0.0290 |

A large final training-validation gap can indicate overfitting; low, close scores can suggest underfitting; validation performance that continues to rise with sample size suggests additional data may help. Interpret these patterns alongside the plotted curves and fold variability.

At the largest training size, the three largest training-validation AP gaps were for Random Forest, Decision Tree, K-Nearest Neighbors. This suggests those configurations have a larger generalization gap in these curves. Gaussian Naive Bayes had the lowest final validation AP (0.2973); consider its low validation performance alongside its small gap when discussing possible underfitting. Validation AP increased from the first to last training size for all five configurations, though the size of that increase varied.

## Limitations

- Tree-model settings are documented baseline configurations, not the result of exhaustive hyperparameter tuning.
- No probability-threshold tuning was performed. The threshold suited to maintenance operations depends on the costs of missed failures and false alarms.
- These are development cross-validation estimates, not official test-set results.

## Output files

- `results/member3_model_comparison.csv`: pooled OOF scores and CV mean/standard deviation.
- `results/member3_cv_results.csv`: fold-level results and summaries.
- `results/member3_confusion_matrices.png`: pooled OOF confusion matrices.
- `results/member3_learning_curve_results.csv`: training and validation AP by model and sample size.
- `results/member3_learning_curves.png`: learning-curve plots for all five models.
- `results/Member3_Model_Evaluation_Report.md`: this report.
