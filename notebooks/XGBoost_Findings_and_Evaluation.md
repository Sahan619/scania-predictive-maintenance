XGBoost Implementation and Evaluation – Member 4
1. Project Overview
This document records Member 4's contribution to the group project, Predictive Maintenance of Scania Truck Air Pressure Systems Using Supervised Machine Learning. It focuses on XGBoost implementation, cross-validation, baseline evaluation, hyperparameter experiments, and internal holdout evaluation.

The project uses the APS Failure at Scania Trucks dataset. The target variable is class: neg represents a non-APS-failure record and pos represents an APS-failure record.
2. Member 4 Responsibilities
Member 4 is responsible for:
- Implementing the XGBoost classifier.
- Reusing the shared data split and preprocessing pipeline.
- Handling class imbalance for XGBoost.
- Evaluating the baseline model using five-fold stratified cross-validation.
- Generating out-of-fold (OOF) predictions.
- Comparing hyperparameter configurations.
- Evaluating the selected candidate on the internal holdout dataset.
- Preparing XGBoost results for comparison with the other project models.
The other five models are Logistic Regression, K-Nearest Neighbors (KNN), Naive Bayes, Decision Tree, and Random Forest. XGBoost cannot be declared the overall best model until all six models have been compared.
3. Dataset Overview and Data Split
The original training dataset contains 60,000 records and 170 input features.
Dataset portion	Total records	Normal (neg)	APS failures (pos)
Original training data	60,000	59,000	1,000
Development data	48,000	47,200	800
Internal holdout data	12,000	11,800	200


The development and internal holdout datasets were created using a stratified 80:20 split with random_state=42. The development dataset was used for model development, cross-validation, and hyperparameter comparison. The separate internal holdout dataset was reserved for evaluation of the selected candidate.

The official test dataset was not used for the internal holdout evaluation described here.
4. Preprocessing Pipeline Integration
The XGBoost implementation reuses the shared preprocessing functions in src/preprocessing.py, developed by Member 2.

The shared pipeline includes median imputation, removal of constant features using VarianceThreshold, optional scaling, and optional SMOTE support. For the initial XGBoost experiment, scaling and missing-value indicators were disabled, and SMOTE was not applied.

The preprocessing pipeline was fitted within each training fold. Therefore, preprocessing parameters were learned from the training portion rather than the validation portion, helping prevent data leakage.
5. XGBoost Model Implementation
XGBoost (Extreme Gradient Boosting) is an ensemble learning method that builds decision trees sequentially. Each new tree contributes to improving the combined model's predictions.

The initial configuration was:
Parameter	Initial value
n_estimators	300
max_depth	6
learning_rate	0.05
subsample	0.8
colsample_bytree	0.8
objective	binary:logistic
eval_metric	logloss
random_state	42
n_jobs	-1


6. Handling Class Imbalance
The original training data contains 59,000 normal records and 1,000 APS-failure records. This is a substantial class imbalance.

XGBoost's scale_pos_weight parameter was used to give greater relative importance to the positive class during training. It was calculated from the negative-to-positive ratio in the relevant training fold:

scale_pos_weight = number of negative training examples / number of positive training examples

For the stratified development folds in these experiments, this ratio was 59. The value was calculated using each fold's training portion. This weighting does not create additional failure records. SMOTE was not used in the initial XGBoost experiments.
7. Five-Fold Stratified Cross-Validation
The baseline model was evaluated using five-fold stratified cross-validation on the 48,000-record development dataset. The data was divided into five approximately equal folds. Each run used four folds for training and the remaining fold for validation. The validation fold changed across the five runs.

Each record was used for validation once and for training in the other four runs. Stratification maintained approximately the same class proportions in each fold, which is important because APS failures are the minority class.
8. Baseline Model Evaluation
The recorded mean fold-level cross-validation results were:
Metric	Mean across five folds
Precision	75.37%
Recall	82.88%
F1-score	78.93%
ROC-AUC	98.87%
Average Precision	87.96%


8.1 Out-of-Fold Predictions
Out-of-fold predictions were generated for all 48,000 development records. Each record's OOF prediction came from a model that had not been trained on that record.

The pooled OOF confusion matrix was:
Actual / Predicted	Predicted normal	Predicted APS failure
Actual normal	46,983 (TN)	217 (FP)
Actual APS failure	137 (FN)	663 (TP)


The pooled OOF metrics were:
Metric	Pooled OOF result
Precision	75.34%
Recall	82.88%
F1-score	78.93%
ROC-AUC	98.84%
Average Precision	87.83%


Aggregation note: Mean fold-level ROC-AUC (98.87%) and pooled OOF ROC-AUC (98.84%) are different calculations. Similarly, mean fold Average Precision (87.96%) and pooled OOF Average Precision (87.83%) should not be treated as interchangeable.
8.2 Interpretation of Baseline Recall
The pooled OOF confusion matrix shows that the model correctly detected 663 of the 800 actual APS failures and missed 137.

Recall = TP / (TP + FN) = 663 / (663 + 137) = 82.88%

Recall measures the proportion of actual APS failures detected by the model. It is important for predictive maintenance because missed failures may lead to unexpected vehicle breakdowns. The baseline recall was a promising initial result, but the 137 missed failures showed that there was room to investigate other model settings.
9. Hyperparameter Tuning
Four configurations were compared using the same five-fold development splits.
Configuration	Mean Average Precision	Mean F1-score	Mean Recall
Baseline	87.96%	78.93%	82.88%
Shallow trees	86.22%	69.92%	89.50%
More trees	87.53%	76.31%	84.63%
Higher learning rate	88.54%	81.35%	81.25%


The configurations were:
- Baseline: 300 estimators, maximum depth 6, learning rate 0.05.
- Shallow trees: 300 estimators, maximum depth 4, learning rate 0.05.
- More trees: 500 estimators, maximum depth 4, learning rate 0.05.
- Higher learning rate: 300 estimators, maximum depth 6, learning rate 0.10.
The shallow-tree configuration achieved the highest mean recall (89.50%). The higher-learning-rate configuration achieved the highest mean Average Precision (88.54%) and mean F1-score (81.35%).
10. Selection of the Leading XGBoost Configuration
The higher-learning-rate configuration was selected as the leading candidate for internal holdout evaluation because it achieved the highest mean Average Precision and mean F1-score among the four tested configurations.
Parameter	Selected value
n_estimators	300
max_depth	6
learning_rate	0.10
subsample	0.8
colsample_bytree	0.8
scale_pos_weight	59


This selection reflects the chosen balance of metrics. It does not mean that this configuration had the highest recall; the shallow-tree configuration had higher mean recall.
11. Internal Holdout Evaluation
The selected candidate was trained using all 48,000 development records and evaluated on the separate 12,000-record internal holdout dataset.
Metric	Internal holdout result
Precision	80.66%
Recall	85.50%
F1-score	83.01%
ROC-AUC	99.40%
Average Precision	91.16%


At the classification threshold of 0.5, the model correctly detected 171 of the 200 actual APS failures and missed 29. These are internal holdout results, not results from the official test dataset.
12. Performance Interpretation
The five-fold cross-validation results were used to evaluate the baseline and compare parameter configurations on the development data. The separate internal holdout dataset was used to evaluate the selected candidate after tuning.

On the internal holdout dataset, the selected candidate achieved 85.50% recall, detecting 171 of 200 actual failures at the 0.5 threshold. It still missed 29 failures, so the result should be considered alongside precision, F1-score, and the project's maintenance objective.
13. Limitations and Future Work
- Compare XGBoost with the other five project models using consistent data splits and evaluation criteria.
- Consider the maintenance objective when interpreting the trade-off between recall, precision, and false alarms.
- Complete the overall model comparison before selecting the final project model.
- Perform the planned final evaluation using the official test dataset according to the team's evaluation procedure.
The results in this document do not establish XGBoost as the overall winning model.
14. Conclusion
Member 4 implemented an XGBoost classifier using the team's shared data split and preprocessing pipeline. Class imbalance was addressed using fold-specific scale_pos_weight, and the baseline model was evaluated through five-fold stratified cross-validation with pooled out-of-fold predictions.

Four parameter configurations were compared. The higher-learning-rate configuration was selected as the leading candidate based on its mean Average Precision and mean F1-score. It was then evaluated on the separate internal holdout dataset, where it achieved 85.50% recall and an 83.01% F1-score.

The XGBoost results form one part of the project's overall model evaluation. A final model decision requires a consistent comparison with Logistic Regression, KNN, Naive Bayes, Decision Tree, and Random Forest, followed by the planned official test evaluation.