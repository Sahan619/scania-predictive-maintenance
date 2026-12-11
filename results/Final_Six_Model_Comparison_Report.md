# Final Six-Model Performance Comparison

## 1. Introduction

This report compares six supervised machine learning models for
predictive maintenance of Scania truck air pressure systems.

The models evaluated are:
1. Logistic Regression
2. Random Forest
3. K-Nearest Neighbors
4. Decision Tree
5. Gaussian Naive Bayes
6. XGBoost

## 2. Evaluation Methodology

The comparison uses saved five-fold stratified cross-validation
mean metrics and standard deviations.

Evaluation metrics:
- Precision
- Recall
- F1-score
- ROC-AUC
- Average Precision

The XGBoost result represents the baseline configuration.

## 3. Overall Results

| Model | Precision | Recall | F1 | ROC-AUC | Average Precision | Precision SD | Recall SD | F1 SD | ROC-AUC SD | AP SD |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| XGBoost | 0.7537 | 0.8287 | 0.7893 | 0.9887 | 0.8796 | 0.0223 | 0.0210 | 0.0187 | 0.0042 | 0.0120 |
| Logistic Regression | 0.3921 | 0.8850 | 0.5430 | 0.9533 | 0.7293 | 0.0217 | 0.0163 | 0.0200 | 0.0165 | 0.0206 |
| Random Forest | 0.4696 | 0.8287 | 0.5993 | 0.9803 | 0.6803 | 0.0309 | 0.0260 | 0.0303 | 0.0066 | 0.0379 |
| K-Nearest Neighbors | 0.8018 | 0.5037 | 0.6183 | 0.9038 | 0.6402 | 0.0290 | 0.0267 | 0.0229 | 0.0056 | 0.0140 |
| Decision Tree | 0.3592 | 0.8263 | 0.4998 | 0.8741 | 0.4654 | 0.0293 | 0.0223 | 0.0253 | 0.0491 | 0.0755 |
| Gaussian Naive Bayes | 0.3014 | 0.8850 | 0.4491 | 0.9584 | 0.2977 | 0.0288 | 0.0288 | 0.0331 | 0.0053 | 0.0284 |

## 4. Key Findings

- Highest F1-score: XGBoost (0.7893)
- Highest Average Precision: XGBoost (0.8796)
- Highest ROC-AUC: XGBoost (0.9887)
- Highest Precision: K-Nearest Neighbors (0.8018)
- Highest Recall: Logistic Regression (0.8850)

## 5. Conclusion

Based on the saved cross-validation results, XGBoost demonstrates
the strongest overall performance in F1-score, ROC-AUC and
Average Precision among the six evaluated models.

However, model selection should also consider the operational
cost of false alarms and missed APS failures.

These results are cross-validation estimates, not official
test-set performance.

## 6. Limitations

- The comparison uses previously saved results.
- XGBoost represents the baseline configuration, not the
  tuned higher-learning-rate candidate.
- The official test dataset has not been evaluated here.
- No new model training was performed during this comparison.
