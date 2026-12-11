# Predictive Maintenance of Scania Truck Air Pressure Systems

### EC5203 – Machine Learning | Team AirBrake

A supervised machine learning project focused on predicting Air Pressure System (APS) failures in Scania trucks using vehicle sensor data.

## 1. Project Overview

Unexpected failures in heavy vehicles can cause operational delays, maintenance costs and safety concerns.

This project develops machine learning models to identify potential APS failures using historical truck sensor measurements.

The main objective is to compare different supervised learning algorithms and identify a model that can effectively detect APS failures, particularly given the highly imbalanced nature of the dataset.

## 2. Dataset

**Dataset:** APS Failure at Scania Trucks  
**Source:** UCI Machine Learning Repository

| Description | Value |
|---|---:|
| Training records | 60,000 |
| Official test records | 16,000 |
| Sensor features | 170 |
| Training normal records | 59,000 |
| Training failure records | 1,000 |
| Official test normal records | 15,625 |
| Official test failure records | 375 |

The dataset contains anonymized sensor measurements and a binary target:

- `neg` – Non-APS failure
- `pos` – APS failure

The dataset contains missing values and a highly imbalanced class distribution.

**Note:** The original dataset files are not included in this Git repository. Download the dataset from the UCI Machine Learning Repository and place the CSV files inside the `Data/` directory.

Required filenames:

- `aps_failure_training_set.csv`
- `aps_failure_test_set.csv`

## 3. Machine Learning Models

Six supervised learning algorithms were evaluated:

1. Logistic Regression
2. Random Forest
3. K-Nearest Neighbors (KNN)
4. Decision Tree
5. Gaussian Naive Bayes
6. XGBoost

XGBoost was further investigated through hyperparameter comparison and final official test evaluation.

## 4. Data Preprocessing

The project uses a shared preprocessing pipeline with the following techniques:

- Missing-value handling using median imputation.
- Removal of constant features using Variance Threshold.
- Feature scaling where required.
- Class imbalance handling through class weighting and SMOTE experiments.
- Stratified data splitting and cross-validation.

Preprocessing is performed within the training pipeline to reduce data leakage during model evaluation.

## 5. Model Evaluation Methodology

The models were evaluated using five-fold stratified cross-validation.

The following evaluation metrics were considered:

- Precision
- Recall
- F1-score
- ROC-AUC
- Average Precision (AP)

Average Precision is particularly important because APS failures represent a small proportion of the dataset.

The project also considers the consequences of false positives and false negatives when evaluating predictive performance.

## 6. Six-Model Cross-Validation Results

The following table presents the mean five-fold cross-validation results.

| Model | Precision | Recall | F1-score | ROC-AUC | Average Precision |
|---|---:|---:|---:|---:|---:|
| XGBoost (Baseline) | 75.37% | 82.88% | 78.93% | 98.87% | 87.96% |
| Logistic Regression | 39.21% | 88.50% | 54.30% | 95.33% | 72.93% |
| Random Forest | 46.96% | 82.88% | 59.93% | 98.03% | 68.03% |
| KNN | 80.18% | 50.38% | 61.83% | 90.38% | 64.02% |
| Decision Tree | 35.92% | 82.63% | 49.98% | 87.41% | 46.54% |
| Gaussian Naive Bayes | 30.14% | 88.50% | 44.91% | 95.84% | 29.77% |

### Key Findings

- Baseline XGBoost achieved the highest F1-score, ROC-AUC and Average Precision.
- KNN achieved the highest precision but had comparatively low recall.
- Logistic Regression and Gaussian Naive Bayes achieved the highest recall.
- XGBoost demonstrated the strongest overall balance among the evaluated models.

## 7. XGBoost Hyperparameter Tuning

Four configurations were compared using the same five-fold stratified cross-validation strategy.

The selected configuration was **Higher Learning Rate**.

| Parameter | Selected value |
|---|---:|
| Number of estimators | 300 |
| Maximum depth | 6 |
| Learning rate | 0.10 |
| Subsample | 0.8 |
| Column sample by tree | 0.8 |
| Class weighting | `scale_pos_weight` |

The selected configuration achieved:

- Mean Average Precision: 88.54%
- Mean F1-score: 81.35%

## 8. Official Test Dataset Evaluation

The selected tuned XGBoost configuration was trained using the complete original training dataset and evaluated on the separate official test dataset.

### Official Test Results

| Metric | Score |
|---|---:|
| Precision | 89.33% |
| Recall | 84.80% |
| F1-score | 87.00% |
| ROC-AUC | 99.49% |
| Average Precision | 92.97% |

### Confusion Matrix

| Actual / Predicted | Non-APS | APS Failure |
|---|---:|---:|
| Non-APS | 15,587 | 38 |
| APS Failure | 57 | 318 |

The tuned XGBoost model correctly identified 318 of the 375 APS failure cases in the official test dataset.

It produced 38 false positives and missed 57 actual APS failures.

**Important:** The six-model comparison uses cross-validation results, whereas the official test results are reported separately for the tuned XGBoost model.

## 9. Project Structure

```text
scania-predictive-maintenance/
│
├── Data/
│   ├── aps_failure_training_set.csv
│   └── aps_failure_test_set.csv
│
├── notebooks/
│   ├── 01_data_analysis.ipynb
│   ├── 02_preprocessing_imbalance.ipynb
│   ├── 03_classical_models.ipynb
│   ├── 04_xgboost_evaluation.ipynb
│   ├── 05_final_model_comparison.ipynb
│   ├── EDA_Findings_and_Handover.md
│   ├── Preprocessing_Findings.md
│   └── XGBoost_Findings_and_Evaluation.md
│
├── src/
│   ├── preprocessing.py
│   └── evaluate_classical_models.py
│
├── results/
│   ├── final_six_model_comparison.csv
│   ├── Final_Six_Model_Comparison_Report.md
│   ├── member3_model_comparison.csv
│   ├── xgboost_cv_results.csv
│   ├── xgboost_cv_summary.csv
│   ├── xgboost_tuning_results.csv
│   ├── xgboost_holdout_results.csv
│   ├── xgboost_official_test_results.csv
│   └── xgboost_official_test_confusion_matrix.csv
│
└── README.md
```

## 10. Technologies Used

- Python 3.13
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- Imbalanced-learn
- Jupyter Notebook
- Git and GitHub

## 11. Installation and Execution

### Step 1 – Clone the repository

```bash
git clone https://github.com/Sahan619/scania-predictive-maintenance.git
cd scania-predictive-maintenance
```

### Step 2 – Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Step 3 – Install dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost imbalanced-learn jupyter
```

### Step 4 – Add the dataset

Place the original training and official test CSV files inside the `Data/` directory.

### Step 5 – Run the notebooks

Execute the notebooks in the following order:

1. `01_data_analysis.ipynb`
2. `02_preprocessing_imbalance.ipynb`
3. `03_classical_models.ipynb`
4. `04_xgboost_evaluation.ipynb`
5. `05_final_model_comparison.ipynb`

Run the notebooks in order because later notebooks use the shared preprocessing module and previously generated results.

## 12. Conclusion

This project demonstrates the application of supervised machine learning techniques to predictive maintenance using Scania truck sensor data.

Six machine learning models were evaluated, and XGBoost demonstrated the strongest overall performance in the cross-validation comparison.

After hyperparameter tuning, the selected XGBoost model achieved an F1-score of approximately 87.00% and an Average Precision of 92.97% on the official test dataset.

The findings demonstrate the potential of machine learning for identifying APS failures and supporting predictive maintenance strategies.

## 13. Team

**Team AirBrake**

EC5203 – Machine Learning  
Faculty of Engineering  
University of Ruhuna

---

*Academic project developed for the EC5203 Machine Learning module.*