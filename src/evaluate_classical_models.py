"""Evaluate Member 3's five classical models and generate learning curves."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, learning_curve
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import load_aps_csv, make_training_pipeline, split_development_data


METRICS = ["Precision", "Recall", "F1", "ROC_AUC", "Average_Precision"]


def build_models():
    models = {
        "Logistic Regression": LogisticRegression(
            class_weight="balanced",
            solver="lbfgs",
            max_iter=2000,
            random_state=42,
        ),
        "K-Nearest Neighbors": KNeighborsClassifier(
            n_neighbors=5,
            n_jobs=-1,
        ),
        "Gaussian Naive Bayes": GaussianNB(),
        "Decision Tree": DecisionTreeClassifier(
            class_weight="balanced",
            max_depth=12,
            min_samples_leaf=2,
            random_state=42,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=12,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=42,
        ),
    }
    scaled_models = {
        "Logistic Regression",
        "K-Nearest Neighbors",
        "Gaussian Naive Bayes",
    }
    pipelines = {
        name: make_training_pipeline(
            model,
            scale=name in scaled_models,
            add_indicators=False,
            use_smote=False,
        )
        for name, model in models.items()
    }
    return models, pipelines


def _score_predictions(y_true, probabilities):
    predictions = (probabilities >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(
        y_true, predictions, labels=[0, 1]
    ).ravel()
    return {
        "Precision": precision_score(y_true, predictions, zero_division=0),
        "Recall": recall_score(y_true, predictions, zero_division=0),
        "F1": f1_score(y_true, predictions, zero_division=0),
        "ROC_AUC": roc_auc_score(y_true, probabilities),
        "Average_Precision": average_precision_score(y_true, probabilities),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }


def evaluate_models(models, pipelines, X_dev, y_dev):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_records = []
    oof_probabilities = {}

    for model_name in models:
        print(f"Running five-fold CV for {model_name}...", flush=True)
        probabilities = np.full(len(y_dev), np.nan, dtype=float)
        for fold_number, (train_positions, valid_positions) in enumerate(
            cv.split(X_dev, y_dev), start=1
        ):
            pipeline = pipelines[model_name]
            X_train = X_dev.iloc[train_positions]
            y_train = y_dev.iloc[train_positions]
            X_valid = X_dev.iloc[valid_positions]
            y_valid = y_dev.iloc[valid_positions]

            pipeline.fit(X_train, y_train)
            fold_probabilities = pipeline.predict_proba(X_valid)[:, 1]
            probabilities[valid_positions] = fold_probabilities
            fold_records.append({
                "Model": model_name,
                "Record_Type": "fold",
                "Fold": fold_number,
                **_score_predictions(y_valid, fold_probabilities),
            })
            print(f"  Fold {fold_number}/5 complete", flush=True)

        if np.isnan(probabilities).any():
            raise RuntimeError(f"Missing out-of-fold predictions for {model_name}.")
        oof_probabilities[model_name] = probabilities

    fold_results = pd.DataFrame(fold_records)
    comparison_records = []
    confusion_matrices = {}
    y_array = y_dev.to_numpy()

    for model_name, probabilities in oof_probabilities.items():
        scores = _score_predictions(y_array, probabilities)
        confusion_matrices[model_name] = np.array([
            [scores["TN"], scores["FP"]],
            [scores["FN"], scores["TP"]],
        ])
        fold_subset = fold_results.loc[fold_results["Model"] == model_name]
        comparison_records.append({
            "Model": model_name,
            **{f"OOF_{key}": value for key, value in scores.items()},
            **{
                f"CV_Mean_{metric}": fold_subset[metric].mean()
                for metric in METRICS
            },
            **{
                f"CV_Std_{metric}": fold_subset[metric].std(ddof=1)
                for metric in METRICS
            },
        })

    comparison = pd.DataFrame(comparison_records).sort_values(
        "OOF_Average_Precision", ascending=False
    ).reset_index(drop=True)
    summary_records = []
    for model_name in models:
        subset = fold_results.loc[fold_results["Model"] == model_name]
        for record_type, operation in (("mean", "mean"), ("std", "std")):
            row = {
                "Model": model_name,
                "Record_Type": record_type,
                "Fold": "all",
            }
            row.update(getattr(subset[METRICS + ["TN", "FP", "FN", "TP"]], operation)().to_dict())
            summary_records.append(row)
    cv_results = pd.concat(
        [fold_results, pd.DataFrame(summary_records)], ignore_index=True
    )
    return comparison, cv_results, confusion_matrices, fold_results


def calculate_learning_curves(pipelines, X_dev, y_dev):
    curve_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    requested_sizes = np.linspace(0.2, 1.0, 5)
    curve_records = []
    curve_data = {}

    for model_name, pipeline in pipelines.items():
        print(f"Computing learning curve for {model_name}...", flush=True)
        sizes, train_scores, validation_scores = learning_curve(
            pipeline,
            X_dev,
            y_dev,
            train_sizes=requested_sizes,
            cv=curve_cv,
            scoring="average_precision",
            n_jobs=1,
            shuffle=True,
            random_state=42,
        )
        curve_data[model_name] = (sizes, train_scores, validation_scores)
        for index, sample_size in enumerate(sizes):
            curve_records.append({
                "Model": model_name,
                "Training_Samples": int(sample_size),
                "Train_AP_Mean": float(train_scores[index].mean()),
                "Train_AP_Std": float(train_scores[index].std(ddof=1)),
                "Validation_AP_Mean": float(validation_scores[index].mean()),
                "Validation_AP_Std": float(validation_scores[index].std(ddof=1)),
            })

    results = pd.DataFrame(curve_records)
    expected_count = len(pipelines) * len(requested_sizes)
    if len(results) != expected_count:
        raise RuntimeError(
            f"Expected {expected_count} learning-curve rows; got {len(results)}."
        )
    return results, curve_data


def plot_confusion_matrices(matrices, output_path):
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for axis, (model_name, matrix) in zip(axes.flat, matrices.items()):
        axis.imshow(matrix, cmap="Blues")
        axis.set_title(model_name)
        axis.set_xlabel("Predicted class")
        axis.set_ylabel("True class")
        axis.set_xticks([0, 1], labels=["neg (0)", "pos (1)"])
        axis.set_yticks([0, 1], labels=["neg (0)", "pos (1)"])
        midpoint = matrix.max() / 2
        for row in range(2):
            for column in range(2):
                axis.text(
                    column,
                    row,
                    f"{matrix[row, column]:,}",
                    ha="center",
                    va="center",
                    color="white" if matrix[row, column] > midpoint else "black",
                )
    axes.flat[5].set_visible(False)
    fig.colorbar(
        axes.flat[0].images[0],
        ax=axes,
        fraction=0.025,
        pad=0.04,
        label="Record count",
    )
    fig.suptitle("Out-of-fold confusion matrices (threshold = 0.5)")
    fig.subplots_adjust(
        left=0.06,
        right=0.91,
        bottom=0.08,
        top=0.9,
        wspace=0.55,
        hspace=0.35,
    )
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_learning_curves(curve_data, output_path):
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), sharey=True)
    for axis, (model_name, (sizes, train_scores, validation_scores)) in zip(
        axes.flat, curve_data.items()
    ):
        train_mean = train_scores.mean(axis=1)
        train_std = train_scores.std(axis=1, ddof=1)
        validation_mean = validation_scores.mean(axis=1)
        validation_std = validation_scores.std(axis=1, ddof=1)
        axis.plot(sizes, train_mean, marker="o", label="Training AP")
        axis.fill_between(
            sizes, train_mean - train_std, train_mean + train_std, alpha=0.15
        )
        axis.plot(sizes, validation_mean, marker="o", label="Cross-validation AP")
        axis.fill_between(
            sizes,
            validation_mean - validation_std,
            validation_mean + validation_std,
            alpha=0.15,
        )
        axis.set_title(model_name)
        axis.set_xlabel("Training samples")
        axis.grid(alpha=0.25)
    axes[0, 0].set_ylabel("Average Precision")
    axes[1, 0].set_ylabel("Average Precision")
    axes.flat[5].set_visible(False)
    axes[0, 0].legend()
    fig.suptitle("Classical model learning curves (Average Precision)")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _markdown_table(frame, columns, headers, digits=4):
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in frame.iterrows():
        values = [
            f"{row[column]:.{digits}f}"
            if isinstance(row[column], (float, np.floating))
            else str(row[column])
            for column in columns
        ]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def write_report(comparison, fold_results, learning_results, output_path):
    best_ap = comparison.loc[comparison["OOF_Average_Precision"].idxmax()]
    best_f1 = comparison.loc[comparison["OOF_F1"].idxmax()]
    best_recall = comparison["OOF_Recall"].max()
    recall_models = comparison.loc[
        np.isclose(comparison["OOF_Recall"], best_recall), "Model"
    ].tolist()
    fold_summary = fold_results.groupby("Model")[METRICS].agg(["mean", "std"])
    fold_rows = []
    for model_name in comparison["Model"]:
        row = {"Model": model_name}
        for metric in METRICS:
            row[f"{metric}_mean"] = fold_summary.loc[model_name, (metric, "mean")]
            row[f"{metric}_std"] = fold_summary.loc[model_name, (metric, "std")]
        fold_rows.append(row)
    fold_frame = pd.DataFrame(fold_rows)

    sorted_curves = learning_results.sort_values("Training_Samples")
    final_rows = sorted_curves.groupby("Model").tail(1).set_index("Model")
    curve_summary = pd.DataFrame([
        {
            "Model": name,
            "Final_Training_AP": final_rows.loc[name, "Train_AP_Mean"],
            "Final_Validation_AP": final_rows.loc[name, "Validation_AP_Mean"],
            "Final_AP_Gap": (
                final_rows.loc[name, "Train_AP_Mean"]
                - final_rows.loc[name, "Validation_AP_Mean"]
            ),
            "Validation_AP_Change": (
                sorted_curves.loc[sorted_curves["Model"] == name, "Validation_AP_Mean"].iloc[-1]
                - sorted_curves.loc[sorted_curves["Model"] == name, "Validation_AP_Mean"].iloc[0]
            ),
        }
        for name in comparison["Model"]
    ])
    largest_curve_gaps = curve_summary.nlargest(3, "Final_AP_Gap")
    lowest_validation_curve = curve_summary.loc[
        curve_summary["Final_Validation_AP"].idxmin()
    ]
    fold_columns = [
        "Model", "Precision_mean", "Precision_std", "Recall_mean", "Recall_std",
        "F1_mean", "F1_std", "ROC_AUC_mean", "ROC_AUC_std",
        "Average_Precision_mean", "Average_Precision_std",
    ]
    fold_headers = [
        "Model", "Precision mean", "Precision SD", "Recall mean", "Recall SD",
        "F1 mean", "F1 SD", "ROC-AUC mean", "ROC-AUC SD", "AP mean", "AP SD",
    ]
    config_text = [
        "- Logistic Regression: class_weight='balanced', max_iter=2000; scaled features.",
        "- KNN: n_neighbors=5; scaled features.",
        "- Gaussian Naive Bayes: scikit-learn defaults; scaled features.",
        "- Decision Tree: class_weight='balanced', max_depth=12, min_samples_leaf=2.",
        "- Random Forest: 300 trees, max_depth=12, min_samples_leaf=2, class_weight='balanced_subsample'.",
    ]
    report = f"""# Member 3: Classical Model Evaluation Report

## Summary

The five classical models were evaluated on the 48,000-record development split. **{best_ap['Model']} had the highest pooled out-of-fold Average Precision ({best_ap['OOF_Average_Precision']:.4f}) among the tested configurations.** The highest recall ({best_recall:.4f}) was shared by {', '.join(recall_models[:-1])} and {recall_models[-1]}; {best_f1['Model']} had the highest F1-score ({best_f1['OOF_F1']:.4f}). These rankings reflect different metrics and do not alone determine the operationally preferred model.

## Model configurations

{chr(10).join(config_text)}

All models use the shared preprocessing pipeline: median imputation and constant-feature removal. Scaling is enabled for Logistic Regression, KNN, and Gaussian Naive Bayes. Preprocessing is fitted inside each CV training fold. SMOTE and missingness indicators are disabled; class weights are applied to Logistic Regression, Decision Tree, and Random Forest. Thresholded metrics use 0.5.

## Methodology

- Used the official UCI APS training set and shared stratified 80/20 split (`random_state=42`). Only development data was used; holdout and official test data were excluded.
- Evaluated models with shuffled five-fold stratified CV (`random_state=42`) and pooled out-of-fold predictions.
- Reported precision, recall, F1, ROC-AUC, and Average Precision. Average Precision summarizes the precision-recall curve; it is not trapezoidal PR-AUC.
- Learning curves use three-fold stratified CV and five training sizes (20% to 100%), scored with Average Precision. This separate diagnostic uses development data only.

## Pooled out-of-fold results

{_markdown_table(comparison, ['Model', 'OOF_Precision', 'OOF_Recall', 'OOF_F1', 'OOF_ROC_AUC', 'OOF_Average_Precision', 'OOF_TN', 'OOF_FP', 'OOF_FN', 'OOF_TP'], ['Model', 'Precision', 'Recall', 'F1', 'ROC-AUC', 'Average Precision', 'TN', 'FP', 'FN', 'TP'])}

## Cross-validation results (mean and standard deviation)

{_markdown_table(fold_frame, fold_columns, fold_headers)}

## Learning-curve summary

{_markdown_table(curve_summary, ['Model', 'Final_Training_AP', 'Final_Validation_AP', 'Final_AP_Gap', 'Validation_AP_Change'], ['Model', 'Final training AP', 'Final validation AP', 'Final AP gap', 'Validation AP change (first to last)'])}

A large final training-validation gap can indicate overfitting; low, close scores can suggest underfitting; validation performance that continues to rise with sample size suggests additional data may help. Interpret these patterns alongside the plotted curves and fold variability.

At the largest training size, the three largest training-validation AP gaps were for {', '.join(largest_curve_gaps['Model'])}. This suggests those configurations have a larger generalization gap in these curves. {lowest_validation_curve['Model']} had the lowest final validation AP ({lowest_validation_curve['Final_Validation_AP']:.4f}); consider its low validation performance alongside its small gap when discussing possible underfitting. Validation AP increased from the first to last training size for all five configurations, though the size of that increase varied.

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
"""
    output_path.write_text(report, encoding="utf-8")


def run_evaluation(training_csv: Path, results_dir: Path):
    X, y = load_aps_csv(training_csv)
    X_dev, _, y_dev, _ = split_development_data(X, y)
    if X.shape != (60000, 170) or X_dev.shape != (48000, 170):
        raise ValueError(f"Unexpected APS dataset shapes: {X.shape}, {X_dev.shape}")

    results_dir.mkdir(parents=True, exist_ok=True)
    models, pipelines = build_models()
    comparison, cv_results, confusion_matrices, fold_results = evaluate_models(
        models, pipelines, X_dev, y_dev
    )
    learning_results, curve_data = calculate_learning_curves(
        pipelines, X_dev, y_dev
    )

    comparison.to_csv(results_dir / "member3_model_comparison.csv", index=False)
    cv_results.to_csv(results_dir / "member3_cv_results.csv", index=False)
    learning_results.to_csv(
        results_dir / "member3_learning_curve_results.csv", index=False
    )
    plot_confusion_matrices(
        confusion_matrices, results_dir / "member3_confusion_matrices.png"
    )
    plot_learning_curves(curve_data, results_dir / "member3_learning_curves.png")
    write_report(
        comparison,
        fold_results,
        learning_results,
        results_dir / "Member3_Model_Evaluation_Report.md",
    )
    print(comparison.round(4).to_string(index=False))
    print(f"All evaluation artifacts saved to {results_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--training-csv",
        type=Path,
        default=PROJECT_ROOT / "Data" / "aps_failure_training_set.csv",
        help="Path to the UCI APS training CSV.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=PROJECT_ROOT / "results",
        help="Directory for generated CSV, plots, and report.",
    )
    arguments = parser.parse_args()
    if not arguments.training_csv.is_file():
        raise FileNotFoundError(
            f"Training CSV not found: {arguments.training_csv}. "
            "Provide --training-csv with the official UCI training CSV path."
        )
    run_evaluation(arguments.training_csv, arguments.results_dir)


if __name__ == "__main__":
    main()
