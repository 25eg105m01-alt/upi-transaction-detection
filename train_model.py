"""
Machine Learning Training, Hyperparameter Tuning, and Evaluation Pipeline
Trains Logistic Regression, Decision Tree, and Tuned Random Forest on synthetic UPI data.
Saves the best pipeline to models/fraud_model.joblib and metrics to models/model_metrics.json.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib_cache"))

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from predict import (
    CATEGORICAL_FEATURES,
    ENGINEERED_NUMERIC_FEATURES,
    METRICS_PATH,
    MODEL_FEATURES,
    MODEL_PATH,
    PROJECT_ROOT,
    clean_transaction_dataframe,
    engineer_features,
)

CLEANED_CSV = PROJECT_ROOT / "dataset" / "upi_transactions_cleaned.csv"
IMAGES_DIR = PROJECT_ROOT / "static" / "images"


def build_preprocessor() -> ColumnTransformer:
    """Create preprocessing transformer for numeric scaling and categorical encoding."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), ENGINEERED_NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ]
    )


def evaluate_classifier(name: str, pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> tuple[dict, np.ndarray]:
    """Compute classification metrics and predicted probabilities on the test split."""
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, y_pred)

    metrics = {
        "model_name": name,
        "accuracy": round(float(accuracy_score(y_test, y_pred)) * 100, 2),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)) * 100, 2),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)) * 100, 2),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)) * 100, 2),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)) * 100, 2),
        "confusion_matrix": {
            "tn": int(cm[0, 0]),
            "fp": int(cm[0, 1]),
            "fn": int(cm[1, 0]),
            "tp": int(cm[1, 1]),
        },
    }
    return metrics, y_prob


def save_evaluation_plots(
    all_metrics: list[dict],
    roc_data: dict[str, tuple[np.ndarray, np.ndarray, float]],
    best_metrics: dict,
    feature_importances: list[dict],
) -> None:
    """Generate evaluation charts for the web dashboard and documentation."""
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Model Comparison Bar Chart
    comp_df = pd.DataFrame(all_metrics)
    melted = comp_df.melt(
        id_vars="model_name",
        value_vars=["accuracy", "precision", "recall", "f1_score"],
        var_name="Metric",
        value_name="Score (%)",
    )
    melted["Metric"] = melted["Metric"].map(
        {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "f1_score": "F1-Score"}
    )

    fig, ax = plt.subplots(figsize=(9, 4.8))
    sns.barplot(data=melted, x="model_name", y="Score (%)", hue="Metric", palette="viridis", ax=ax)
    ax.set_title("Model Performance Comparison (Test Set)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Classification Model")
    ax.set_ylim(0, 108)
    ax.legend(loc="lower right", ncol=2)
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / "model_comparison.png", dpi=150)
    plt.close()

    # 2. Confusion Matrix Heatmap (Best Model)
    cm_dict = best_metrics["confusion_matrix"]
    cm_arr = np.array([[cm_dict["tn"], cm_dict["fp"]], [cm_dict["fn"], cm_dict["tp"]]])
    fig, ax = plt.subplots(figsize=(6, 4.8))
    sns.heatmap(
        cm_arr,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Predicted Legitimate", "Predicted Suspicious"],
        yticklabels=["Actual Legitimate", "Actual Suspicious"],
        cbar=False,
        annot_kws={"size": 13, "weight": "bold"},
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix — {best_metrics['model_name']}", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / "confusion_matrix.png", dpi=150)
    plt.close()

    # 3. ROC Curve Comparison
    fig, ax = plt.subplots(figsize=(7, 5))
    for model_name, (fpr, tpr, auc_val) in roc_data.items():
        ax.plot(fpr, tpr, linewidth=2.2, label=f"{model_name} (AUC = {auc_val:.2f}%)")
    ax.plot([0, 1], [0, 1], linestyle="--", color="#94a3b8", label="Random Baseline")
    ax.set_title("ROC Curve Comparison Across Models", fontsize=13, fontweight="bold")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / "roc_curve.png", dpi=150)
    plt.close()

    # 4. Top Feature Importances
    if feature_importances:
        top_feats = pd.DataFrame(feature_importances[:10]).iloc[::-1]
        fig, ax = plt.subplots(figsize=(8, 4.8))
        ax.barh(top_feats["feature"], top_feats["importance"] * 100, color="#0ea5e9")
        ax.set_title("Top 10 Predictive Features (Tuned Random Forest)", fontsize=12, fontweight="bold")
        ax.set_xlabel("Importance (%)")
        plt.tight_layout()
        plt.savefig(IMAGES_DIR / "feature_importance.png", dpi=150)
        plt.close()


def train_and_evaluate(save_artifacts: bool = True) -> dict:
    """Run full training, tuning, evaluation, and model export."""
    if not CLEANED_CSV.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found at {CLEANED_CSV}. Run sessions/session2/generate_and_preprocess.py first."
        )

    raw_df = pd.read_csv(CLEANED_CSV)
    cleaned_df, _ = clean_transaction_dataframe(raw_df, is_training=True)
    featured_df = engineer_features(cleaned_df)

    X = featured_df[MODEL_FEATURES]
    y = featured_df["is_fraud"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    candidate_models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=8, min_samples_leaf=5, class_weight="balanced", random_state=42
        ),
        "Random Forest (Baseline)": RandomForestClassifier(
            n_estimators=120, max_depth=12, class_weight="balanced", random_state=42, n_jobs=-1
        ),
    }

    trained_pipelines: dict[str, Pipeline] = {}
    all_metrics: list[dict] = []
    roc_data: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}

    for name, estimator in candidate_models.items():
        pipe = Pipeline(steps=[("preprocessor", build_preprocessor()), ("classifier", estimator)])
        pipe.fit(X_train, y_train)
        metrics, y_prob = evaluate_classifier(name, pipe, X_test, y_test)
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_data[name] = (fpr, tpr, metrics["roc_auc"])
        trained_pipelines[name] = pipe
        all_metrics.append(metrics)

    # Session 6: Hyperparameter Tuning on Random Forest with Stratified K-Fold CV
    rf_tune_pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=-1)),
        ]
    )
    param_grid = {
        "classifier__n_estimators": [150, 250],
        "classifier__max_depth": [10, 14, None],
        "classifier__min_samples_leaf": [1, 2, 4],
    }
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    grid_search = GridSearchCV(rf_tune_pipe, param_grid=param_grid, scoring="f1", cv=cv, n_jobs=-1)
    grid_search.fit(X_train, y_train)

    best_rf_pipe = grid_search.best_estimator_
    tuned_metrics, tuned_prob = evaluate_classifier("Random Forest (Tuned)", best_rf_pipe, X_test, y_test)
    fpr_t, tpr_t, _ = roc_curve(y_test, tuned_prob)
    roc_data["Random Forest (Tuned)"] = (fpr_t, tpr_t, tuned_metrics["roc_auc"])
    trained_pipelines["Random Forest (Tuned)"] = best_rf_pipe
    all_metrics.append(tuned_metrics)

    # Select best overall model by F1-Score
    best_metrics = max(all_metrics, key=lambda m: m["f1_score"])
    best_name = best_metrics["model_name"]
    best_pipeline = trained_pipelines[best_name]

    # Extract feature importances when tree-based model is selected
    feature_importances: list[dict] = []
    classifier = best_pipeline.named_steps["classifier"]
    if hasattr(classifier, "feature_importances_"):
        feature_names = best_pipeline.named_steps["preprocessor"].get_feature_names_out()
        clean_names = [n.replace("num__", "").replace("cat__", "") for n in feature_names]
        pairs = sorted(
            zip(clean_names, classifier.feature_importances_),
            key=lambda x: x[1],
            reverse=True,
        )
        feature_importances = [
            {"feature": fname, "importance": round(float(imp), 4)} for fname, imp in pairs[:15]
        ]

    summary = {
        "dataset_info": {
            "total_samples": int(len(featured_df)),
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
            "fraud_samples": int(y.sum()),
            "legitimate_samples": int((1 - y).sum()),
            "data_source_note": "Synthetic academic UPI transaction dataset generated for ML simulation.",
        },
        "best_model": best_name,
        "best_hyperparameters": grid_search.best_params_,
        "best_cv_f1_score": round(float(grid_search.best_score_) * 100, 2),
        "best_metrics": best_metrics,
        "models_comparison": all_metrics,
        "feature_importances": feature_importances,
    }

    if save_artifacts:
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(best_pipeline, MODEL_PATH)
        METRICS_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        save_evaluation_plots(all_metrics, roc_data, best_metrics, feature_importances)

    return summary


if __name__ == "__main__":
    result = train_and_evaluate(save_artifacts=True)
    print(f"Best Model Selected: {result['best_model']}")
    print("Comparison Table:")
    print(pd.DataFrame(result["models_comparison"]).drop(columns=["confusion_matrix"]).to_string(index=False))
