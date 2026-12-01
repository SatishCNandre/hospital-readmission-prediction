"""Train and evaluate three ML classifiers using patient-grouped data splits."""
from pathlib import Path
import json
import shutil
import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix
)
from preprocessing import load_and_prepare_data, NUMERIC_FEATURES, CATEGORICAL_FEATURES

def build_preprocessor():
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=20))
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipe, NUMERIC_FEATURES),
        ("categorical", categorical_pipe, CATEGORICAL_FEATURES)
    ], remainder="drop")

def evaluate_predictions(y_true, probabilities, threshold=0.5):
    predictions = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "pr_auc": float(average_precision_score(y_true, probabilities)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "threshold": float(threshold)
    }

def make_models():
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=700, class_weight="balanced", solver="liblinear",
            C=0.5, random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=180, max_depth=14, min_samples_leaf=8,
            class_weight="balanced_subsample", n_jobs=-1, random_state=42
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=110, learning_rate=0.05, max_depth=2,
            min_samples_leaf=30, subsample=0.8, random_state=42
        )
    }

def main(data_path="data/raw/diabetic_data.csv", output_dir="outputs", model_dir="models"):
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    model_path = Path(model_dir); model_path.mkdir(parents=True, exist_ok=True)

    X, y, groups, metadata, identifiers = load_and_prepare_data(data_path)

    # First reserve a patient-disjoint test set (20%).
    outer = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    trainval_idx, test_idx = next(outer.split(X, y, groups))
    # Then split the remaining patients into train (65% total) and validation (15% total).
    inner = GroupShuffleSplit(n_splits=1, test_size=0.1875, random_state=43)
    train_rel, val_rel = next(inner.split(X.iloc[trainval_idx], y.iloc[trainval_idx],
                                          groups.iloc[trainval_idx]))
    train_idx = trainval_idx[train_rel]
    val_idx = trainval_idx[val_rel]

    X_train, X_val, X_test = X.iloc[train_idx], X.iloc[val_idx], X.iloc[test_idx]
    y_train, y_val, y_test = y.iloc[train_idx], y.iloc[val_idx], y.iloc[test_idx]

    preprocessor = build_preprocessor()
    X_train_t = preprocessor.fit_transform(X_train)
    X_val_t = preprocessor.transform(X_val)
    X_test_t = preprocessor.transform(X_test)
    if sparse.issparse(X_train_t):
        X_train_t, X_val_t, X_test_t = X_train_t.tocsr(), X_val_t.tocsr(), X_test_t.tocsr()

    neg, pos = np.bincount(y_train, minlength=2)
    sample_weights = np.where(y_train.to_numpy() == 1, len(y_train)/(2*pos), len(y_train)/(2*neg))

    results = []
    validation_results = []
    test_ids = identifiers.iloc[test_idx].reset_index(drop=True)
    predictions_frame = test_ids.copy()
    predictions_frame["actual_readmit_30"] = y_test.reset_index(drop=True)

    for name, model in make_models().items():
        print(f"\nTraining {name} ...", flush=True)
        train_features, val_features, test_features = X_train_t, X_val_t, X_test_t
        if name == "Gradient Boosting":
            train_features = X_train_t.toarray() if sparse.issparse(X_train_t) else X_train_t
            val_features = X_val_t.toarray() if sparse.issparse(X_val_t) else X_val_t
            test_features = X_test_t.toarray() if sparse.issparse(X_test_t) else X_test_t
            model.fit(train_features, y_train, sample_weight=sample_weights)
        else:
            model.fit(train_features, y_train)

        val_probs = model.predict_proba(val_features)[:, 1]
        val_metrics = evaluate_predictions(y_val, val_probs)
        validation_results.append({"model": name, "validation_pr_auc": val_metrics["pr_auc"],
                                   "validation_roc_auc": val_metrics["roc_auc"]})

        test_probs = model.predict_proba(test_features)[:, 1]
        metrics = evaluate_predictions(y_test, test_probs)
        metrics["model"] = name
        results.append(metrics)
        predictions_frame[name.lower().replace(" ", "_") + "_probability"] = test_probs

        joblib.dump({
            "preprocessor": preprocessor, "model": model,
            "feature_columns": list(X.columns),
            "numeric_features": NUMERIC_FEATURES,
            "categorical_features": CATEGORICAL_FEATURES
        }, model_path / (name.lower().replace(" ", "_") + ".joblib"))

        print(f"{name}: validation PR-AUC={val_metrics['pr_auc']:.4f}; "
              f"test ROC-AUC={metrics['roc_auc']:.4f}; test PR-AUC={metrics['pr_auc']:.4f}; "
              f"test recall={metrics['recall']:.4f}", flush=True)

    results_df = pd.DataFrame(results)
    validation_df = pd.DataFrame(validation_results)
    results_df = results_df.merge(validation_df, on="model")
    results_df = results_df[
        ["model", "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc",
         "specificity", "tn", "fp", "fn", "tp", "threshold",
         "validation_pr_auc", "validation_roc_auc"]
    ].sort_values("pr_auc", ascending=False)
    results_df.to_csv(output/"model_comparison.csv", index=False)
    predictions_frame.to_csv(output/"test_predictions.csv", index=False)

    # Champion is selected on validation PR-AUC, not on the held-out test set.
    champion_name = validation_df.sort_values("validation_pr_auc", ascending=False).iloc[0]["model"]
    champion_file = model_path / (champion_name.lower().replace(" ", "_") + ".joblib")
    shutil.copy2(champion_file, model_path/"best_model.joblib")

    all_train_patients = set(groups.iloc[train_idx])
    all_val_patients = set(groups.iloc[val_idx])
    all_test_patients = set(groups.iloc[test_idx])
    metadata.update({
        "train_encounters": int(len(train_idx)),
        "validation_encounters": int(len(val_idx)),
        "test_encounters": int(len(test_idx)),
        "train_unique_patients": int(groups.iloc[train_idx].nunique()),
        "validation_unique_patients": int(groups.iloc[val_idx].nunique()),
        "test_unique_patients": int(groups.iloc[test_idx].nunique()),
        "patient_overlap_train_validation": int(len(all_train_patients & all_val_patients)),
        "patient_overlap_train_test": int(len(all_train_patients & all_test_patients)),
        "patient_overlap_validation_test": int(len(all_val_patients & all_test_patients)),
        "champion_model_selected_on_validation_pr_auc": str(champion_name),
        "positive_rate_train": float(y_train.mean()),
        "positive_rate_validation": float(y_val.mean()),
        "positive_rate_test": float(y_test.mean())
    })
    (output/"run_metadata.json").write_text(json.dumps(metadata, indent=2))
    print("\nHELD-OUT TEST MODEL COMPARISON\n", results_df.to_string(index=False))
    print(f"\nChampion selected on validation PR-AUC: {champion_name}")
    print("Patient overlaps:", metadata["patient_overlap_train_validation"],
          metadata["patient_overlap_train_test"], metadata["patient_overlap_validation_test"])
    return results_df, metadata

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/raw/diabetic_data.csv")
    parser.add_argument("--output", default="outputs")
    parser.add_argument("--models", default="models")
    args = parser.parse_args()
    main(args.data, args.output, args.models)
