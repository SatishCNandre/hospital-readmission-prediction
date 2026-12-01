"""CSV batch prediction utilities for the trained readmission model."""
from pathlib import Path
import tempfile
import joblib
import pandas as pd
from preprocessing import load_and_prepare_data

def predict_raw_csv(csv_path, model_path="models/best_model.joblib"):
    """Predict on a CSV with the original UCI encounter schema.

    For prospective records, the readmitted outcome is not required. The
    preprocessing function uses a placeholder outcome only to construct its
    return tuple; that placeholder is never passed to the model.
    """
    raw = pd.read_csv(csv_path, na_values=["?"], low_memory=False)
    if "readmitted" not in raw.columns:
        raw["readmitted"] = "NO"
    if "patient_nbr" not in raw.columns:
        raw["patient_nbr"] = range(1, len(raw) + 1)
    if "encounter_id" not in raw.columns:
        raw["encounter_id"] = range(1, len(raw) + 1)

    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False, encoding="utf-8", newline="") as tmp:
        temp_path = tmp.name
        raw.to_csv(temp_path, index=False)
    try:
        X, _, _, _, identifiers = load_and_prepare_data(temp_path)
    finally:
        Path(temp_path).unlink(missing_ok=True)

    bundle = joblib.load(model_path)
    transformed = bundle["preprocessor"].transform(X)
    probabilities = bundle["model"].predict_proba(transformed)[:, 1]
    result = identifiers.reset_index(drop=True).copy()
    result["readmission_probability"] = probabilities
    result["risk_group"] = pd.cut(
        probabilities, bins=[-0.001, 0.20, 0.40, 1.001],
        labels=["Lower predicted risk", "Moderate predicted risk", "Higher predicted risk"]
    ).astype(str)
    result["predicted_readmission_30_days"] = (probabilities >= 0.5).astype(int)
    return result
