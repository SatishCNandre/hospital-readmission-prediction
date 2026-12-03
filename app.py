from pathlib import Path
import sys
import pandas as pd
import json
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

st.set_page_config(page_title="Hospital Readmission Prediction", page_icon="🏥", layout="wide")
st.title("Hospital Readmission Prediction System")
st.caption("Research prototype | Predicting 30-day hospital readmission from de-identified EHR encounters")

out = ROOT / "outputs"
models = ROOT / "models"
metrics_path = out / "model_comparison.csv"

if metrics_path.exists():
    metrics = pd.read_csv(metrics_path)
    c1, c2, c3 = st.columns(3)
    metadata_path = out / "run_metadata.json"
    metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
    c1.metric("Encounters analysed", f"{metadata.get('analysis_rows', 0):,}")
    c2.metric("30-day readmission prevalence", f"{metadata.get('positive_rate', 0):.2%}")
    c3.metric("Champion (validation PR-AUC)", metadata.get("champion_model_selected_on_validation_pr_auc", "Not available"))
    st.subheader("Model comparison")
    st.dataframe(metrics[["model", "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]].style.format({
        "accuracy":"{:.3f}", "precision":"{:.3f}", "recall":"{:.3f}",
        "f1":"{:.3f}", "roc_auc":"{:.3f}", "pr_auc":"{:.3f}"
    }), use_container_width=True)
    for image_name, title in [
        ("model_comparison.png", "Model performance comparison"),
        ("roc_curves.png", "ROC curves"),
        ("precision_recall_curves.png", "Precision-recall curves"),
        ("champion_confusion_matrix.png", "Champion model confusion matrix"),
        ("feature_importance.png", "Random Forest feature importance"),
    ]:
        image_path = out / image_name
        if image_path.exists():
            st.subheader(title)
            st.image(str(image_path), use_container_width=True)
else:
    st.info("Run the training pipeline first: python src/train.py")

st.divider()
st.subheader("Batch prediction for new encounters")
st.write("Upload a CSV using the original UCI encounter columns. The `readmitted` outcome column is optional for prospective records.")
uploaded = st.file_uploader("Upload encounter CSV", type=["csv"])

if uploaded is not None:
    if not (models / "best_model.joblib").exists():
        st.error("Trained model not found. Run the training pipeline first.")
    else:
        temp_path = None
        try:
            import tempfile
            from predict import predict_raw_csv

            with tempfile.NamedTemporaryFile(
                delete=False, suffix=".csv"
            ) as tmp:
                tmp.write(uploaded.getvalue())
                temp_path = tmp.name

            predictions = predict_raw_csv(
                temp_path,
                str(models / "best_model.joblib")
            )

            st.success(
                f"Generated predictions for {len(predictions):,} encounters."
            )
            st.dataframe(predictions.head(100), use_container_width=True)

            st.download_button(
                "Download predictions CSV",
                data=predictions.to_csv(index=False).encode("utf-8"),
                file_name="hospital_readmission_predictions.csv",
                mime="text/csv"
            )

        except Exception as exc:
            st.error(f"Could not process this file: {exc}")
            st.caption(
                "Check that the uploaded CSV contains the original "
                "UCI dataset columns, including age, admission details, "
                "diagnoses and medication fields."
            )

        finally:
            if temp_path and Path(temp_path).exists():
                Path(temp_path).unlink()


st.divider()
st.caption("Educational/research prototype only. It is not a clinically validated decision-support tool and must not be used to make patient-care decisions.")
