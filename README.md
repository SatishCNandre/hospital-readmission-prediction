# Hospital Readmission Prediction System Using Machine Learning

**MSc Data Science Project | Healthcare Analytics | Binary Classification**

A machine learning-based system to predict whether a hospital encounter will be followed by a recorded readmission within 30 days of discharge, using the UCI Diabetes 130-US Hospitals dataset.

The project implements three classification algorithms — Logistic Regression, Random Forest, and Gradient Boosting — and provides a Streamlit dashboard for model evaluation, visualisation, and batch prediction.

---

## 1. Project Overview

Hospital readmissions are an important healthcare quality and resource-management concern. Identifying patients who may be at risk of early readmission can support further investigation and more informed discharge-planning research.

This project develops a retrospective machine learning pipeline to classify hospital encounters according to their 30-day readmission status.

### Project objectives

- Analyse and preprocess historical hospital encounter data.
- Develop a binary classification target for 30-day readmission.
- Perform feature engineering on demographic, admission, diagnosis, medication, and encounter-related variables.
- Train and compare three machine learning algorithms.
- Evaluate models using appropriate classification metrics.
- Select a champion model using validation PR-AUC.
- Develop an interactive Streamlit dashboard for visualisation and batch prediction.

**Project type:** Academic and research-oriented implementation.

**Technology approach:** Python and Scikit-learn, without requiring an Apache Spark or Databricks environment.

## 2. Dataset Description

The project uses the **Diabetes 130-US Hospitals for Years 1999–2008** dataset from the UCI Machine Learning Repository.

| Dataset attribute | Description |
|---|---|
| Original encounters | 101,766 |
| Hospitals | 130 |
| Study period | 1999–2008 |
| Original features | 50 columns |
| Unique patients after cleaning | 69,990 |
| Encounters after exclusions | 99,343 |
| Prediction target | 30-day readmission |

### Target variable

The original readmitted column contains three categories used to construct the binary target.

- `<30`: Readmitted within 30 days.
- `>30`: Readmitted after 30 days.
- `NO`: No recorded readmission.

The project converts this into a binary classification target named `readmit_30`.

| Original value | Target value | Interpretation |
|---|---:|---|
| `<30` | 1 | Readmission within 30 days |
| `>30` | 0 | No readmission within 30 days |
| `NO` | 0 | No recorded readmission |

### Data exclusions

Discharge disposition IDs associated with death or hospice care are excluded:

`11, 13, 14, 19, 20, 21`

This follows the approach documented in the supplied reference project.

After these exclusions, the analysis contains **99,343 encounters from 69,990 unique patients**.

### Dataset source

- [UCI Machine Learning Repository – Diabetes 130-US Hospitals](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008)
- Strack et al. (2014), *Impact of HbA1c Measurement on Hospital Readmission Rates: Analysis of 70,000 Clinical Database Patient Records*.

## 3. Technology Stack

| Category | Technologies |
|---|---|
| Programming language | Python |
| Data manipulation | Pandas, NumPy |
| Data preprocessing | Scikit-learn |
| Machine learning | Scikit-learn |
| Visualisation | Matplotlib |
| Model persistence | Joblib |
| Interactive dashboard | Streamlit |
| Development environment | Jupyter Notebook, VS Code |
| Version control | Git, GitHub |

## 4. Machine Learning Algorithms

Three supervised classification algorithms are implemented and compared.

| Algorithm | Purpose |
|---|---|
| Logistic Regression | Baseline linear classification model |
| Random Forest | Ensemble learning using multiple decision trees |
| Gradient Boosting | Sequential boosting to improve predictive performance |

### Model selection strategy

The champion model is selected using **validation PR-AUC (Precision-Recall Area Under the Curve)**.

This is particularly relevant because the positive class — readmission within 30 days — represents a minority of the encounters.

The held-out test set is reserved for final model evaluation rather than champion selection.

## 5. Project Methodology

The project follows an end-to-end machine learning workflow.

1. **Data loading and inspection:** Load the original hospital encounter dataset and examine its structure.
2. **Data cleaning:** Handle missing and unknown values and exclude specified discharge dispositions.
3. **Target engineering:** Convert the original readmission status into a binary target.
4. **Feature engineering:** Prepare demographic, admission, discharge, diagnosis, and medication-related features.
5. **Data splitting:** Create training, validation, and test sets using patient-level grouping.
6. **Preprocessing:** Apply numerical imputation, scaling, and categorical encoding.
7. **Model training:** Train Logistic Regression, Random Forest, and Gradient Boosting.
8. **Model selection:** Select the champion using validation PR-AUC.
9. **Model evaluation:** Compare performance on the untouched test set.
10. **Visualisation and deployment:** Generate evaluation charts and provide batch prediction through Streamlit.

### Data leakage prevention

- Patients are assigned to only one of the training, validation, or test sets.
- Patient-level overlap between the three sets is zero.
- Preprocessing transformations are fitted using training data only.
- `patient_nbr`, `encounter_id`, and `readmitted` are excluded from model features.
- The intended prediction point is discharge, so the feature set includes information available in the encounter record at that point.

### Dataset split

| Dataset | Approximate proportion |
|---|---:|
| Training | 65% |
| Validation | 15% |
| Testing | 20% |

Splitting is performed at the patient level to reduce the risk of the same patient's encounters appearing across multiple datasets.

## 6. Model Performance and Results

The following results are from the executed project run. All test metrics use a probability threshold of **0.50**.

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.6615 | 0.1762 | 0.5510 | 0.2671 | 0.6578 | 0.2044 |
| Random Forest | 0.7112 | 0.1932 | 0.4977 | 0.2784 | 0.6665 | 0.2132 |
| Gradient Boosting | 0.6078 | 0.1660 | 0.6227 | 0.2622 | 0.6586 | 0.2086 |

### Champion model

**Gradient Boosting** was selected as the champion model because it achieved the highest validation PR-AUC of **0.2144**.

The selected model is saved as:

`models/best_model.joblib`

An important distinction in the results:

- Gradient Boosting achieved the highest validation PR-AUC.
- Random Forest achieved the highest held-out test ROC-AUC and PR-AUC.
- The champion was not selected using test-set performance, preserving the intended validation-based model-selection process.

### Understanding the results

The positive class represents approximately 11.4% of the cleaned analysis dataset.

Consequently:

- Accuracy alone does not adequately describe model performance.
- Recall measures the proportion of actual positive cases identified.
- Precision measures how many predicted positive cases are actually positive.
- PR-AUC provides a useful view of the precision-recall trade-off under class imbalance.
- ROC-AUC measures the model's ability to rank positive cases above negative cases.

The results indicate that the models identify some readmission patterns, but their predictive performance remains modest.

## 7. Model Visualisations

The project generates visualisations to support model comparison and interpretation.

| Visualisation | Purpose |
|---|---|
| Model Comparison | Compare classification metrics across algorithms |
| ROC Curves | Compare true-positive and false-positive rate trade-offs |
| Precision-Recall Curves | Evaluate performance on the minority class |
| Confusion Matrix | Examine correct and incorrect classifications |
| Feature Importance | Examine Random Forest feature contributions |

Generated visualisations are stored in the `outputs/` directory.

**Feature importance note:** The supplied feature-importance chart and CSV represent Random Forest feature importance, not Gradient Boosting feature importance.

## 8. Streamlit Dashboard

The project includes an interactive dashboard built using Streamlit.

### Dashboard capabilities

- Project overview and key dataset statistics.
- Model performance comparison.
- ROC curve visualisation.
- Precision-recall curve visualisation.
- Champion model confusion matrix.
- Random Forest feature-importance visualisation.
- CSV upload for batch prediction.
- Downloadable prediction results.

### Batch prediction workflow

The dashboard accepts a CSV file using the original UCI encounter schema.

The `readmitted` target column can be omitted when scoring prospective records because it is not used as a model input.

The prediction output includes:

- Patient and encounter identifiers.
- Predicted readmission probability.
- Risk category.
- Binary prediction.

The dashboard uses the following probability bands for its displayed risk categories:

| Probability | Displayed category |
|---|---|
| Below 20% | Lower |
| 20% to 40% | Moderate |
| Above 40% | Higher |

These are application-level categories, not clinically validated risk thresholds.

### Run the dashboard

```bash
streamlit run app.py
```

## 9. Project Structure

```text
Hospital_Readmission_Prediction_Project/
│
├── app.py
├── requirements.txt
├── README.md
├── SOURCE_ACKNOWLEDGEMENT.md
├── LICENSE
│
├── data/
│   ├── raw/
│   │   └── diabetic_data.csv
│   └── README.md
│
├── notebooks/
│   └── 01_Project_Walkthrough.ipynb
│
├── src/
│   ├── preprocessing.py
│   ├── train.py
│   ├── visualize.py
│   └── predict.py
│
├── models/
│   ├── logistic_regression.joblib
│   ├── random_forest.joblib
│   ├── gradient_boosting.joblib
│   └── best_model.joblib
│
└── outputs/
    ├── model_comparison.csv
    ├── run_metadata.json
    ├── test_predictions.csv
    ├── model_comparison.png
    ├── roc_curves.png
    ├── precision_recall_curves.png
    ├── champion_confusion_matrix.png
    ├── feature_importance.png
    └── random_forest_feature_importance.csv
```

## 10. Installation and Execution

### Prerequisites

- Python 3.10–3.12.
- Windows, macOS, or Linux.
- Git (optional, for cloning the repository).

### Step 1: Clone the repository

```bash
git clone https://github.com/SatishCNandre/hospital-readmission-prediction.git
```

### Step 2: Navigate to the project directory

```bash
cd hospital-readmission-prediction
```

### Step 3: Create a virtual environment

```bash
python -m venv .venv
```

### Step 4: Activate the environment

Windows:

```bash
.venv\Scripts\activate
```

macOS/Linux:

```bash
source .venv/bin/activate
```

### Step 5: Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Step 6: Train the models

Run from the project root:

```bash
python src/train.py
```

### Step 7: Generate visualisations

```bash
python src/visualize.py
```

### Step 8: Launch the dashboard

```bash
streamlit run app.py
```

**Note:** The project includes saved model artifacts and outputs from the documented run. Running the training script again will regenerate the models and evaluation outputs.

## 11. Reproducibility and Model Artifacts

The project saves trained models and supporting outputs for reuse.

| Artifact | Description |
|---|---|
| `best_model.joblib` | Selected champion model |
| `logistic_regression.joblib` | Logistic Regression model |
| `random_forest.joblib` | Random Forest model |
| `gradient_boosting.joblib` | Gradient Boosting model |
| `model_comparison.csv` | Comparative test metrics |
| `test_predictions.csv` | Held-out test predictions |
| `run_metadata.json` | Run and dataset metadata |

**Dependency compatibility:** The saved model artifacts were trained using Scikit-learn 1.6.1 and Joblib 1.4.2. Use compatible versions when loading the saved models.

## 12. Limitations and Ethical Considerations

This project is intended for academic learning and retrospective research.

- The dataset contains historical US hospital records from 1999–2008.
- The results may not generalise to modern healthcare environments, other countries, or different patient populations.
- The model has not undergone prospective or external validation.
- The default probability threshold of 0.50 is a modelling convention, not a clinically established decision threshold.
- The displayed risk categories are not clinically calibrated.
- Model predictions should not replace medical expertise or clinical judgement.
- Bias, fairness, data quality, privacy, and changes in healthcare practices require further investigation.

**Disclaimer:** This is an educational research prototype, not a medical device or clinically validated decision-support system. It must not be used to make patient-care decisions.

## 13. Future Enhancements

Potential extensions include:

- Hyperparameter optimisation and systematic model calibration.
- Threshold optimisation based on clearly defined evaluation objectives.
- Explainable AI using SHAP.
- External validation using independent hospital datasets.
- Fairness analysis across relevant patient subgroups.
- Model monitoring and data-drift detection.
- Integration with a secure healthcare analytics environment.

These are proposed future enhancements and are not claimed as completed project features.

## 14. Key Concepts for Academic Evaluation and Viva

The project demonstrates practical application of:

- Exploratory Data Analysis (EDA).
- Data cleaning and feature engineering.
- Binary classification.
- Imbalanced classification.
- Patient-level train-validation-test splitting.
- Data leakage prevention.
- Logistic Regression.
- Ensemble learning.
- Random Forest.
- Gradient Boosting.
- Precision, Recall, F1-score, ROC-AUC, and PR-AUC.
- Model comparison and selection.
- Model persistence using Joblib.
- Interactive dashboard development using Streamlit.

## 15. References

1. Strack, B., DeShazo, J. P., Gennings, C., Olmo, J. L., Ventura, S., Cios, K. J., & Clore, J. N. (2014). Impact of HbA1c Measurement on Hospital Readmission Rates: Analysis of 70,000 Clinical Database Patient Records. *BioMed Research International*, 2014, Article 781670. https://doi.org/10.1155/2014/781670

2. UCI Machine Learning Repository. *Diabetes 130-US Hospitals for Years 1999–2008*. https://archive.ics.uci.edu/dataset/296/diabetes+130-us-hospitals+for+years+1999-2008

3. Scikit-learn Documentation. https://scikit-learn.org/

4. Streamlit Documentation. https://docs.streamlit.io/

---

**Project:** Hospital Readmission Prediction System Using Machine Learning  
**Academic programme:** MSc Data Science  
**Repository:** https://github.com/SatishCNandre/hospital-readmission-prediction