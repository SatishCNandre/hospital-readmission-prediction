# Hospital Readmission Prediction System Using Machine Learning

**MSc Data Science project implementation**  
**Objective:** Predict whether a hospital encounter will be followed by a readmission within 30 days of discharge.

This is a reproducible, research-oriented implementation using the UCI Diabetes 130-US Hospitals dataset and the three required algorithms:

1. Logistic Regression
2. Random Forest
3. Gradient Boosting (`sklearn.ensemble.GradientBoostingClassifier`)

The project is a refactored and simplified implementation based on the uploaded reference project. It uses scikit-learn rather than requiring an Apache Spark/Databricks environment.

## 1. Dataset

The project includes `data/raw/diabetic_data.csv` from the UCI Diabetes 130-US Hospitals dataset.

- Original encounters: 101,766
- Hospitals: 130
- Period: 1999–2008
- Original columns: 50
- Readmission label: `<30`, `>30`, `NO`

**Target definition**
- `1`: original `readmitted == "<30"`
- `0`: original `readmitted == ">30"` or `"NO"`

The analysis excludes discharge disposition IDs associated with death or hospice (11, 13, 14, 19, 20, 21), following the supplied reference project's stated approach. After this exclusion, the executed analysis contains 99,343 encounters and 69,990 unique patients.

Dataset source:
- UCI: https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008
- Original study: Strack et al. (2014), “Impact of HbA1c Measurement on Hospital Readmission Rates: Analysis of 70,000 Clinical Database Patient Records,” *BioMed Research International*, Article ID 781670.

## 2. Project structure

```text
Hospital_Readmission_Prediction_Project/
├── app.py
├── requirements.txt
├── README.md
├── SOURCE_ACKNOWLEDGEMENT.md
├── LICENSE
├── data/
│   └── raw/
│       └── diabetic_data.csv
├── src/
│   ├── preprocessing.py
│   ├── train.py
│   ├── visualize.py
│   └── predict.py
├── models/
│   ├── logistic_regression.joblib
│   ├── random_forest.joblib
│   ├── gradient_boosting.joblib
│   └── best_model.joblib
└── outputs/
    ├── model_comparison.csv
    ├── test_predictions.csv
    ├── run_metadata.json
    ├── model_comparison.png
    ├── roc_curves.png
    ├── precision_recall_curves.png
    ├── champion_confusion_matrix.png
    ├── feature_importance.png
    └── random_forest_feature_importance.csv
```

## 3. Environment setup (Windows / VS Code)

Python 3.10–3.12 is recommended.

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 4. Run the complete project

From the project root directory:

```bash
python src/train.py
python src/visualize.py
```

The training command:
1. Loads and prepares the EHR dataset.
2. Creates the 30-day binary target.
3. Engineers demographic, admission, discharge, diagnosis and medication features.
4. Splits data into training, validation and test sets by patient identifier.
5. Fits imputation, scaling and one-hot encoding on training data only.
6. Trains Logistic Regression, Random Forest and Gradient Boosting.
7. Selects the champion using validation PR-AUC.
8. Evaluates all three models on the untouched test set.
9. Saves model files, metrics, metadata and predictions.

Run the dashboard:

```bash
streamlit run app.py
```

The Streamlit dashboard displays the executed model comparison and visualisations. It also accepts a CSV file with the original UCI encounter schema for batch scoring. For prospective records, `readmitted` can be omitted; it is not a model input.

## 5. Reproduced results

The following are the results from the included run using a patient-grouped 65% training / 15% validation / 20% test split and random seeds 42 and 43. Metrics are calculated on the held-out test set at a probability threshold of 0.50.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.6615 | 0.1762 | 0.5510 | 0.2671 | 0.6578 | 0.2044 |
| Random Forest | 0.7112 | 0.1932 | 0.4977 | 0.2784 | 0.6665 | 0.2132 |
| Gradient Boosting | 0.6078 | 0.1660 | 0.6227 | 0.2622 | 0.6586 | 0.2086 |

**Champion selection:** Gradient Boosting had the highest validation PR-AUC (0.2144), so it is saved as `models/best_model.joblib`. Random Forest has the highest held-out test ROC-AUC (0.6665) and PR-AUC (0.2132). This difference is reported transparently: model selection is based on validation data, while test metrics are reserved for final evaluation.

The positive class is uncommon (approximately 11.4% in the analysis set). Accuracy alone is therefore not an adequate model-selection metric. Precision, recall, F1, ROC-AUC and PR-AUC are reported together.

## 6. Validation and limitations

- Patient-level splitting is used. The recorded overlap between train, validation and test patient groups is zero.
- Preprocessing is fitted on training data only to reduce leakage.
- `patient_nbr`, `encounter_id` and `readmitted` are excluded from model features.
- Features represent information in the encounter record, including discharge disposition. The intended prediction point is at discharge.
- This is retrospective modelling on historical US hospital data from 1999–2008. Performance may not generalise to current hospitals, other countries or other patient populations.
- The default 0.50 threshold is a modelling convention, not a clinically established intervention threshold.
- The model is an educational/research prototype, not a medical device or clinically validated decision-support system. Do not use it for patient-care decisions.

## 7. Important viva concepts

Be prepared to explain:
- Why the target is defined as `<30` versus `>30`/`NO`.
- Why the dataset is imbalanced.
- Why patient-grouped splitting matters.
- Why imputers and encoders are fitted on training data only.
- The difference between Logistic Regression, Random Forest and Gradient Boosting.
- Why PR-AUC and recall matter in an imbalanced classification task.
- Why test performance can differ from validation performance.
- Why this model requires external and clinical validation before real-world use.

## 8. References

1. Strack, B., DeShazo, J. P., Gennings, C., Olmo, J. L., Ventura, S., Cios, K. J., & Clore, J. N. (2014). Impact of HbA1c Measurement on Hospital Readmission Rates: Analysis of 70,000 Clinical Database Patient Records. *BioMed Research International*, 2014, Article 781670. https://doi.org/10.1155/2014/781670
2. UCI Machine Learning Repository. Diabetes 130-US Hospitals for Years 1999–2008. https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008
