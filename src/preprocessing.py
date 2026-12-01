"""Data loading and feature preparation for 30-day hospital readmission prediction."""
from pathlib import Path
import numpy as np
import pandas as pd

TARGET = "readmit_30"
PATIENT_ID = "patient_nbr"

NUMERIC_FEATURES = [
    "age_numeric", "time_in_hospital", "num_lab_procedures", "num_procedures",
    "num_medications", "number_outpatient", "number_emergency",
    "number_inpatient", "number_diagnoses", "total_prior_visits",
]
CATEGORICAL_FEATURES = [
    "race", "gender", "admission_type_group", "admission_source_group",
    "discharge_group", "diag_1_group", "diag_2_group", "diag_3_group",
    "max_glu_serum", "A1Cresult", "change", "diabetesMed",
    "metformin", "repaglinide", "nateglinide", "chlorpropamide",
    "glimepiride", "acetohexamide", "glipizide", "glyburide",
    "tolbutamide", "pioglitazone", "rosiglitazone", "acarbose",
    "miglitol", "troglitazone", "tolazamide", "examide",
    "citoglipton", "insulin", "glyburide-metformin",
    "glipizide-metformin", "glimepiride-pioglitazone",
    "metformin-rosiglitazone", "metformin-pioglitazone",
]

# Death/hospice discharge outcomes are excluded because a subsequent readmission
# is not an applicable outcome for these encounters.
EXCLUDED_DISCHARGE_IDS = [11, 13, 14, 19, 20, 21]

AGE_MIDPOINT = {
    "[0-10)": 5, "[10-20)": 15, "[20-30)": 25, "[30-40)": 35,
    "[40-50)": 45, "[50-60)": 55, "[60-70)": 65, "[70-80)": 75,
    "[80-90)": 85, "[90-100)": 95,
}

def diagnosis_group(value):
    """Map ICD-9 diagnosis codes into broad clinical chapters."""
    if pd.isna(value):
        return "Unknown"
    s = str(value).strip()
    if not s or s in {"?", "nan", "None"}:
        return "Unknown"
    if s.startswith(("V", "E")):
        return "Supplementary_or_external"
    try:
        code = float(s)
    except ValueError:
        return "Unknown"
    if 1 <= code <= 139: return "Infectious"
    if 140 <= code <= 239: return "Neoplasms"
    if 240 <= code <= 279: return "Endocrine_metabolic"
    if 280 <= code <= 289: return "Blood"
    if 290 <= code <= 319: return "Mental"
    if 320 <= code <= 389: return "Nervous_sense"
    if 390 <= code <= 459: return "Circulatory"
    if 460 <= code <= 519: return "Respiratory"
    if 520 <= code <= 579: return "Digestive"
    if 580 <= code <= 629: return "Genitourinary"
    if 630 <= code <= 679: return "Pregnancy"
    if 680 <= code <= 709: return "Skin"
    if 710 <= code <= 739: return "Musculoskeletal"
    if 740 <= code <= 759: return "Congenital"
    if 760 <= code <= 779: return "Perinatal"
    if 780 <= code <= 799: return "Symptoms"
    if 800 <= code <= 999: return "Injury_poisoning"
    return "Other"

def load_and_prepare_data(csv_path):
    """Load raw EHR encounters and create discharge-time modelling features."""
    df = pd.read_csv(csv_path, na_values=["?"], low_memory=False)
    original_rows = len(df)

    # Binary target: only '<30' is positive; '>30' and 'NO' are negative.
    df[TARGET] = (df["readmitted"].astype(str).str.strip() == "<30").astype(int)

    # Exclude death/hospice discharge categories as described in the source project.
    df["discharge_disposition_id"] = pd.to_numeric(
        df["discharge_disposition_id"], errors="coerce"
    )
    df = df[~df["discharge_disposition_id"].isin(EXCLUDED_DISCHARGE_IDS)].copy()

    # Age midpoint is a numeric approximation of the supplied age band.
    df["age_numeric"] = df["age"].map(AGE_MIDPOINT)

    # Admission groups.
    admission_type = pd.to_numeric(df["admission_type_id"], errors="coerce")
    df["admission_type_group"] = np.select(
        [admission_type.eq(1), admission_type.eq(2), admission_type.eq(3), admission_type.eq(4)],
        ["Emergency", "Urgent", "Elective", "Newborn"], default="Other_or_unknown"
    )
    admission_source = pd.to_numeric(df["admission_source_id"], errors="coerce")
    df["admission_source_group"] = np.select(
        [admission_source.eq(7), admission_source.eq(1),
         admission_source.isin([2, 3]),
         admission_source.isin([4, 5, 6, 10, 22, 25, 26])],
        ["Emergency_room", "Physician_referral", "Clinic_or_HMO_referral",
         "Transfer_from_facility"], default="Other_or_unknown"
    )

    # Discharge disposition is known at the discharge decision point.
    disp = df["discharge_disposition_id"]
    df["discharge_group"] = np.select(
        [disp.isin([1, 6, 8]), disp.isin([2, 3, 4, 5, 15, 22, 23, 24, 27, 28, 29, 30]),
         disp.eq(7)],
        ["Home", "Transfer_to_facility", "Left_against_medical_advice"],
        default="Other"
    )

    # Historical utilisation counts are features available for the encounter.
    for c in ["number_outpatient", "number_emergency", "number_inpatient"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["total_prior_visits"] = df[
        ["number_outpatient", "number_emergency", "number_inpatient"]
    ].sum(axis=1, min_count=1)

    for c in ["diag_1", "diag_2", "diag_3"]:
        df[c + "_group"] = df[c].apply(diagnosis_group)

    # Normalize missing and invalid categorical values.
    for c in CATEGORICAL_FEATURES:
        if c in df.columns:
            df[c] = df[c].where(df[c].notna(), "Unknown").astype(str)
            df[c] = df[c].replace({"None": "Unknown", "nan": "Unknown", "?": "Unknown"})
    df["gender"] = df["gender"].where(df["gender"].isin(["Male", "Female"]), "Unknown")

    # Numeric conversion; imputation is fitted later on training data only.
    for c in NUMERIC_FEATURES:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    # IDs, original readmission label and raw encounter identifiers are never features.
    X = df[feature_cols].copy()
    y = df[TARGET].astype(int).copy()
    groups = df[PATIENT_ID].copy()

    metadata = {
        "original_rows": int(original_rows),
        "analysis_rows": int(len(df)),
        "unique_patients": int(df[PATIENT_ID].nunique()),
        "positive_readmissions": int(y.sum()),
        "positive_rate": float(y.mean()),
        "feature_count": len(feature_cols),
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
    }
    return X, y, groups, metadata, df[["encounter_id", "patient_nbr"]].copy()
