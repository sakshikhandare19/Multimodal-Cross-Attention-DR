"""
Turns one patient's clinical details (as typed into the app) into the exact 20-number feature
vector the models were trained on, by re-using preprocess.py. Medians, scaling and category lists
come from the TRAIN split only, exactly as in training.

Self-check (run from the project root):   python clinical_input.py
It rebuilds the features for real rows and confirms they match outputs/train_processed.csv.
"""
import os

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from preprocess import fit_statistics, transform, get_clinical_cols

DATA_DIR = "dataset_split"
RAW_COLS = ["patient_age", "patient_sex", "diabetes", "diabetes_time_y", "insuline", "comorbidities"]
CATEGORICAL_RAW = ["patient_sex", "diabetes", "insuline", "comorbidities"]

# what the user can tick -> text that preprocess.encode_comorbidities understands
COMORBIDITY_CHOICES = {
    "Hypertension": "hypertension",
    "Dyslipidemia": "dyslipidemia",
    "Thyroid disease": "hypothyroidism",
    "Obesity": "obesity",
    "Cardiovascular disease": "cardiovascular",
    "Diabetes (listed as comorbidity)": "diabetes",
}


def fit_preprocessor(data_dir=DATA_DIR):
    """Re-learn the training statistics (fast: one CSV) so new patients are treated like training rows."""
    raw_train = pd.read_csv(os.path.join(data_dir, "train", "train.csv"))
    stats = fit_statistics(raw_train)
    scaler = StandardScaler()
    transform(raw_train, stats, scaler, fit_scaler=True)  # fits the scaler on train, as preprocess.py did
    return stats, scaler


def row_from_form(age=None, sex=None, diabetes=None, diabetes_years=None, insulin=None, comorbidities=None):
    """One raw row in the BRSET CSV format. None means 'not recorded' (a blank cell)."""
    row = pd.DataFrame([{
        "patient_age": np.nan if age is None else float(age),
        "patient_sex": np.nan if sex is None else str(sex),
        "diabetes": np.nan if diabetes is None else str(diabetes),
        "diabetes_time_y": np.nan if diabetes_years is None else float(diabetes_years),
        "insuline": np.nan if insulin is None else str(insulin),
        "comorbidities": np.nan if comorbidities is None else str(comorbidities),
    }])
    return row.astype({c: object for c in CATEGORICAL_RAW})


def comorbidity_text(mode, selected=()):
    """mode: 'not recorded' | 'none' | 'selected'"""
    if mode == "not recorded":
        return None
    if mode == "none" or not selected:
        return "none"
    return ", ".join(COMORBIDITY_CHOICES[s] for s in selected)


def clinical_vector(raw_row, stats, scaler, clinical_cols):
    """Raw one-row DataFrame -> float32 vector in the same column order as training."""
    out = transform(raw_row[RAW_COLS].copy(), stats, scaler, fit_scaler=False)
    return out[clinical_cols].astype(np.float32).to_numpy()[0]


def self_check(n=200, seed=0):
    stats, scaler = fit_preprocessor()
    cols = get_clinical_cols(os.path.join("outputs", "train_processed.csv"))
    raw = pd.read_csv(os.path.join(DATA_DIR, "train", "train.csv"))
    ref = pd.read_csv(os.path.join("outputs", "train_processed.csv"))[cols].to_numpy(dtype=np.float32)
    idx = np.random.default_rng(seed).choice(len(raw), size=min(n, len(raw)), replace=False)
    worst = max(float(np.abs(clinical_vector(raw.iloc[[i]], stats, scaler, cols) - ref[i]).max()) for i in idx)
    print(f"Checked {len(idx)} real rows: largest difference vs training features = {worst:.2e}")
    assert worst < 1e-4, "App features do NOT match training features - do not trust the app's predictions"
    print("OK: the app prepares clinical data exactly like training.")


if __name__ == "__main__":
    self_check()
