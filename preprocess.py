"""
Step 2: Clean and encode clinical metadata for each pre-split CSV.

Changes vs. the first version (the clinical-only baseline learned nothing, so the features were fixed):
  - adds sex, diabetes flag and insulin use (they were silently left out before)
  - adds "_missing" indicator columns: in BRSET most clinical fields are blank for most rows,
    and *whether* a field was recorded can itself carry signal
  - medians / scaling / category lists are learned from TRAIN only, then applied to val/test
  - comorbidities text is mapped onto a small fixed vocabulary

Run from the project root:  python preprocess.py
"""
import os
import pandas as pd
from sklearn.preprocessing import StandardScaler

DATA_DIR = "dataset_split"
OUTPUT_DIR = "outputs"

AGE_COL = "patient_age"
DIABETES_TIME_COL = "diabetes_time_y"
COMORBIDITIES_COL = "comorbidities"
NUMERIC_COLS = [AGE_COL, DIABETES_TIME_COL]
CATEGORICAL_COLS = ["patient_sex", "diabetes", "insuline"]
MISSING_FLAG_COLS = [AGE_COL, DIABETES_TIME_COL, COMORBIDITIES_COL]  # insuline already has a "missing" category

# keyword -> flag. Matching is substring-based on the lower-cased free text.
COMORBIDITY_KEYWORDS = {
    "hypertension": ["hypertension"],
    "dyslipidemia": ["dyslipidemia"],
    "thyroid": ["hypothyroid", "hyperthyroid"],
    "obesity": ["obesity"],
    "cardiovascular": ["cardio", "infarction", "heart", "vascular accident", "stroke"],
    "diabetes_mention": ["diabetes"],
}
NONE_VALUES = {"0", "none", "no", ""}


def get_clinical_cols(csv_path):
    """Names of the engineered clinical feature columns in a processed CSV."""
    cols = pd.read_csv(csv_path, nrows=1).columns
    return [c for c in cols
            if c.startswith(("cat_", "comorbid_")) or c.endswith(("_scaled", "_missing"))]


def _clean_text(series):
    # blanks become the explicit category "missing" (newer pandas keeps NaN as NaN under astype(str));
    # "1.0" and "1" are treated as the same category so train/val/test always agree
    return (series.fillna("missing").astype(str).str.strip().str.lower()
            .str.replace(r"\.0$", "", regex=True))


def encode_comorbidities(df):
    raw = df[COMORBIDITIES_COL]
    text = _clean_text(raw.fillna(""))
    is_missing = raw.isna()

    matched_any = pd.Series(False, index=df.index)
    for name, keywords in COMORBIDITY_KEYWORDS.items():
        hit = text.apply(lambda t: any(k in t for k in keywords))
        df[f"comorbid_{name}"] = hit.astype(int)
        matched_any |= hit

    explicit_none = text.isin(NONE_VALUES) & ~is_missing
    df["comorbid_none"] = explicit_none.astype(int)
    df["comorbid_other"] = ((~is_missing) & (~explicit_none) & (~matched_any)).astype(int)
    return df


def fit_statistics(train_df):
    stats = {"median": {}, "categories": {}}
    for col in NUMERIC_COLS:
        stats["median"][col] = pd.to_numeric(train_df[col], errors="coerce").median()
    for col in CATEGORICAL_COLS:
        stats["categories"][col] = sorted(_clean_text(train_df[col]).unique())
    return stats


def transform(df, stats, scaler, fit_scaler):
    df = df.copy()

    # 1) missing-value indicators (computed BEFORE any filling)
    for col in MISSING_FLAG_COLS:
        df[f"{col}_missing"] = df[col].isna().astype(int)

    # 2) numeric: coerce, fill with TRAIN median, scale with TRAIN scaler
    for col in NUMERIC_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(stats["median"][col])
    scaled_names = [f"{c}_scaled" for c in NUMERIC_COLS]
    values = scaler.fit_transform(df[NUMERIC_COLS]) if fit_scaler else scaler.transform(df[NUMERIC_COLS])
    for i, name in enumerate(scaled_names):
        df[name] = values[:, i]

    # 3) categorical: one-hot with the category list learned on train
    for col in CATEGORICAL_COLS:
        cleaned = _clean_text(df[col])
        for cat in stats["categories"][col]:
            df[f"cat_{col}_{cat}"] = (cleaned == cat).astype(int)

    # 4) comorbidities free text
    return encode_comorbidities(df)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    raw = {s: pd.read_csv(os.path.join(DATA_DIR, s, f"{s}.csv")) for s in ["train", "val", "test"]}

    stats = fit_statistics(raw["train"])
    scaler = StandardScaler()

    for split in ["train", "val", "test"]:
        out = transform(raw[split], stats, scaler, fit_scaler=(split == "train"))
        path = os.path.join(OUTPUT_DIR, f"{split}_processed.csv")
        out.to_csv(path, index=False)
        print(f"{split}: {len(out)} rows -> saved to {path}")

    cols = get_clinical_cols(os.path.join(OUTPUT_DIR, "train_processed.csv"))
    print(f"\n{len(cols)} clinical features will be used:")
    for c in cols:
        print("  ", c)


if __name__ == "__main__":
    main()
