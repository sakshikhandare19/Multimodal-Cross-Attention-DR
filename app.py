"""
Research prototype interface: diabetic retinopathy grading from a fundus photo + clinical details.

Run from the project root:   streamlit run app.py
"""
import os

import numpy as np
import pandas as pd
import streamlit as st

import clinical_input as ci
import inference
from preprocess import get_clinical_cols

DATA_DIR = "dataset_split"
OUTPUTS_DIR = "outputs"
SEX_LABELS = {"1": "Male", "2": "Female"}   # BRSET coding: 1 = male, 2 = female

st.set_page_config(page_title="DR screening - research prototype", page_icon="👁️", layout="wide")


# ---------- cached loaders ----------
@st.cache_resource(show_spinner="Preparing clinical-data pipeline...")
def get_preprocessor():
    stats, scaler = ci.fit_preprocessor(DATA_DIR)
    cols = get_clinical_cols(os.path.join(OUTPUTS_DIR, "train_processed.csv"))
    return stats, scaler, cols


@st.cache_resource(show_spinner="Loading trained models (first run only)...")
def get_models(names, clinical_dim):
    return inference.load_models(list(names), clinical_dim, OUTPUTS_DIR)


@st.cache_data
def get_val_examples():
    return pd.read_csv(os.path.join(DATA_DIR, "val", "val.csv"))


def image_file(split, image_id):
    name = str(image_id)
    if not name.lower().endswith((".jpg", ".jpeg", ".png")):
        name += ".jpg"
    return os.path.join(DATA_DIR, split, "images", name)


# ---------- page header ----------
st.title("Diabetic Retinopathy grading - research prototype")
st.warning(
    "**Not a medical device.** This is a university research prototype trained on a small public dataset "
    "(a mirror of BRSET). It has not been clinically validated and must not be used for diagnosis or "
    "treatment decisions. Its probabilities are not calibrated and are not a measure of risk."
)

# ---------- preflight checks ----------
needed = [os.path.join(OUTPUTS_DIR, "train_processed.csv"), os.path.join(DATA_DIR, "train", "train.csv")]
missing = [p for p in needed if not os.path.exists(p)]
models_available = inference.available_models(OUTPUTS_DIR)
if missing:
    st.error("Missing files: " + ", ".join(missing) + ". Run `python preprocess.py` from the project root first.")
    st.stop()
if not models_available:
    st.error("No trained models found in outputs/. Train at least one: `python train.py --model image_only --epochs 6`.")
    st.stop()

stats, scaler, clinical_cols = get_preprocessor()

with st.sidebar:
    st.header("Settings")
    chosen = st.multiselect(
        "Models to run", models_available, default=models_available,
        format_func=lambda m: inference.MODEL_LABELS[m],
    )
    st.caption("Comparing several models side by side is the point of the project: they often disagree.")
    mode = st.radio("Input", ["Upload a fundus image", "Use a validation example"])

# ---------- inputs ----------
image_bytes, clinical_row, truth = None, None, None
left, right = st.columns([1, 1])

if mode == "Upload a fundus image":
    with left:
        st.subheader("1. Fundus photograph")
        up = st.file_uploader("JPG or PNG", type=["jpg", "jpeg", "png"])
        st.caption("Expects a retinal (fundus) photograph like the validation examples. A photo of a face or the "
                   "outside of the eye will still produce a prediction, but it will be meaningless.")
        if up is not None:
            image_bytes = up.getvalue()
            st.image(image_bytes, caption="Uploaded image")
    with right:
        st.subheader("2. Clinical details (optional where marked)")
        sex = st.selectbox("Sex", list(SEX_LABELS), format_func=lambda k: SEX_LABELS[k])
        diabetes = st.selectbox("Diabetes diagnosis", ["yes", "no"], format_func=str.capitalize)
        age = st.number_input("Age (years)", 0, 120, 55) if st.checkbox("Age is known", value=True) else None
        years = (st.number_input("Years since diabetes diagnosis", 0, 80, 5)
                 if st.checkbox("Diabetes duration is known") else None)
        insulin = st.selectbox("Insulin use", [None, "yes", "no"],
                               format_func=lambda v: "Not recorded" if v is None else v.capitalize())
        com_mode = st.selectbox("Other conditions", ["not recorded", "none", "selected"],
                                format_func=lambda v: {"not recorded": "Not recorded", "none": "None",
                                                       "selected": "Choose from list..."}[v])
        picked = st.multiselect("Conditions", list(ci.COMORBIDITY_CHOICES)) if com_mode == "selected" else []
        clinical_row = ci.row_from_form(age, sex, diabetes, years, insulin, ci.comorbidity_text(com_mode, picked))
        st.caption("Blank / 'not recorded' is fine: in the training data most clinical fields were blank, "
                   "and the models were trained to handle that.")
else:
    val = get_val_examples()
    with left:
        st.subheader("Validation example")
        grade_pick = st.selectbox("Show an example with true grade", ["Any", 0, 1, 2, 3, 4])
        clicked = st.button("Pick a random example")
        if clicked or "example_idx" not in st.session_state or st.session_state.get("example_grade") != grade_pick:
            pool = val if grade_pick == "Any" else val[val["DR_ICDR"] == grade_pick]
            if pool.empty:
                st.error(f"No validation images with grade {grade_pick}.")
                st.stop()
            st.session_state["example_idx"] = int(np.random.default_rng().choice(pool.index.values))
            st.session_state["example_grade"] = grade_pick
        idx = st.session_state["example_idx"]
        path = image_file("val", val.loc[idx, "image_id"])
        if os.path.exists(path):
            image_bytes = open(path, "rb").read()
            st.image(path, caption=f"Validation image {val.loc[idx, 'image_id']}")
        else:
            st.error(f"Image not found: {path}")
        truth = int(val.loc[idx, "DR_ICDR"])
    with right:
        st.subheader("Clinical details from the dataset")
        clinical_row = val.loc[[idx], ci.RAW_COLS]
        st.dataframe(clinical_row.rename(columns={"diabetes_time_y": "diabetes_years", "insuline": "insulin"})
                     .astype(str).T.rename(columns={idx: "value"}))
        st.caption("Blank values were not recorded. The true grade is hidden until you run the analysis.")

# ---------- run ----------
st.divider()
if st.button("Run analysis", type="primary", disabled=(image_bytes is None or not chosen)):
    try:
        img_tensor = inference.prepare_image(image_bytes)
    except ValueError as err:
        st.error(str(err))
        st.stop()
    vec = ci.clinical_vector(clinical_row, stats, scaler, clinical_cols)
    models, device = get_models(tuple(chosen), len(clinical_cols))
    probs = inference.predict(models, device, img_tensor, vec)

    st.subheader("Results")
    cols = st.columns(len(chosen))
    for col, name in zip(cols, chosen):
        p = probs[name]
        col.metric(inference.MODEL_LABELS[name], inference.GRADE_NAMES[int(p.argmax())],
                   f"{p.max():.0%} confidence", delta_color="off")
        col.caption(f"Probability of any DR (grades 1-4): {1 - p[0]:.0%}")
    if truth is not None:
        st.info(f"True grade in the dataset: **{inference.GRADE_NAMES[truth]}** (grade {truth})")

    chart = pd.DataFrame({inference.MODEL_LABELS[n]: probs[n] for n in chosen}, index=inference.GRADE_NAMES)
    st.bar_chart(chart)
    st.caption("Models were trained on heavily imbalanced data (about 95% normal images) with the rare grades "
               "oversampled, and they are often over-confident - sometimes ~100% on a wrong answer. "
               "Disagreement between models is common and expected. 'Clinical only' ignores the image entirely.")