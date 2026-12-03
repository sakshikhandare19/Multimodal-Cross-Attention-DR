"""
RetinaAI - Multimodal Diabetic Retinopathy Research Prototype

Run:
    streamlit run app.py
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

import clinical_input as ci
import inference
from preprocess import get_clinical_cols


# ============================================================
# 1. CONFIGURATION
# ============================================================

DATA_DIR = "dataset_split"
OUTPUTS_DIR = "outputs"

SEX_LABELS = {
    "1": "Male",
    "2": "Female"
}

st.set_page_config(
    page_title="RetinaAI | DR Research Platform",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# 2. DARK THEME
# ============================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

.stApp {
    background:
        radial-gradient(circle at 80% 0%, #251641 0%, transparent 28%),
        #080B12;
    color: #F4F7FB;
    font-family: 'DM Sans', sans-serif;
}

.block-container {
    max-width: 1450px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}

[data-testid="stSidebar"] {
    background: #101827;
    border-right: 1px solid #283449;
}

h1, h2, h3 {
    color: #FFFFFF !important;
    font-family: 'Space Grotesk', sans-serif !important;
}

p, label {
    color: #D5DEEA;
}

.hero {
    background: linear-gradient(120deg, #18243A, #30204C);
    padding: 34px;
    border-radius: 20px;
    border: 1px solid #59427C;
    margin-bottom: 22px;
}

.hero-title {
    font-size: 43px;
    font-weight: 700;
    color: white;
    font-family: 'Space Grotesk', sans-serif;
}

.hero-subtitle {
    font-size: 15px;
    color: #C4B5FD;
    margin-top: 10px;
}

.section-label {
    color: #A78BFA;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 2px;
    margin-bottom: 8px;
}

[data-testid="stMetric"] {
    background: #172338;
    border: 1px solid #344258;
    padding: 18px;
    border-radius: 14px;
}

[data-testid="stMetricValue"] {
    color: white !important;
}

.stButton > button {
    background: linear-gradient(90deg, #7C3AED, #6D5AE6);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 10px;
    font-weight: 700;
    min-height: 45px;
}

.stButton > button:hover {
    background: #9333EA;
    color: white;
    border: none;
}

.stButton > button:disabled {
    background: #30394B;
    color: #929BAA;
}

.stTextInput input,
.stNumberInput input {
    background: #111B2B !important;
    color: white !important;
}

[data-testid="stFileUploader"] {
    background: #172338;
    border: 1px dashed #52617A;
    border-radius: 12px;
    padding: 12px;
}

[data-testid="stSelectbox"],
[data-testid="stMultiSelect"] {
    color: white;
}

.stAlert {
    border-radius: 12px;
}

[data-testid="stAlert"] p {
    color: #172033 !important;
}

hr {
    border-color: #303C52;
}

.footer {
    text-align: center;
    color: #8290A5;
    padding: 25px;
    font-size: 12px;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. CACHED FUNCTIONS
# ============================================================

@st.cache_resource(show_spinner="Preparing clinical-data pipeline...")
def get_preprocessor():

    stats, scaler = ci.fit_preprocessor(DATA_DIR)

    processed_file = os.path.join(
        OUTPUTS_DIR,
        "train_processed.csv"
    )

    cols = get_clinical_cols(processed_file)

    return stats, scaler, cols


@st.cache_resource(show_spinner="Loading trained models...")
def get_models(names, clinical_dim):

    return inference.load_models(
        list(names),
        clinical_dim,
        OUTPUTS_DIR
    )


@st.cache_data
def get_val_examples():

    return pd.read_csv(
        os.path.join(DATA_DIR, "val", "val.csv")
    )


def image_file(split, image_id):

    name = str(image_id)

    if not name.lower().endswith(
        (".jpg", ".jpeg", ".png")
    ):
        name += ".jpg"

    return os.path.join(
        DATA_DIR,
        split,
        "images",
        name
    )


# ============================================================
# 4. HERO HEADER
# ============================================================

st.markdown("""
<div class="hero">
<div class="section-label">MULTIMODAL ARTIFICIAL INTELLIGENCE</div>
<div class="hero-title">👁️ RetinaAI</div>
<div style="font-size:25px; color:white; font-weight:600; margin-top:5px;">
Diabetic Retinopathy Research Lab
</div>
<div class="hero-subtitle">
AI-powered retinal image analysis using fundus photographs and clinical metadata.
</div>
</div>
""", unsafe_allow_html=True)


# ============================================================
# 5. RESEARCH DISCLAIMER
# ============================================================

st.warning(
    "**Academic research prototype only.** "
    "This system is not a medical device and has not been "
    "clinically validated. It must not be used for diagnosis "
    "or treatment decisions. Model scores are not calibrated "
    "probabilities or measures of medical risk."
)


# ============================================================
# 6. DATASET AND MODEL READINESS
# ============================================================

train_processed = (
    Path(OUTPUTS_DIR) / "train_processed.csv"
)

train_csv = (
    Path(DATA_DIR) / "train" / "train.csv"
)

val_csv = (
    Path(DATA_DIR) / "val" / "val.csv"
)

missing = [
    str(path)
    for path in [train_processed, train_csv]
    if not path.exists()
]

try:
    models_available = inference.available_models(
        OUTPUTS_DIR
    )
except Exception as err:
    models_available = []
    st.error(f"Could not inspect trained models: {err}")

pipeline_ready = len(missing) == 0

models_ready = len(models_available) > 0

analysis_ready = pipeline_ready and models_ready

demo_image_models = {
    "image_only",
    "simple_fusion",
    "cross_attention",
}.intersection(models_available)

if demo_image_models:
    st.warning(
        "Quick-demo image checkpoints: Image only, Simple fusion, and "
        "Cross-attention were each trained for 1 epoch on 100 "
        "class-stratified training images and 20 validation images. "
        "Their scores are for checking the interface only, not for "
        "model comparison, research conclusions, or clinical use."
    )


st.markdown(
    '<div class="section-label">SYSTEM OVERVIEW</div>',
    unsafe_allow_html=True
)

c1, c2, c3 = st.columns(3)

with c1:
    st.metric(
        "Dataset pipeline",
        "Ready" if pipeline_ready else "Files Missing"
    )

with c2:
    st.metric(
        "Trained models",
        len(models_available)
    )

with c3:
    st.metric(
        "Validation dataset",
        "Available" if val_csv.exists() else "Not Found"
    )


if missing:

    st.error(
        "Required preprocessing files are missing: "
        + ", ".join(missing)
        + ". Place the dataset in the expected project "
        "folders and run python preprocess.py."
    )


if not models_ready:

    st.info(
        "No trained model checkpoints were found in outputs/. "
        "The model selector is disabled until a supported model "
        "has been trained."
    )

if not analysis_ready:
    with st.expander("How to enable AI analysis", expanded=True):
        st.markdown(
            "This source-code package does not include patient data "
            "or trained weights. Add an authorized dataset, preprocess "
            "it, and train a model before requesting predictions."
        )
        st.code(
            "dataset_split\\\n"
            "  train\\train.csv and train\\images\\\n"
            "  val\\val.csv and val\\images\\\n"
            "  test\\test.csv and test\\images\\\n\n"
            "python preprocess.py\n"
            "python train.py --model image_only --epochs 10\n"
            "streamlit run app.py",
            language="text"
        )
        st.caption(
            "Training should create outputs/image_only_best.pt. "
            "Refresh this page after preprocessing and training. "
            "Never use research predictions for patient care."
        )


# ============================================================
# 7. SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown("## 👁️ RetinaAI")

    st.caption("Multimodal DR Research Platform")

    st.divider()

    st.subheader("Model configuration")

    chosen = st.multiselect(
        "Select models",
        models_available,
        default=models_available,
        format_func=lambda model:
            inference.MODEL_LABELS.get(model, str(model)),
        disabled=not models_ready,
        help=(
            "Train at least one supported model to enable "
            "model selection."
        )
    )

    if models_ready:
        st.caption(
            "Select multiple models to compare their predictions."
        )
    else:
        st.caption(
            "Model selection is unavailable until a trained "
            "checkpoint is added to outputs/."
        )

    st.divider()

    st.subheader("Input configuration")

    input_options = [
        "Upload a fundus image"
    ]

    if val_csv.exists():
        input_options.append(
            "Use validation example"
        )

    mode = st.radio(
        "Select input method",
        input_options
    )

    st.divider()

    st.caption(
        "Research dataset: Kaggle/BRSET mirror. "
        "Verify dataset provenance and version in the "
        "project documentation."
    )


# ============================================================
# 8. INPUT SECTION
# ============================================================

st.markdown(
    '<div class="section-label">01 / INPUT DATA</div>',
    unsafe_allow_html=True
)

st.header("Prepare your analysis")

image_bytes = None
clinical_row = None
truth = None

left, right = st.columns(
    [1.1, 0.9],
    gap="large"
)


# ============================================================
# 9. FUNDUS IMAGE UPLOAD
# ============================================================

if mode == "Upload a fundus image":

    with left:

        st.subheader("🖼️ Fundus Image")

        uploaded = st.file_uploader(
            "Upload retinal photograph",
            type=["jpg", "jpeg", "png"],
            help="Upload a retinal fundus photograph."
        )

        st.caption(
            "Supported formats: JPG, JPEG and PNG."
        )

        if uploaded is not None:

            image_bytes = uploaded.getvalue()

            st.image(
                image_bytes,
                caption="Uploaded retinal photograph",
                use_container_width=True
            )

        else:

            st.info(
                "Your retinal image preview will appear here."
            )


    # ========================================================
    # 10. CLINICAL INFORMATION
    # ========================================================

    with right:

        st.subheader("🧬 Clinical Information")

        sex = st.selectbox(
            "Sex",
            list(SEX_LABELS),
            format_func=lambda key: SEX_LABELS[key]
        )

        diabetes = st.selectbox(
            "Diabetes diagnosis",
            ["yes", "no"],
            format_func=str.capitalize
        )

        age_known = st.checkbox(
            "Age is known",
            value=True
        )

        age = (
            st.number_input(
                "Age",
                min_value=0,
                max_value=120,
                value=55
            )
            if age_known
            else None
        )

        duration_known = st.checkbox(
            "Diabetes duration is known"
        )

        years = (
            st.number_input(
                "Years since diabetes diagnosis",
                min_value=0,
                max_value=80,
                value=5
            )
            if duration_known
            else None
        )

        insulin = st.selectbox(
            "Insulin use",
            [None, "yes", "no"],
            format_func=lambda value:
                "Not recorded"
                if value is None
                else value.capitalize()
        )

        com_mode = st.selectbox(
            "Other medical conditions",
            ["not recorded", "none", "selected"],
            format_func=lambda value: {
                "not recorded": "Not recorded",
                "none": "None",
                "selected": "Choose from list"
            }[value]
        )

        picked = (
            st.multiselect(
                "Select conditions",
                list(ci.COMORBIDITY_CHOICES)
            )
            if com_mode == "selected"
            else []
        )

        clinical_row = ci.row_from_form(
            age,
            sex,
            diabetes,
            years,
            insulin,
            ci.comorbidity_text(
                com_mode,
                picked
            )
        )

        st.caption(
            "Optional clinical fields can remain unrecorded."
        )


# ============================================================
# 11. VALIDATION EXAMPLE
# ============================================================

else:

    try:

        val = get_val_examples()

        with left:

            st.subheader("🧪 Validation Image")

            grade_pick = st.selectbox(
                "Filter by actual DR grade",
                ["Any", 0, 1, 2, 3, 4]
            )

            clicked = st.button(
                "↻ Pick random example",
                use_container_width=True
            )

            if (
                clicked
                or "example_idx" not in st.session_state
                or st.session_state.get("example_grade")
                != grade_pick
            ):

                pool = (
                    val
                    if grade_pick == "Any"
                    else val[
                        val["DR_ICDR"] == grade_pick
                    ]
                )

                if pool.empty:

                    st.error(
                        "No examples available for this grade."
                    )

                    st.stop()

                st.session_state["example_idx"] = int(
                    np.random.default_rng().choice(
                        pool.index.values
                    )
                )

                st.session_state["example_grade"] = (
                    grade_pick
                )

            idx = st.session_state["example_idx"]

            path = image_file(
                "val",
                val.loc[idx, "image_id"]
            )

            if os.path.exists(path):

                image_bytes = Path(path).read_bytes()

                st.image(
                    image_bytes,
                    caption="Validation fundus photograph",
                    use_container_width=True
                )

            else:

                st.error(
                    f"Image not found: {path}"
                )

            truth = int(
                val.loc[idx, "DR_ICDR"]
            )


        with right:

            st.subheader("📋 Clinical Details")

            clinical_row = val.loc[
                [idx],
                ci.RAW_COLS
            ]

            st.dataframe(
                clinical_row.rename(
                    columns={
                        "diabetes_time_y": "diabetes_years",
                        "insuline": "insulin"
                    }
                ).astype(str).T.rename(
                    columns={idx: "Value"}
                ),
                use_container_width=True
            )

            st.caption(
                "The reference grade is revealed after analysis."
            )

    except Exception as err:

        st.error(
            f"Could not load validation examples: {err}"
        )


# ============================================================
# 12. AI MODEL INFERENCE
# ============================================================

st.divider()

st.markdown(
    '<div class="section-label">02 / AI MODEL INFERENCE</div>',
    unsafe_allow_html=True
)

st.header("Run AI analysis")

can_run = (
    image_bytes is not None
    and clinical_row is not None
    and bool(chosen)
    and analysis_ready
)

if not analysis_ready:

    st.info(
        "Analysis is locked until the preprocessing files "
        "and trained model weights are available."
    )

elif image_bytes is None:

    st.caption(
        "Upload an image or select a validation example."
    )

elif not chosen:

    st.caption(
        "Select at least one model in the sidebar."
    )


if st.button(
    "✦ RUN ANALYSIS",
    type="primary",
    use_container_width=True,
    disabled=not can_run
):

    try:

        with st.spinner(
            "Analysing retinal image and clinical information..."
        ):

            img_tensor = inference.prepare_image(
                image_bytes
            )

            stats, scaler, clinical_cols = (
                get_preprocessor()
            )

            vec = ci.clinical_vector(
                clinical_row,
                stats,
                scaler,
                clinical_cols
            )

            models, device = get_models(
                tuple(chosen),
                len(clinical_cols)
            )

            probs = inference.predict(
                models,
                device,
                img_tensor,
                vec
            )

    except Exception as err:

        st.error(
            f"Analysis failed: {err}"
        )

        st.stop()


    # ========================================================
    # 13. RESULTS
    # ========================================================

    st.divider()

    st.markdown(
        '<div class="section-label">03 / PREDICTION RESULTS</div>',
        unsafe_allow_html=True
    )

    st.header("Model predictions")

    result_cols = st.columns(
        len(chosen)
    )

    for col, name in zip(
        result_cols,
        chosen
    ):

        p = probs[name]

        with col:

            st.metric(
                inference.MODEL_LABELS.get(
                    name,
                    str(name)
                ),
                inference.GRADE_NAMES[
                    int(p.argmax())
                ],
                f"{p.max():.1%} model score",
                delta_color="off"
            )

            st.caption(
                f"Model score for any DR: "
                f"{1 - p[0]:.1%}"
            )


    if truth is not None:

        st.info(
            f"Dataset reference grade: "
            f"**{inference.GRADE_NAMES[truth]}** "
            f"(Grade {truth}). This is a dataset label, "
            "not a clinical diagnosis."
        )


    # ========================================================
    # 14. MODEL COMPARISON CHART
    # ========================================================

    st.subheader(
        "📊 Grade-wise Model Comparison"
    )

    chart = pd.DataFrame(
        {
            inference.MODEL_LABELS.get(
                name,
                str(name)
            ): probs[name]
            for name in chosen
        },
        index=inference.GRADE_NAMES
    )

    st.bar_chart(
        chart,
        use_container_width=True
    )

    st.caption(
        "Scores are not calibrated probabilities or clinical "
        "risk estimates. Models may disagree, particularly "
        "on limited or imbalanced datasets."
    )


# ============================================================
# 15. FOOTER
# ============================================================

st.divider()

st.markdown("""
<div class="footer">
<b>👁️ RetinaAI</b>
<br>
Multimodal Diabetic Retinopathy Research Project
<br><br>
Academic Research Prototype · Not for Clinical Use
</div>
""", unsafe_allow_html=True)