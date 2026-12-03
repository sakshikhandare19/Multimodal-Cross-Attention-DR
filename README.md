# Multimodal Diabetic Retinopathy Grading

A research prototype for five-grade diabetic retinopathy (DR) classification using retinal fundus photographs and structured clinical metadata. The code compares image-only, clinical-only, feature-concatenation fusion, and clinical-guided cross-attention approaches.

> **Research and education only.** This repository is not a medical device. It has not been clinically validated, its output probabilities are not calibrated, and it must not be used to diagnose, screen, or make treatment decisions.

## Project overview

The pipeline is designed around a pre-split BRSET-style dataset mirror. Each sample consists of one fundus image, clinical fields, a patient identifier, and an ICDR DR grade (`DR_ICDR`, 0–4).

### Compared architectures

1. **Image-only:** ResNet-50 image backbone and a five-class classifier.
2. **Clinical-only:** multilayer perceptron using engineered clinical features.
3. **Simple fusion:** image and clinical embeddings concatenated before classification.
4. **Cross-attention:** clinical embedding is used as a query over spatial image feature tokens.
5. **Cross-attention + skip:** an additional model variant that also passes the clinical embedding directly to the classifier. This variant is available in the training/evaluation code; the current Streamlit app does not list it.

### Workflow

```text
Fundus images ──> image preprocessing ──> ResNet-50 features ─┐
                                                              ├─> fusion / classifier ─> DR grade 0–4
Clinical CSV ──> missing-value handling / encoding ───────────┘
```

For cross-attention, the clinical representation queries the spatial image feature tokens using multi-head attention.

## Repository contents

```text
.
├── app.py                 # Streamlit research-demo interface
├── models.py              # Model architectures
├── dataset.py             # PyTorch dataset loader
├── preprocess.py          # Clinical metadata preprocessing
├── clinical_input.py      # Clinical input feature preparation and self-check
├── train.py               # Model training
├── inference.py            # Model loading and prediction helpers
├── evaluate.py             # Validation/test evaluation
├── eval_stats.py           # Metrics and patient-level bootstrap utilities
├── compare.py              # Paired model comparison
├── summarize.py            # Summarise repeated runs
├── eda.py                  # Dataset exploratory analysis
├── explore.py              # Inspect dataset splits and columns
├── make_figures.py         # Rebuild result figures
├── demo.py                 # Validation-example demonstration
├── requirements.txt
├── assets/                 # Figures supplied with this project ZIP
└── docs/
    └── PROJECT_AUDIT.md    # Scope, current limitations, and checks
```

## Results currently supplied with this repository

The included score figure reports the following validation-set point estimates for four model runs:

| Model | Macro-F1 | Any-DR ROC-AUC |
|---|---:|---:|
| Clinical only | 0.28 | 0.85 |
| Image only | 0.54 | 0.91 |
| Simple fusion | **0.57** | 0.93 |
| Cross-attention | 0.49 | **0.94** |

**Interpretation:** simple fusion has the highest Macro-F1 among these displayed runs; cross-attention has the highest Any-DR ROC-AUC. These are not repeated-seed averages. The supplied score figure states that its confidence intervals are bootstrap uncertainty over validation patients, not run-to-run training variation. The confusion matrix also shows a strongly imbalanced validation set, so accuracy alone would be misleading.

Figures: [Scores](assets/1_scores.png) · [Confusion matrices](assets/2_confusion.png) · [Example predictions](assets/3_examples.png) · [EDA age](assets/eda_age.png) · [Class distribution](assets/eda_class_distribution.png) · [DR by age](assets/eda_dr_by_age.png) · [Missing clinical fields](assets/eda_missing_clinical.png)

## Dataset and model files

The ZIP provided for repository preparation contains the source code and result images only. It does **not** contain:

- the raw fundus-image dataset or split CSV files;
- processed CSV files;
- trained model checkpoints (`*_best.pt`);
- saved prediction arrays (`*_probs.npz`).

These files are intentionally not fabricated or added. Obtain the dataset through its applicable access and usage terms. Do not commit restricted patient data, credentials, or private files to a public repository. Model checkpoints can be added only if you have permission to distribute them.

Expected local data layout:

```text
dataset_split/
├── train/
│   ├── train.csv
│   └── images/
├── val/
│   ├── val.csv
│   └── images/
└── test/
    ├── test.csv
    └── images/
```

The CSV files are expected to include the columns used by the code, including `image_id`, `patient_id`, `DR_ICDR`, `patient_age`, `patient_sex`, `diabetes`, `diabetes_time_y`, `insuline`, and `comorbidities`.

## Setup

Use Python 3.10 or 3.11 in a virtual environment. Install a PyTorch and Torchvision pair compatible with your operating system and hardware from the official PyTorch installation selector, then install the remaining dependencies:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

The first training run may download pretrained ResNet-50 ImageNet weights through Torchvision, so internet access may be required.

## Run the pipeline

Run commands from the repository root (the same folder as `preprocess.py`). The dataset must first be placed in the expected `dataset_split/` structure.

### 1. Inspect and preprocess data

```bash
python explore.py
python eda.py
python preprocess.py
```

Preprocessing learns numeric medians, categorical vocabularies, and scaling statistics from the training split, then applies them to validation and test data. It writes processed files to `outputs/`.

### 2. Train models

```bash
python train.py --model image_only --epochs 10
python train.py --model clinical_only --epochs 10
python train.py --model simple_fusion --epochs 10
python train.py --model cross_attention --epochs 10
```

Optional model variant:

```bash
python train.py --model cross_attention_res --epochs 10
```

Check `python train.py --help` for batch size, learning rate, imbalance strategy, seed, run name, and resume options. For a quick smoke test, `--limit N` selects a seeded, class-stratified subset of up to N samples from each split; do not report smoke-test metrics as final results. Training writes checkpoints to `outputs/`.

### 3. Evaluate

```bash
python evaluate.py --model image_only --split val
python evaluate.py --model clinical_only --split val
python evaluate.py --model simple_fusion --split val
python evaluate.py --model cross_attention --split val
```

Use `--split test` for the held-out test split only after model selection is complete. Evaluation saves probability arrays under `outputs/` and reports per-class and aggregate metrics, including patient-level bootstrap intervals.

### 4. Compare and summarise

```bash
python compare.py --a image_only --b simple_fusion --split val
python summarize.py --split val
python make_figures.py --split val
```

### 5. Launch the demo

After preprocessing and training at least one model:

```bash
streamlit run app.py
```

The app is a research demonstration. It expects the dataset files and trained checkpoints to exist locally.

## Important methodological notes

- The target is five-class ICDR grading (0–4), not a diagnosis generated from clinical metadata alone.
- The current data loader resizes images to 224 × 224 and scales pixel values to [0, 1].
- Clinical numeric medians and the scaler are fitted on training data; categorical encodings are also based on training categories.
- The evaluation utilities bootstrap by patient because two eyes/images from one patient should not be treated as independent observations.
- Confirm that patient IDs do not overlap across train, validation, and test splits before reporting generalisation performance.
- Review the preprocessing and pretrained-backbone normalization before relying on or extending the reported metrics; see the project audit.

## Responsible use

This is an academic machine-learning prototype, not a validated clinical system. Dataset bias, class imbalance, incomplete metadata, camera/domain variation, calibration, external validation, and clinician oversight remain important unresolved issues. Never use the app's predictions for patient care.

## Reproducibility

The supplied figures are preserved from the ZIP you provided. Exact reproduction requires the original dataset split, compatible software/hardware, random seeds, and trained checkpoints. Record the dataset version, split-generation method, environment versions, and training configuration when rerunning experiments.
