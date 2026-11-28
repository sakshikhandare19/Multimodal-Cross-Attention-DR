# Project audit and handoff notes

This audit is based on the supplied `diabetic project.zip` (23 files). It is a source-code and artifact review, not a successful end-to-end training or clinical validation run.

## What was present

- 15 Python source files covering preprocessing, dataset loading, model definitions, training, inference, evaluation, statistical comparison, EDA, figures, and a Streamlit demo.
- A requirements file.
- Seven PNG figures: four validation/EDA figures plus three score/confusion/example result figures (the example figure is a composite visual).

## What was not present

- Raw dataset, image files, or train/validation/test CSVs.
- Processed CSVs under `outputs/`.
- Model weights/checkpoints.
- Saved prediction probability files.

Consequently, this archive alone cannot be used to retrain the models or launch the Streamlit app successfully. It can be published as a source-code repository with the existing figures and clear setup instructions.

## Checks performed

- All 15 Python files passed Python AST syntax parsing.
- Run-command docstrings were adjusted to match the actual root-level file layout in this repository (`python preprocess.py`, `streamlit run app.py`, etc.).
- The result figures were visually inspected and the displayed point estimates were transcribed into the README.

## Items to verify before presenting results as final

1. **Backbone input normalization:** `dataset.py` and `inference.py` scale RGB pixels to [0, 1], while the model uses pretrained Torchvision ResNet-50 weights. The usual ImageNet mean/std normalization is not applied in the visible pipeline. Verify the intended preprocessing and rerun experiments consistently before treating the reported metrics as final.
2. **Patient-level split isolation:** the evaluation bootstraps by `patient_id`, which is appropriate for correlated eye images, but the raw split files were not included. Confirm that no patient appears in more than one split.
3. **Class imbalance:** the supplied validation confusion matrix shows very small counts for some DR grades. Report per-class metrics and uncertainty; do not rely on accuracy alone.
4. **Model comparison:** in the supplied validation figure, simple fusion has Macro-F1 0.57, while cross-attention has Macro-F1 0.49. Cross-attention has the higher Any-DR ROC-AUC (0.94 vs 0.93 for simple fusion). Describe the metric-specific trade-off rather than claiming cross-attention wins overall.
5. **App coverage:** `inference.py` and `app.py` expose four models. `cross_attention_res` is trainable/evaluable in the scripts but is not included in the current app model list.
6. **Research framing:** the code shown here processes one fundus image per sample together with clinical metadata. It does not show a paired-left/right-fundus input pipeline. If the resume or synopsis says “paired fundus images,” reconcile the implementation or narrow the claim before publishing.
7. **Clinical safety:** the app correctly warns that it is not a medical device. Keep that warning in the repository and demo.

## Suggested next technical validation

- Confirm the dataset licence/access terms and the exact split-generation procedure.
- Confirm image normalization expected by the pretrained backbone; if changed, retrain and regenerate all figures.
- Run the clinical feature self-check (`python clinical_input.py`) after preprocessing.
- Train using fixed documented seeds and compare multiple runs.
- Select the model using validation data, then evaluate the selected model once on the held-out test set.
- If the intended contribution is paired-eye multimodal cross-attention, implement and test that paired-input architecture explicitly before describing it as completed.
