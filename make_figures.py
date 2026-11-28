"""
Figures for your slides, built from the predictions evaluate.py already saved.
No PyTorch and no GPU needed: it runs in about a minute and does not heat the laptop.

Run from the project root, after `python evaluate.py --model <m>` for each model:

    python make_figures.py                 # all three figures
    python make_figures.py --n_boot 200    # faster, rougher confidence intervals
    python make_figures.py --seed 5        # a different random set of example images

Writes PNGs to outputs/figures/:
  1_scores.png      macro-F1 and any-DR AUC per model, with 95% confidence intervals
  2_confusion.png   confusion matrices (rows = true grade, normalised per row; numbers are counts)
  3_examples.png    one RANDOMLY chosen validation image per DR grade and what each model predicted
"""
import argparse
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.metrics import confusion_matrix

from eval_stats import metric_dict, bootstrap_ci

MODELS = ["clinical_only", "image_only", "simple_fusion", "cross_attention"]
NICE = {"clinical_only": "Clinical only", "image_only": "Image only",
        "simple_fusion": "Simple fusion", "cross_attention": "Cross-attention",
        "cross_attention_res": "Cross-attn + skip"}
COLORS = {"clinical_only": "#8d99ae", "image_only": "#2b6cb0", "simple_fusion": "#2f9e8f",
          "cross_attention": "#e8863a", "cross_attention_res": "#c0504d"}
OUT_DIR = os.path.join("outputs", "figures")
N_GRADES = 5


def load_all(split, models):
    data = {}
    for m in models:
        path = os.path.join("outputs", f"{m}_{split}_probs.npz")
        if os.path.exists(path):
            d = np.load(path)
            data[m] = (d["probs"], d["labels"], d["patient_ids"])
        else:
            print(f"  (skipping {m}: {path} not found, run evaluate.py --model {m} first)")
    return data


def fig_scores(data, n_boot):
    models = list(data)
    stats = {}
    for m in models:
        probs, y, pids = data[m]
        stats[m] = (metric_dict(y, probs), bootstrap_ci(y, probs, pids, n_boot=n_boot))
        print(f"  bootstrap done: {m}")

    panels = [("macro_f1", "Macro-F1"), ("any_dr_auc", "Any-DR ROC-AUC (grade 0 vs 1-4)")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, (key, title) in zip(axes, panels):
        pts = np.array([stats[m][0][key] for m in models])
        lo = np.array([stats[m][1][key][0] for m in models])
        hi = np.array([stats[m][1][key][1] for m in models])
        err = np.vstack([np.maximum(pts - lo, 0), np.maximum(hi - pts, 0)])
        ax.bar(range(len(models)), pts, yerr=err, capsize=6,
               color=[COLORS.get(m, "#555") for m in models])
        for i, v in enumerate(pts):
            ax.text(i, 0.02, f"{v:.2f}", ha="center", va="bottom", color="white", fontweight="bold")
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels([NICE.get(m, m) for m in models], rotation=15)
        ax.set_ylim(0, 1.0)
        ax.set_title(title)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Validation set - 95% confidence intervals (bootstrap over patients)", fontsize=12)
    fig.text(0.5, 0.005, "One training run per model. Intervals show uncertainty from which validation "
             "images were drawn, not run-to-run training variation.", ha="center", fontsize=8.5, color="#444")
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    path = os.path.join(OUT_DIR, "1_scores.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def fig_confusion(data):
    models = list(data)
    fig, axes = plt.subplots(1, len(models), figsize=(4.2 * len(models), 4.4), squeeze=False)
    for ax, m in zip(axes[0], models):
        probs, y, _ = data[m]
        cm = confusion_matrix(y, probs.argmax(1), labels=list(range(N_GRADES)))
        norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(N_GRADES):
            for j in range(N_GRADES):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if norm[i, j] > 0.55 else "black", fontsize=9)
        ax.set_xticks(range(N_GRADES))
        ax.set_yticks(range(N_GRADES))
        ax.set_yticklabels([f"{g}\n(n={cm[g].sum()})" for g in range(N_GRADES)], fontsize=8)
        ax.set_xlabel("Predicted grade")
        ax.set_title(NICE.get(m, m))
    axes[0][0].set_ylabel("True grade")
    fig.suptitle("Confusion matrices, validation set (colour = share of each true grade; numbers = images)",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    path = os.path.join(OUT_DIR, "2_confusion.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def find_image(split, image_id):
    base = os.path.join("dataset_split", split, "images", str(image_id))
    for cand in (base, base + ".jpg", base + ".jpeg", base + ".png"):
        if os.path.isfile(cand):
            return cand
    raise FileNotFoundError(f"no image file found for {image_id} under dataset_split/{split}/images/")


def fig_examples(data, split, seed):
    df = pd.read_csv(os.path.join("outputs", f"{split}_processed.csv"))
    models = list(data)
    labels = data[models[0]][1]
    if len(df) != len(labels) or not np.array_equal(df["DR_ICDR"].values, labels):
        raise RuntimeError("outputs/val_processed.csv does not line up with the saved predictions; "
                           "re-run evaluate.py for every model")

    rng = np.random.default_rng(seed)
    picks = []
    for g in range(N_GRADES):
        idx = np.where(labels == g)[0]
        if len(idx):
            picks.append(int(rng.choice(idx)))

    fig, axes = plt.subplots(2, len(picks), figsize=(3.3 * len(picks), 6.2),
                             gridspec_kw={"height_ratios": [3, 1.7]}, squeeze=False)
    for col, i in enumerate(picks):
        image_id = df.loc[i, "image_id"]
        ax_img, ax_txt = axes[0][col], axes[1][col]
        ax_img.imshow(Image.open(find_image(split, image_id)).convert("RGB"))
        ax_img.set_title(f"True grade {labels[i]}\n{image_id}", fontsize=10)
        ax_img.axis("off")
        ax_txt.axis("off")
        for row, m in enumerate(models):
            p = data[m][0][i]
            pred = int(p.argmax())
            ok = pred == labels[i]
            ax_txt.text(0.0, 1.0 - 0.24 * row, f"{NICE.get(m, m)}: {pred} ({p[pred]:.0%})",
                        transform=ax_txt.transAxes, fontsize=9.5, va="top",
                        color="#1a7f37" if ok else "#c0392b")
        print(f"  example grade {labels[i]}: {image_id}")
    fig.suptitle("One randomly chosen validation image per DR grade (not hand-picked)  -  "
                 "green = correct, red = wrong", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path = os.path.join(OUT_DIR, "3_examples.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--models", nargs="+", default=MODELS)
    parser.add_argument("--n_boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0, help="which random example images to show")
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    data = load_all(args.split, args.models)
    if not data:
        print("No saved predictions found. Run evaluate.py for your models first.")
        return

    print("Building figures ...")
    paths = [fig_scores(data, args.n_boot), fig_confusion(data), fig_examples(data, args.split, args.seed)]
    print("\nSaved:")
    for p in paths:
        print("  ", p)


if __name__ == "__main__":
    main()
