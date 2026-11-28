"""
Demo: real validation fundus images, and what each trained model predicts for them.

Usage (from the project root):   python demo.py [--per_grade 2] [--seed 0]

It also saves outputs/demo.png. Run it once BEFORE the presentation: if the live run ever fails
on the day, that picture (and the printed table) is your fallback.

The examples are picked so that every DR grade appears, so how many the models get right on this
handful of images is NOT a measure of performance - the evaluation tables and confidence
intervals are. Say that out loud when you show it.
"""
import argparse
import os
import textwrap

import numpy as np

MODELS = ["clinical_only", "image_only", "simple_fusion", "cross_attention"]
GRADE_NAMES = {0: "No DR", 1: "Mild", 2: "Moderate", 3: "Severe", 4: "Proliferative"}
CAVEAT = "Illustrative validation examples (every grade shown) - not a performance measure"


def pick_samples(df, label_col="DR_ICDR", per_grade=2, seed=0):
    """Row positions of up to `per_grade` images for each DR grade, ordered by grade."""
    rng = np.random.default_rng(seed)
    labels = df[label_col].values
    picked = []
    for grade in range(5):
        idx = np.where(labels == grade)[0]
        if len(idx):
            picked.extend(rng.choice(idx, size=min(per_grade, len(idx)), replace=False).tolist())
    return picked


def image_path(image_dir, image_id):
    name = str(image_id)
    if not name.lower().endswith((".jpg", ".jpeg", ".png")):
        name += ".jpg"
    return os.path.join(image_dir, name)


def print_table(rows, models):
    print(f"\n{CAVEAT}\n")
    header = f"{'image':<12}{'true grade':<16}" + "".join(f"{m:<26}" for m in models)
    print(header)
    print("-" * len(header))
    for r in rows:
        cells = []
        for m in models:
            pred, conf = r["preds"][m]
            mark = "OK  " if pred == r["true"] else "MISS"
            cells.append(f"{mark} {GRADE_NAMES[pred]} ({conf:.0%})")
        print(f"{r['image_id']:<12}{GRADE_NAMES[r['true']]:<16}" + "".join(f"{c:<26}" for c in cells))


def make_figure(rows, paths, models, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    n = len(rows)
    cols = min(5, n)
    n_rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(n_rows, cols, figsize=(3.4 * cols, 5.4 * n_rows), squeeze=False,
                             gridspec_kw={"hspace": 0.62, "wspace": 0.06})
    for ax in axes.ravel():
        ax.axis("off")
    for ax, r, p in zip(axes.ravel(), rows, paths):
        ax.imshow(Image.open(p).convert("RGB"))
        ax.set_title(f"True: {GRADE_NAMES[r['true']]}", fontsize=11, fontweight="bold")
        for k, m in enumerate(models):
            pred, conf = r["preds"][m]
            ok = pred == r["true"]
            ax.text(0.5, -0.04 - 0.085 * k,
                    f"{m.replace('_', ' ')}: {GRADE_NAMES[pred]} ({conf:.0%}) {'ok' if ok else 'wrong'}",
                    transform=ax.transAxes, ha="center", va="top", fontsize=8,
                    color="#1a7f37" if ok else "#c0392b")
    fig.suptitle("\n".join(textwrap.wrap(CAVEAT, 90)), fontsize=11)
    fig.subplots_adjust(top=0.90 if n_rows > 1 else 0.82)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--per_grade", type=int, default=2, help="images to show per DR grade")
    parser.add_argument("--seed", type=int, default=0, help="change it to see different examples")
    parser.add_argument("--out", default=os.path.join("outputs", "demo.png"))
    args = parser.parse_args()

    import torch
    from dataset import BRSETDataset
    from models import get_model
    from preprocess import get_clinical_cols

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    clinical_cols = get_clinical_cols(os.path.join("outputs", "train_processed.csv"))
    ds = BRSETDataset("val", clinical_cols)
    chosen = pick_samples(ds.df, per_grade=args.per_grade, seed=args.seed)

    models = [m for m in MODELS if os.path.exists(os.path.join("outputs", f"{m}_best.pt"))]
    skipped = [m for m in MODELS if m not in models]
    if skipped:
        print(f"(no saved checkpoint for: {', '.join(skipped)} - skipping)")

    preds = {m: [] for m in models}
    for m in models:
        model = get_model(m, len(ds.clinical_cols), 5).to(device)
        model.load_state_dict(torch.load(os.path.join("outputs", f"{m}_best.pt"), map_location=device))
        model.eval()
        with torch.no_grad():
            for i in chosen:
                img, clinical, _ = ds[i]
                out = model(img.unsqueeze(0).to(device), clinical.unsqueeze(0).to(device))
                p = torch.softmax(out, dim=1)[0].cpu().numpy()
                preds[m].append((int(p.argmax()), float(p.max())))
        del model

    rows, paths = [], []
    for k, i in enumerate(chosen):
        row = ds.df.iloc[i]
        rows.append({"image_id": str(row["image_id"]), "true": int(row["DR_ICDR"]),
                     "preds": {m: preds[m][k] for m in models}})
        paths.append(image_path(ds.image_dir, row["image_id"]))

    print_table(rows, models)
    make_figure(rows, paths, models, args.out)
    print(f"\nSaved {args.out}  <- paste this into a slide; it is also your fallback if a live run fails.")


if __name__ == "__main__":
    main()
