"""
Dataset facts + EDA charts, computed from YOUR csv files (so every number can be defended).

Usage (from the project root):   python eda.py

Reads dataset_split/{train,val,test}/<split>.csv (the original columns, before preprocessing),
prints the numbers to quote on the Dataset slide / in the report, and saves charts to outputs/eda/.
"""
import os

import numpy as np
import pandas as pd

DATA_DIR = "dataset_split"
OUT_DIR = os.path.join("outputs", "eda")
LABEL = "DR_ICDR"
CLINICAL_FIELDS = ["patient_age", "diabetes_time_y", "insuline", "comorbidities"]
GRADE_NAMES = ["0 No DR", "1 Mild", "2 Moderate", "3 Severe", "4 Prolif."]


def load():
    frames = []
    for split in ["train", "val", "test"]:
        df = pd.read_csv(os.path.join(DATA_DIR, split, f"{split}.csv"))
        df["split"] = split
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def print_facts(df):
    print("=" * 64 + "\nDATASET FACTS (quote these, not numbers copied from a web page)\n" + "=" * 64)
    print(f"Total images: {len(df):,}   Total patients: {df['patient_id'].nunique():,}   Columns: {df.shape[1] - 1}")
    for s in ["train", "val", "test"]:
        d = df[df.split == s]
        print(f"  {s:<6}{len(d):>7,} images {d['patient_id'].nunique():>6,} patients")

    print(f"\nDR grade ({LABEL}) counts per split:")
    counts = pd.crosstab(df[LABEL], df["split"])[["train", "val", "test"]]
    counts["all"] = counts.sum(axis=1)
    print(counts.to_string())
    for s in ["train", "val", "test", "all"]:
        d = df if s == "all" else df[df.split == s]
        print(f"  share with grade >= 1 in {s:<5}: {(d[LABEL] >= 1).mean():.1%}   "
              f"(grade >= 2: {(d[LABEL] >= 2).mean():.1%})")

    pat = df.drop_duplicates("patient_id")
    if "patient_sex" in df.columns:
        print("\nPatient sex (per patient, raw codes as stored in the file):")
        print((pat["patient_sex"].value_counts(normalize=True) * 100).round(1).astype(str).add("%").to_string())
    if "patient_age" in df.columns:
        age = pd.to_numeric(pat["patient_age"], errors="coerce")
        print(f"\nPatient age (per patient, where recorded): mean {age.mean():.1f}, median {age.median():.1f}, "
              f"range {age.min():.0f}-{age.max():.0f}, recorded for {age.notna().mean():.0%} of patients")

    print("\nMissing values in the clinical fields (per image):")
    for c in CLINICAL_FIELDS:
        if c in df.columns:
            print(f"  {c:<18}{df[c].isna().mean():>6.1%} blank")
    for c in ["camera", "quality"]:
        if c in df.columns:
            print(f"\n{c} counts:\n{df[c].value_counts().to_string()}")


def save_figures(df):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(OUT_DIR, exist_ok=True)

    # 1) class distribution per split (log scale because grade 0 dwarfs the rest)
    counts = pd.crosstab(df[LABEL], df["split"]).reindex(range(5), fill_value=0)[["train", "val", "test"]]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x, w = np.arange(5), 0.27
    for k, s in enumerate(["train", "val", "test"]):
        bars = ax.bar(x + (k - 1) * w, counts[s].values, w, label=s)
        for b, v in zip(bars, counts[s].values):
            ax.text(b.get_x() + b.get_width() / 2, v * 1.08 + 0.5, f"{v:,}", ha="center", fontsize=7)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(GRADE_NAMES)
    ax.set_ylabel("images (log scale)")
    ax.set_title("DR grade distribution (ICDR) in each split")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "eda_class_distribution.png"), dpi=150)
    plt.close(fig)

    # 2) how much of each clinical field is blank
    cols = [c for c in CLINICAL_FIELDS if c in df.columns]
    pct = [df[c].isna().mean() * 100 for c in cols]
    fig, ax = plt.subplots(figsize=(7, 3.5))
    bars = ax.barh(cols[::-1], pct[::-1], color="#c0392b")
    for b, v in zip(bars, pct[::-1]):
        ax.text(v + 1, b.get_y() + b.get_height() / 2, f"{v:.0f}%", va="center", fontsize=9)
    ax.set_xlim(0, 105)
    ax.set_xlabel("% of images with the field blank")
    ax.set_title("Missing clinical metadata")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "eda_missing_clinical.png"), dpi=150)
    plt.close(fig)

    # 3) age distribution (per patient)
    if "patient_age" in df.columns:
        age = pd.to_numeric(df.drop_duplicates("patient_id")["patient_age"], errors="coerce").dropna()
        fig, ax = plt.subplots(figsize=(7, 3.8))
        ax.hist(age, bins=30, color="#2a6fb0", edgecolor="white")
        ax.axvline(age.mean(), color="k", ls="--", lw=1, label=f"mean {age.mean():.1f}")
        ax.set_xlabel("patient age (years)")
        ax.set_ylabel("patients")
        ax.set_title(f"Age distribution ({len(age):,} patients with age recorded)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(OUT_DIR, "eda_age.png"), dpi=150)
        plt.close(fig)

    # 4) DR rate by age band: is age informative about DR?
    if "patient_age" in df.columns:
        d = df.assign(age=pd.to_numeric(df["patient_age"], errors="coerce")).dropna(subset=["age"])
        d["band"] = pd.cut(d["age"], [0, 30, 40, 50, 60, 70, 120], labels=["<30", "30-39", "40-49", "50-59", "60-69", "70+"])
        rate = d.groupby("band", observed=True)[LABEL].apply(lambda s: (s >= 1).mean() * 100)
        n = d.groupby("band", observed=True).size()
        fig, ax = plt.subplots(figsize=(7, 3.8))
        bars = ax.bar(rate.index.astype(str), rate.values, color="#1a7f37")
        for b, v, k in zip(bars, rate.values, n.values):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.2, f"{v:.1f}%\n(n={k:,})", ha="center", fontsize=8)
        ax.set_ylabel("% of images with DR (grade >= 1)")
        ax.set_xlabel("patient age band")
        ax.set_title("DR rate by age band")
        ax.set_ylim(0, max(rate.values) * 1.35 if len(rate) else 1)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT_DIR, "eda_dr_by_age.png"), dpi=150)
        plt.close(fig)

    print(f"\nSaved charts to {OUT_DIR}/ :")
    for f in sorted(os.listdir(OUT_DIR)):
        print("  ", f)


def main():
    df = load()
    print_facts(df)
    save_figures(df)


if __name__ == "__main__":
    main()
