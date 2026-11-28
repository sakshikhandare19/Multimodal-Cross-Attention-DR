"""
Step 1: First look at your pre-split dataset.
Your structure: dataset_split/{train,val,test}/images/ + {train,val,test}.csv
Run this first — don't touch preprocessing until you've seen real column names printed below.
"""
import pandas as pd
import os

DATA_DIR = "dataset_split"  # adjust if your folder has a different name

def inspect_split(split_name):
    csv_path = os.path.join(DATA_DIR, split_name, f"{split_name}.csv")
    img_dir = os.path.join(DATA_DIR, split_name, "images")

    print("=" * 60)
    print(f"SPLIT: {split_name}")
    print("=" * 60)

    if not os.path.exists(csv_path):
        print(f"  CSV not found at {csv_path}")
        return None

    df = pd.read_csv(csv_path)
    print(f"  Rows: {len(df)}")
    print(f"  Columns: {df.columns.tolist()}")

    if os.path.exists(img_dir):
        n_images = len(os.listdir(img_dir))
        print(f"  Image files in folder: {n_images}")
    else:
        print(f"  Image folder not found at {img_dir}")

    return df


def main():
    dfs = {}
    for split in ["train", "val", "test"]:
        df = inspect_split(split)
        if df is not None:
            dfs[split] = df

    if "train" in dfs:
        df = dfs["train"]
        print("\n" + "=" * 60)
        print("DETAILED LOOK AT TRAIN SET")
        print("=" * 60)
        print(df.head())
        print("\nMissing values:\n", df.isnull().sum())

        for candidate in ["DR_ICDR", "DR_SDRG", "diabetic_retinopathy", "dr_grade", "DR"]:
            if candidate in df.columns:
                print(f"\nClass distribution ({candidate}):\n", df[candidate].value_counts())

        for candidate in ["patient_id", "patient", "Patient_ID"]:
            if candidate in df.columns:
                print(f"\nUnique patients in train: {df[candidate].nunique()}")

        if "comorbidities" in df.columns:
            print("\nSample comorbidities values:\n", df["comorbidities"].dropna().unique()[:15])

        for candidate in ["image_id", "filename", "image", "file_name"]:
            if candidate in df.columns:
                print(f"\nSample image filenames (column '{candidate}'):\n", df[candidate].head())

    print("\n>>> Copy the exact column names printed above into src/dataset.py and src/preprocess.py before continuing.")


if __name__ == "__main__":
    main()
