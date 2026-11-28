"""
PyTorch Dataset for the pre-split structure:
dataset_split/{split}/images/ + outputs/{split}_processed.csv
"""
import os
import cv2
import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset


class BRSETDataset(Dataset):
    def __init__(self, split, clinical_cols, label_col="DR_ICDR",
                 image_col="image_id", image_size=224, transform=None,
                 data_dir="dataset_split", processed_dir="outputs", load_images=True):
        self.df = pd.read_csv(os.path.join(processed_dir, f"{split}_processed.csv"))
        self.image_dir = os.path.join(data_dir, split, "images")
        self.clinical_cols = [c for c in clinical_cols if c in self.df.columns]
        self.label_col = label_col
        self.image_col = image_col
        self.image_size = image_size
        self.transform = transform
        self.load_images = load_images

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        if not self.load_images:
            # clinical-only model ignores the image, so skip the slow disk read / resize
            clinical = torch.from_numpy(np.array(row[self.clinical_cols], dtype=np.float32))
            return torch.zeros(1), clinical, int(row[self.label_col])

        img_name = str(row[self.image_col])
        if not img_name.lower().endswith((".jpg", ".jpeg", ".png")):
            img_name += ".jpg"
        img_path = os.path.join(self.image_dir, img_name)

        img = cv2.imread(img_path)
        if img is None:
            raise FileNotFoundError(f"Could not read image: {img_path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.image_size, self.image_size))
        img = img.astype(np.float32) / 255.0
        img = torch.from_numpy(img).permute(2, 0, 1)

        if self.transform:
            img = self.transform(img)

        clinical = torch.from_numpy(np.array(row[self.clinical_cols], dtype=np.float32))

        label = int(row[self.label_col])

        return img, clinical, label
