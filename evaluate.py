"""
Evaluate a trained checkpoint: per-class report, confusion matrix, ROC-AUC and 95% confidence
intervals (bootstrap over patients). Also saves predicted probabilities so two models can be
compared with compare.py.

Usage: python evaluate.py --model image_only [--run_name image_only_s1] [--split val|test]
"""
import argparse
import os
import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import BRSETDataset
from models import get_model
from preprocess import get_clinical_cols
from eval_stats import report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True,
                         choices=["image_only", "clinical_only", "simple_fusion", "cross_attention", "cross_attention_res"])
    parser.add_argument("--run_name", default=None, help="which run to evaluate (default: the model name)")
    parser.add_argument("--num_classes", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--n_boot", type=int, default=1000)
    args = parser.parse_args()
    run_name = args.run_name or args.model

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    clinical_cols = get_clinical_cols(os.path.join("outputs", "train_processed.csv"))
    ds = BRSETDataset(args.split, clinical_cols, load_images=(args.model != "clinical_only"))
    loader = DataLoader(ds, batch_size=args.batch_size)  # no shuffle: order matches ds.df

    model = get_model(args.model, len(ds.clinical_cols), args.num_classes).to(device)
    model.load_state_dict(torch.load(f"outputs/{run_name}_best.pt", map_location=device))
    model.eval()

    all_probs, all_labels = [], []
    with torch.no_grad():
        for img, clinical, label in loader:
            output = model(img.to(device), clinical.to(device))
            all_probs.append(torch.softmax(output, dim=1).cpu().numpy())
            all_labels.append(label.numpy())

    probs = np.concatenate(all_probs)
    labels = np.concatenate(all_labels)
    patient_ids = ds.df["patient_id"].values

    out_path = f"outputs/{run_name}_{args.split}_probs.npz"
    np.savez(out_path, probs=probs, labels=labels, patient_ids=patient_ids)

    print(f"\n{'=' * 60}")
    print(f"EVALUATION: {run_name} ({args.model}) on {args.split} set")
    print(f"{'=' * 60}\n")
    report(labels, probs, patient_ids, n_classes=args.num_classes, n_boot=args.n_boot)
    print(f"\n(saved predictions to {out_path} for compare.py)")


if __name__ == "__main__":
    main()
