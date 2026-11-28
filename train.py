"""
Step 3+: Train any of the four models.
Usage: python train.py --model image_only
       python train.py --model clinical_only
       python train.py --model simple_fusion
       python train.py --model cross_attention
"""
import argparse
import random
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
import numpy as np
import pandas as pd
import os
from sklearn.metrics import f1_score

from dataset import BRSETDataset
from preprocess import get_clinical_cols
from models import get_model

def get_class_weights(csv_path, label_col, num_classes):
    df = pd.read_csv(csv_path)
    counts = df[label_col].value_counts().sort_index()
    counts = counts.reindex(range(num_classes), fill_value=1)
    weights = 1.0 / counts.values
    weights = weights / weights.sum() * num_classes
    return torch.tensor(weights, dtype=torch.float32)


def run_epoch(model, loader, criterion, optimizer, device, train=True, log_every=10):
    model.train() if train else model.eval()
    total_loss, correct, total = 0, 0, 0
    all_preds, all_labels = [], []
    num_batches = len(loader)
    start = time.time()

    with torch.set_grad_enabled(train):
        for batch_idx, (img, clinical, label) in enumerate(loader):
            img, clinical, label = img.to(device), clinical.to(device), label.to(device)

            if train:
                optimizer.zero_grad()

            output = model(img, clinical)
            loss = criterion(output, label)

            if train:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * label.size(0)
            correct += (output.argmax(1) == label).sum().item()
            total += label.size(0)
            all_preds.extend(output.argmax(1).cpu().numpy())
            all_labels.extend(label.cpu().numpy())

            if train and (batch_idx + 1) % log_every == 0:
                elapsed = time.time() - start
                rate = (batch_idx + 1) / elapsed
                eta = (num_batches - batch_idx - 1) / rate if rate > 0 else 0
                print(f"    batch {batch_idx+1}/{num_batches} | "
                      f"running loss: {total_loss/total:.4f} | "
                      f"{rate:.2f} batches/sec | ETA this epoch: {eta/60:.1f} min")

    macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    return total_loss / total, correct / total, macro_f1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True,
                         choices=["image_only", "clinical_only", "simple_fusion", "cross_attention", "cross_attention_res"])
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num_classes", type=int, default=5)
    parser.add_argument("--limit", type=int, default=None,
                         help="use only first N training samples, for a fast smoke test")
    parser.add_argument("--imbalance", default="sampler",
                         choices=["sampler", "weights", "both", "none"],
                         help="how to handle class imbalance. Use ONE mechanism: 'both' double-corrects "
                              "(that is what the first image_only and clinical_only runs did)")
    parser.add_argument("--seed", type=int, default=42,
                         help="random seed (initialisation, shuffling, oversampling)")
    parser.add_argument("--run_name", default=None,
                         help="name for output files, e.g. image_only_s1. Default: the model name. "
                              "Use <model>_s<seed> so repeated runs don't overwrite each other.")
    parser.add_argument("--resume", action="store_true",
                         help="resume from the last saved checkpoint for this model, if one exists")
    args = parser.parse_args()
    run_name = args.run_name or args.model

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    print(f"Run: {run_name} | model: {args.model} | seed: {args.seed}")

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")  # Apple Silicon GPU — much faster than CPU on M1/M2/M3 Macs
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")

    clinical_cols = get_clinical_cols(os.path.join("outputs", "train_processed.csv"))
    use_images = args.model != "clinical_only"
    train_ds = BRSETDataset("train", clinical_cols, load_images=use_images)
    val_ds = BRSETDataset("val", clinical_cols, load_images=use_images)

    if args.limit:
        train_ds.df = train_ds.df.iloc[:args.limit].reset_index(drop=True)
        val_ds.df = val_ds.df.iloc[:max(20, args.limit // 5)].reset_index(drop=True)
        print(f"SMOKE TEST MODE: using only {len(train_ds)} train / {len(val_ds)} val samples")

    # oversample minority DR grades so the model actually sees grade 1 and 3 often enough to learn them
    train_labels = train_ds.df["DR_ICDR"].values
    class_sample_counts = np.bincount(train_labels, minlength=args.num_classes)
    class_sample_counts = np.where(class_sample_counts == 0, 1, class_sample_counts)  # avoid div by zero
    sample_weights = 1.0 / class_sample_counts[train_labels]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

    if args.imbalance in ("sampler", "both"):
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler)
    else:
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    print(f"Imbalance strategy: {args.imbalance}")
    val_loader = DataLoader(val_ds, batch_size=args.batch_size)

    clinical_dim = len(train_ds.clinical_cols)
    print(f"Clinical feature dim: {clinical_dim} -> columns used: {train_ds.clinical_cols}")

    model = get_model(args.model, clinical_dim, args.num_classes).to(device)

    class_weights = get_class_weights(
        os.path.join("outputs", "train_processed.csv"), "DR_ICDR", args.num_classes
    ).to(device)
    if args.imbalance in ("weights", "both"):
        criterion = nn.CrossEntropyLoss(weight=class_weights)
    else:
        criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    checkpoint_path = f"outputs/{run_name}_checkpoint.pt"
    best_val_f1 = -1.0
    start_epoch = 0

    if args.resume and os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        start_epoch = checkpoint["epoch"] + 1
        best_val_f1 = checkpoint.get("best_val_f1", -1.0)
        print(f"Resumed from checkpoint: starting at epoch {start_epoch+1}, "
              f"best val macro-F1 so far: {best_val_f1:.4f}")

    os.makedirs("outputs", exist_ok=True)
    for epoch in range(start_epoch, args.epochs):
        train_loss, train_acc, train_f1 = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
        val_loss, val_acc, val_f1 = run_epoch(model, val_loader, criterion, optimizer, device, train=False)

        print(f"Epoch {epoch+1}/{args.epochs} | "
              f"Train loss: {train_loss:.4f} acc: {train_acc:.4f} | "
              f"Val loss: {val_loss:.4f} acc: {val_acc:.4f} macro-F1: {val_f1:.4f}")

        # "best" = highest macro-F1 (treats every DR grade equally), NOT accuracy:
        # accuracy rewards always guessing "no DR" because ~93% of images are grade 0
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save(model.state_dict(), f"outputs/{run_name}_best.pt")
            print(f"  -> saved new best model (val macro-F1={val_f1:.4f})")

        # full checkpoint after every epoch so training can resume from here
        torch.save({
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "best_val_f1": best_val_f1,
        }, checkpoint_path)

    print(f"\nTraining complete. Best val macro-F1: {best_val_f1:.4f}")


if __name__ == "__main__":
    main()
