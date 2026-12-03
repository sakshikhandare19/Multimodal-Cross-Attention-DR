
"""
Diabetic Retinopathy Classification - Model Training

Supported models:
    image_only
    clinical_only
    simple_fusion
    cross_attention
    cross_attention_res

Examples:
    python train.py --model image_only
    python train.py --model clinical_only
    python train.py --model simple_fusion
    python train.py --model cross_attention
    python train.py --model cross_attention_res

Smoke test:
    python train.py --model image_only --limit 100 --epochs 1

Resume:
    python train.py --model image_only --resume
"""

import argparse
import os
import random
import time
import copy

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, WeightedRandomSampler
from sklearn.metrics import f1_score, accuracy_score

from dataset import BRSETDataset
from preprocess import get_clinical_cols
from models import get_model


# --------------------------------------------------
# 1. REPRODUCIBILITY
# --------------------------------------------------

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Improve reproducibility where supported.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# --------------------------------------------------
# 2. DEVICE SELECTION
# --------------------------------------------------

def get_device():

    if torch.cuda.is_available():
        device = torch.device("cuda")

    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")

    else:
        device = torch.device("cpu")

    return device


# --------------------------------------------------
# 3. CLASS WEIGHTS
# --------------------------------------------------

def get_class_weights(csv_path, label_col, num_classes):

    df = pd.read_csv(csv_path)

    labels = pd.to_numeric(df[label_col], errors="coerce")

    if labels.isna().any():
        raise ValueError("Invalid or missing labels in training CSV.")

    labels = labels.astype(int)

    if not labels.between(0, num_classes - 1).all():
        raise ValueError("Labels must be encoded from 0 to num_classes - 1.")

    counts = labels.value_counts().reindex(
        range(num_classes), fill_value=0
    )

    if (counts == 0).any():
        raise ValueError(
            f"Missing classes in training data: "
            f"{counts[counts == 0].index.tolist()}"
        )

    weights = 1.0 / counts.values

    weights = weights / weights.sum() * num_classes

    return torch.tensor(weights, dtype=torch.float32)


# --------------------------------------------------
# 4. DATASET VALIDATION
# --------------------------------------------------

def validate_labels(dataset, num_classes, split_name):

    if "DR_ICDR" not in dataset.df.columns:
        raise ValueError(
            f"DR_ICDR column missing in {split_name} dataset."
        )

    labels = pd.to_numeric(
        dataset.df["DR_ICDR"], errors="coerce"
    )

    if labels.isna().any():
        raise ValueError(
            f"Missing or invalid DR_ICDR labels in {split_name}."
        )

    labels = labels.astype(int)

    if not labels.between(0, num_classes - 1).all():
        raise ValueError(
            f"{split_name} labels must be between "
            f"0 and {num_classes - 1}."
        )

    dataset.df["DR_ICDR"] = labels


def validate_patient_splits(train_ds, val_ds):

    if "patient_id" not in train_ds.df.columns:
        raise ValueError("patient_id missing from training dataset.")

    if "patient_id" not in val_ds.df.columns:
        raise ValueError("patient_id missing from validation dataset.")

    train_ids = set(train_ds.df["patient_id"].dropna())
    val_ids = set(val_ds.df["patient_id"].dropna())

    overlap = train_ids.intersection(val_ids)

    if overlap:
        raise ValueError(
            f"Patient leakage detected: {len(overlap)} "
            "patients occur in both training and validation."
        )

    print("Patient-wise train/validation separation verified.")


def apply_stratified_limit(dataset, limit, seed, split_name):

    if len(dataset) <= limit:
        dataset.df = dataset.df.reset_index(drop=True)
        return

    labels = dataset.df["DR_ICDR"]
    classes = sorted(labels.unique())

    if limit < len(classes):
        raise ValueError(
            f"--limit must be at least {len(classes)} to include "
            "every DR grade in the stratified subset."
        )

    per_class = limit // len(classes)
    selected = []

    for class_id in classes:
        rows = dataset.df.loc[labels == class_id]
        sample_count = min(per_class, len(rows))
        selected.append(
            rows.sample(
                n=sample_count,
                random_state=seed + int(class_id)
            )
        )

    subset = pd.concat(selected)
    remaining = dataset.df.loc[~dataset.df.index.isin(subset.index)]
    extra_count = min(limit - len(subset), len(remaining))

    if extra_count:
        subset = pd.concat([
            subset,
            remaining.sample(n=extra_count, random_state=seed)
        ])

    dataset.df = subset.sample(
        frac=1,
        random_state=seed
    ).reset_index(drop=True)

    counts = dataset.df["DR_ICDR"].value_counts().sort_index()
    print(
        f"Stratified {split_name} subset: {len(dataset)} samples; "
        f"class counts {counts.to_dict()}"
    )


# --------------------------------------------------
# 5. TRAINING AND VALIDATION EPOCH
# --------------------------------------------------

def run_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device,
    train=True,
    log_every=10
):

    if len(loader) == 0:
        raise ValueError("DataLoader is empty.")

    if train:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    total = 0

    all_preds = []
    all_labels = []

    start = time.time()

    with torch.set_grad_enabled(train):

        for batch_idx, (img, clinical, label) in enumerate(loader):

            img = img.to(device)
            clinical = clinical.to(device)
            label = label.to(device).long()

            if train:
                optimizer.zero_grad(set_to_none=True)

            output = model(img, clinical)

            if output.ndim != 2:
                raise ValueError(
                    "Model output must have shape [batch_size, num_classes]."
                )

            if output.shape[1] != 5:
                pass

            loss = criterion(output, label)

            if train:
                loss.backward()
                optimizer.step()

            batch_size = label.size(0)

            total_loss += loss.item() * batch_size
            total += batch_size

            predictions = output.argmax(dim=1)

            all_preds.extend(
                predictions.detach().cpu().numpy()
            )

            all_labels.extend(
                label.detach().cpu().numpy()
            )

            if train and (batch_idx + 1) % log_every == 0:

                elapsed = time.time() - start

                rate = (batch_idx + 1) / max(elapsed, 1e-8)

                eta = (
                    len(loader) - batch_idx - 1
                ) / max(rate, 1e-8)

                print(
                    f"    Batch {batch_idx + 1}/{len(loader)} | "
                    f"Loss: {total_loss / total:.4f} | "
                    f"Speed: {rate:.2f} batches/sec | "
                    f"ETA: {eta / 60:.1f} min"
                )

    epoch_loss = total_loss / total

    epoch_accuracy = accuracy_score(
        all_labels, all_preds
    )

    epoch_f1 = f1_score(
        all_labels,
        all_preds,
        average="macro",
        zero_division=0
    )

    return epoch_loss, epoch_accuracy, epoch_f1


# --------------------------------------------------
# 6. CHECKPOINT SAVING
# --------------------------------------------------

def save_checkpoint(
    path,
    epoch,
    model,
    optimizer,
    best_val_f1,
    seed
):

    checkpoint = {

        "epoch": epoch,

        "model_state": model.state_dict(),

        "optimizer_state": optimizer.state_dict(),

        "best_val_f1": best_val_f1,

        "seed": seed,

        "python_rng_state": random.getstate(),

        "numpy_rng_state": np.random.get_state(),

        "torch_rng_state": torch.get_rng_state(),

        "cuda_rng_state": (
            torch.cuda.get_rng_state_all()
            if torch.cuda.is_available()
            else None
        )
    }

    torch.save(checkpoint, path)


# --------------------------------------------------
# 7. MAIN FUNCTION
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="BRSET Diabetic Retinopathy Training"
    )

    parser.add_argument(
        "--model",
        required=True,
        choices=[
            "image_only",
            "clinical_only",
            "simple_fusion",
            "cross_attention",
            "cross_attention_res"
        ]
    )

    parser.add_argument("--epochs", type=int, default=10)

    parser.add_argument("--batch_size", type=int, default=16)

    parser.add_argument("--lr", type=float, default=1e-4)

    parser.add_argument("--num_classes", type=int, default=5)

    parser.add_argument("--limit", type=int, default=None)

    parser.add_argument(
        "--imbalance",
        default="sampler",
        choices=["sampler", "weights", "both", "none"]
    )

    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--run_name", default=None)

    parser.add_argument("--resume", action="store_true")

    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("Epochs and batch size must be positive.")

    if args.lr <= 0:
        raise ValueError("Learning rate must be positive.")

    if args.num_classes != 5:
        raise ValueError(
            "This project currently expects five DR grading classes."
        )

    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be positive.")

    # --------------------------------------------------
    # SETUP
    # --------------------------------------------------

    set_seed(args.seed)

    run_name = args.run_name or f"{args.model}_s{args.seed}"

    os.makedirs("outputs", exist_ok=True)

    os.makedirs("outputs/checkpoints", exist_ok=True)

    os.makedirs("outputs/logs", exist_ok=True)

    device = get_device()

    print("\n" + "=" * 60)
    print("DIABETIC RETINOPATHY MODEL TRAINING")
    print("=" * 60)

    print(f"Model: {args.model}")
    print(f"Run name: {run_name}")
    print(f"Seed: {args.seed}")
    print(f"Device: {device}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.lr}")
    print(f"Imbalance strategy: {args.imbalance}")

    # --------------------------------------------------
    # DATASET PATHS
    # --------------------------------------------------

    train_csv = os.path.join(
        "outputs", "train_processed.csv"
    )

    if not os.path.exists(train_csv):
        raise FileNotFoundError(
            f"Processed training CSV not found: {train_csv}"
        )

    clinical_cols = get_clinical_cols(train_csv)

    use_images = args.model != "clinical_only"

    train_ds = BRSETDataset(
        "train",
        clinical_cols,
        load_images=use_images
    )

    val_ds = BRSETDataset(
        "val",
        clinical_cols,
        load_images=use_images
    )

    validate_labels(
        train_ds, args.num_classes, "training"
    )

    validate_labels(
        val_ds, args.num_classes, "validation"
    )

    validate_patient_splits(train_ds, val_ds)

    # --------------------------------------------------
    # SMOKE TEST
    # --------------------------------------------------

    if args.limit is not None:

        val_limit = max(20, args.limit // 5)

        apply_stratified_limit(
            train_ds, args.limit, args.seed, "training"
        )
        apply_stratified_limit(
            val_ds, val_limit, args.seed, "validation"
        )

        print(
            f"SMOKE TEST: {len(train_ds)} training / "
            f"{len(val_ds)} validation samples"
        )

    if len(train_ds) == 0 or len(val_ds) == 0:
        raise ValueError("Training or validation dataset is empty.")

    # --------------------------------------------------
    # CLASS IMBALANCE
    # --------------------------------------------------

    train_labels = train_ds.df["DR_ICDR"].values

    class_counts = np.bincount(
        train_labels,
        minlength=args.num_classes
    )

    print("\nTraining class distribution:")

    for class_id, count in enumerate(class_counts):
        print(f"Grade {class_id}: {count}")

    if (class_counts == 0).any():
        raise ValueError(
            "At least one DR grade is missing from training data."
        )

    sample_weights = (
        1.0 / class_counts[train_labels]
    )

    sampler = WeightedRandomSampler(
        weights=torch.as_tensor(
            sample_weights,
            dtype=torch.double
        ),
        num_samples=len(sample_weights),
        replacement=True,
        generator=torch.Generator().manual_seed(args.seed)
    )

    generator = torch.Generator()
    generator.manual_seed(args.seed)

    if args.imbalance in ("sampler", "both"):

        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            sampler=sampler,
            generator=generator,
            num_workers=0
        )

    else:

        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            generator=generator,
            num_workers=0
        )

    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0
    )

    # --------------------------------------------------
    # MODEL
    # --------------------------------------------------

    clinical_dim = len(clinical_cols)

    print(f"\nClinical feature dimension: {clinical_dim}")

    print(f"Clinical columns: {clinical_cols}")

    model = get_model(
        args.model,
        clinical_dim,
        args.num_classes
    ).to(device)

    # --------------------------------------------------
    # LOSS AND OPTIMIZER
    # --------------------------------------------------

    class_weights = get_class_weights(
        train_csv,
        "DR_ICDR",
        args.num_classes
    ).to(device)

    if args.imbalance in ("weights", "both"):

        criterion = nn.CrossEntropyLoss(
            weight=class_weights
        )

    else:

        criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr
    )

    # --------------------------------------------------
    # CHECKPOINT PATHS
    # --------------------------------------------------

    checkpoint_path = os.path.join(
        "outputs", "checkpoints",
        f"{run_name}_checkpoint.pt"
    )

    best_model_path = os.path.join(
        "outputs",
        f"{run_name}_best.pt"
    )

    metrics_path = os.path.join(
        "outputs", "logs",
        f"{run_name}_metrics.csv"
    )

    best_val_f1 = -1.0

    start_epoch = 0

    # --------------------------------------------------
    # RESUME TRAINING
    # --------------------------------------------------

    if args.resume and os.path.exists(checkpoint_path):

        checkpoint = torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=False
        )

        model.load_state_dict(
            checkpoint["model_state"]
        )

        optimizer.load_state_dict(
            checkpoint["optimizer_state"]
        )

        start_epoch = checkpoint["epoch"] + 1

        best_val_f1 = checkpoint.get(
            "best_val_f1", -1.0
        )

        if "python_rng_state" in checkpoint:
            random.setstate(
                checkpoint["python_rng_state"]
            )

        if "numpy_rng_state" in checkpoint:
            np.random.set_state(
                checkpoint["numpy_rng_state"]
            )

        if "torch_rng_state" in checkpoint:
            torch.set_rng_state(
                checkpoint["torch_rng_state"].cpu()
            )

        if (
            torch.cuda.is_available()
            and checkpoint.get("cuda_rng_state") is not None
        ):
            torch.cuda.set_rng_state_all(
                checkpoint["cuda_rng_state"]
            )

        print(
            f"\nResumed from epoch {start_epoch + 1}"
        )

    elif args.resume:

        print(
            "No checkpoint found. Starting fresh training."
        )

    # --------------------------------------------------
    # TRAINING LOOP
    # --------------------------------------------------

    history = []

    if os.path.exists(metrics_path) and start_epoch > 0:

        history = pd.read_csv(
            metrics_path
        ).to_dict("records")

    for epoch in range(start_epoch, args.epochs):

        print("\n" + "-" * 60)

        print(
            f"EPOCH {epoch + 1}/{args.epochs}"
        )

        print("-" * 60)

        epoch_start = time.time()

        train_loss, train_acc, train_f1 = run_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            train=True
        )

        val_loss, val_acc, val_f1 = run_epoch(
            model,
            val_loader,
            criterion,
            optimizer,
            device,
            train=False
        )

        epoch_time = time.time() - epoch_start

        print("\nRESULTS")

        print(f"Train Loss: {train_loss:.4f}")

        print(f"Train Accuracy: {train_acc:.4f}")

        print(f"Train Macro-F1: {train_f1:.4f}")

        print(f"Validation Loss: {val_loss:.4f}")

        print(f"Validation Accuracy: {val_acc:.4f}")

        print(f"Validation Macro-F1: {val_f1:.4f}")

        print(f"Epoch time: {epoch_time / 60:.2f} minutes")

        # --------------------------------------------------
        # SAVE BEST MODEL
        # --------------------------------------------------

        if val_f1 > best_val_f1:

            best_val_f1 = val_f1

            torch.save(
                model.state_dict(),
                best_model_path
            )

            print(
                f"\nNew best model saved! "
                f"Validation Macro-F1: {best_val_f1:.4f}"
            )

        # --------------------------------------------------
        # SAVE CHECKPOINT
        # --------------------------------------------------

        save_checkpoint(
            checkpoint_path,
            epoch,
            model,
            optimizer,
            best_val_f1,
            args.seed
        )

        # --------------------------------------------------
        # SAVE METRICS
        # --------------------------------------------------

        history.append({

            "epoch": epoch + 1,

            "model": args.model,

            "seed": args.seed,

            "train_loss": train_loss,

            "train_accuracy": train_acc,

            "train_macro_f1": train_f1,

            "val_loss": val_loss,

            "val_accuracy": val_acc,

            "val_macro_f1": val_f1,

            "epoch_time_seconds": epoch_time

        })

        pd.DataFrame(history).to_csv(
            metrics_path,
            index=False
        )

    # --------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------

    print("\n" + "=" * 60)

    print("TRAINING COMPLETED")

    print("=" * 60)

    print(f"Model: {args.model}")

    print(f"Best Validation Macro-F1: {best_val_f1:.4f}")

    print(f"Best model: {best_model_path}")

    print(f"Checkpoint: {checkpoint_path}")

    print(f"Metrics CSV: {metrics_path}")

    print("\nNote: Final test evaluation must be performed")
    print("separately using the selected best checkpoint.")

    print("=" * 60)


if __name__ == "__main__":

    main()
