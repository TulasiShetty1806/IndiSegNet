
import argparse
import csv
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from data.dataset.idd_dataset import IDDDataset
from data.dataset.idd_classes import NUM_CLASSES, IGNORE_INDEX
from models.indisegnet import IndiSegNet
from metrics import confusion_matrix, scores_from_confusion


# Dataset locations
DATA_ROOTS = [
    "data/idd/extracted/IDD_Segmentation",
    "data/idd/extracted/idd20kII"
]

IMAGE_SIZE = (256, 256)


def run_epoch(model, loader, optimizer, device, train=True):

    model.train(train)

    loss_fn = torch.nn.CrossEntropyLoss(
        ignore_index=IGNORE_INDEX
    )

    total_loss = 0.0
    total_samples = 0

    total_cm = torch.zeros(
        (NUM_CLASSES, NUM_CLASSES),
        dtype=torch.int64
    )

    with torch.set_grad_enabled(train):

        for images, masks in tqdm(loader, leave=False):

            images = images.to(device)
            masks = masks.to(device)

            # Forward pass
            logits = model(images)

            # Calculate segmentation loss
            loss = loss_fn(logits, masks)

            if train:

                # Clear previous gradients
                optimizer.zero_grad(set_to_none=True)

                # Backpropagation
                loss.backward()

                # Update model weights
                optimizer.step()

            total_loss += loss.item() * images.size(0)
            total_samples += images.size(0)

            # Predictions for evaluation
            predictions = logits.argmax(dim=1)

            batch_cm = confusion_matrix(
                predictions.detach().cpu(),
                masks.detach().cpu(),
                NUM_CLASSES,
                IGNORE_INDEX
            )

            total_cm += batch_cm

    results = scores_from_confusion(total_cm)

    results["loss"] = total_loss / max(total_samples, 1)

    return results


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)

    parser.add_argument("--pretrained", action="store_true")

    parser.add_argument("--num-workers", type=int, default=0)

    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)

    args = parser.parse_args()

    # Select CPU or GPU
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)
    print("Number of classes:", NUM_CLASSES)
    print("Ignore index:", IGNORE_INDEX)

    # Load datasets
    train_dataset = IDDDataset(
        data_roots=DATA_ROOTS,
        split="train",
        image_size=IMAGE_SIZE
    )

    val_dataset = IDDDataset(
        data_roots=DATA_ROOTS,
        split="val",
        image_size=IMAGE_SIZE
    )

    # Optional subsets for small test runs
    if args.max_train_samples is not None:
        train_dataset = Subset(
            train_dataset,
            range(min(args.max_train_samples, len(train_dataset)))
        )

    if args.max_val_samples is not None:
        val_dataset = Subset(
            val_dataset,
            range(min(args.max_val_samples, len(val_dataset)))
        )

    print("Training samples:", len(train_dataset))
    print("Validation samples:", len(val_dataset))

    # Create DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda")
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda")
    )

    # Initialize IndiSegNet
    model = IndiSegNet(
        num_classes=NUM_CLASSES,
        pretrained=args.pretrained
    ).to(device)

    # Adam optimizer
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr
    )

    # Output directories
    checkpoint_dir = Path("outputs/checkpoints")
    run_dir = Path("outputs/runs")

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)

    history_path = run_dir / "history.csv"

    best_miou = -1.0

    # Training history
    fieldnames = [
        "epoch",
        "train_loss",
        "train_miou",
        "val_loss",
        "val_miou",
        "val_mean_dice",
        "val_pixel_accuracy"
    ]

    with open(history_path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        for epoch in range(1, args.epochs + 1):

            print(f"\nEpoch {epoch}/{args.epochs}")

            # Training
            train_results = run_epoch(
                model,
                train_loader,
                optimizer,
                device,
                train=True
            )

            # Validation
            val_results = run_epoch(
                model,
                val_loader,
                optimizer,
                device,
                train=False
            )

            row = {
                "epoch": epoch,
                "train_loss": train_results["loss"],
                "train_miou": train_results["miou"],
                "val_loss": val_results["loss"],
                "val_miou": val_results["miou"],
                "val_mean_dice": val_results["mean_dice"],
                "val_pixel_accuracy": val_results["pixel_accuracy"]
            }

            writer.writerow(row)
            file.flush()

            print("\nEpoch results:")
            for key, value in row.items():
                print(f"{key}: {value}")

            # Save model state
            state = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "num_classes": NUM_CLASSES,
                "ignore_index": IGNORE_INDEX,
                "pretrained": args.pretrained,
                "val_metrics": val_results
            }

            # Latest checkpoint
            torch.save(
                state,
                checkpoint_dir / "latest.pt"
            )

            # Best checkpoint
            if val_results["miou"] > best_miou:

                best_miou = val_results["miou"]

                torch.save(
                    state,
                    checkpoint_dir / "best.pt"
                )

                print("New best model saved!")

    print("\nTraining completed.")
    print("Best validation mIoU:", best_miou)


if __name__ == "__main__":
    main()
