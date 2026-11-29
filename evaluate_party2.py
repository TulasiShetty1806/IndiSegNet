from pathlib import Path
import csv
import json
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from models.indisegnet import IndiSegNet
from data.dataset.idd_classes import IDD_CLASSES, NUM_CLASSES, IGNORE_INDEX


# --------------------------------------------------
# PATHS AND CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent

DATA_ROOT = (
    PROJECT_ROOT / "data" / "idd" / "extracted"
    / "IDD_Segmentation"
)

IMAGE_ROOT = DATA_ROOT / "leftImg8bit" / "val"
MASK_ROOT = DATA_ROOT / "gtFine" / "val"

SAMPLE_LIST = PROJECT_ROOT / "outputs" / "runs" / "validation_100_seed42.csv"

CHECKPOINT = Path(
    r"D:\INDISEGNET\Saved_Models\IndiSegNet_Party2_Best_26.87_mIoU.pt"
)

RESULTS_DIR = PROJECT_ROOT / "outputs" / "evaluation_party2"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cpu")
IMAGE_SIZE = (256, 256)


# --------------------------------------------------
# VALIDATE FILES
# --------------------------------------------------

for path in [SAMPLE_LIST, CHECKPOINT]:
    if not path.is_file():
        raise FileNotFoundError(f"Required file not found: {path}")


# --------------------------------------------------
# LOAD FIXED EVALUATION PAIRS
# --------------------------------------------------

samples = []

with SAMPLE_LIST.open("r", newline="", encoding="utf-8") as f:
    reader = csv.DictReader(f)

    for row in reader:
        image_path = IMAGE_ROOT / row["image_relative_path"]
        mask_path = MASK_ROOT / row["mask_relative_path"]

        if not image_path.is_file():
            raise FileNotFoundError(image_path)

        if not mask_path.is_file():
            raise FileNotFoundError(mask_path)

        samples.append((image_path, mask_path))

if len(samples) != 100:
    raise ValueError(f"Expected 100 samples, found {len(samples)}")

print("=" * 55)
print("INDISEGNET PARTY 2 - VALIDATION EVALUATION")
print("=" * 55)
print("Device:", DEVICE)
print("Number of classes:", NUM_CLASSES)
print("Ignore index:", IGNORE_INDEX)
print("Evaluation images:", len(samples))


# --------------------------------------------------
# LOAD MODEL AND CHECKPOINT
# --------------------------------------------------

checkpoint = torch.load(
    CHECKPOINT,
    map_location=DEVICE,
    weights_only=False
)

if checkpoint["num_classes"] != NUM_CLASSES:
    raise ValueError("Checkpoint class count does not match configuration")

if checkpoint["ignore_index"] != IGNORE_INDEX:
    raise ValueError("Checkpoint ignore index does not match configuration")

model = IndiSegNet(
    num_classes=NUM_CLASSES,
    pretrained=False
).to(DEVICE)

model.load_state_dict(
    checkpoint["model_state_dict"],
    strict=True
)

model.eval()

print("Checkpoint loaded successfully.")
print("Checkpoint epoch:", checkpoint["epoch"])


# --------------------------------------------------
# PREPROCESSING
# Same preprocessing as IDDDataset
# --------------------------------------------------

mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def load_sample(image_path, mask_path):

    image = Image.open(image_path).convert("RGB")
    mask = Image.open(mask_path).convert("L")

    image = image.resize(
        IMAGE_SIZE,
        Image.Resampling.BILINEAR
    )

    mask = mask.resize(
        IMAGE_SIZE,
        Image.Resampling.NEAREST
    )

    image = np.array(image, dtype=np.float32) / 255.0
    image = torch.from_numpy(image).permute(2, 0, 1)

    image = (image - mean) / std

    mask = np.array(mask, dtype=np.int64)
    mask = torch.from_numpy(mask)

    return image.unsqueeze(0), mask.unsqueeze(0)


# --------------------------------------------------
# EVALUATION
# --------------------------------------------------

confusion = torch.zeros(
    (NUM_CLASSES, NUM_CLASSES),
    dtype=torch.int64
)

criterion = torch.nn.CrossEntropyLoss(
    ignore_index=IGNORE_INDEX,
    reduction="sum"
)

total_loss = 0.0
total_valid_pixels = 0
total_inference_time = 0.0

print("\nStarting evaluation...\n")

with torch.inference_mode():

    for index, (image_path, mask_path) in enumerate(samples, start=1):

        image, target = load_sample(image_path, mask_path)

        image = image.to(DEVICE)
        target = target.to(DEVICE)

        start_time = time.perf_counter()

        logits = model(image)

        inference_time = time.perf_counter() - start_time
        total_inference_time += inference_time

        if logits.ndim != 4 or logits.shape[1] != NUM_CLASSES:
            raise ValueError(
                f"Unexpected model output shape: {tuple(logits.shape)}"
            )

        if logits.shape[-2:] != target.shape[-2:]:
            raise ValueError(
                f"Output and mask dimensions differ: "
                f"{tuple(logits.shape)} vs {tuple(target.shape)}"
            )

        loss = criterion(logits, target)

        valid = (
            (target != IGNORE_INDEX)
            & (target >= 0)
            & (target < NUM_CLASSES)
        )

        total_loss += loss.item()
        total_valid_pixels += valid.sum().item()

        prediction = torch.argmax(logits, dim=1)

        pred_valid = prediction[valid]
        target_valid = target[valid]

        encoded = target_valid * NUM_CLASSES + pred_valid

        confusion += torch.bincount(
            encoded.cpu(),
            minlength=NUM_CLASSES ** 2
        ).reshape(NUM_CLASSES, NUM_CLASSES)

        if index % 10 == 0 or index == len(samples):
            print(f"Processed {index}/{len(samples)} images")


# --------------------------------------------------
# METRICS
# --------------------------------------------------

cm = confusion.float()

tp = torch.diag(cm)
union = cm.sum(0) + cm.sum(1) - tp
denominator = cm.sum(0) + cm.sum(1)

iou = tp / union.clamp_min(1)
dice = 2 * tp / denominator.clamp_min(1)

present = union > 0

miou = iou[present].mean().item()
mean_dice = dice[present].mean().item()

pixel_accuracy = (
    tp.sum() / cm.sum().clamp_min(1)
).item()

average_loss = (
    total_loss / total_valid_pixels
    if total_valid_pixels > 0 else 0.0
)

average_latency = total_inference_time / len(samples)
fps = 1.0 / average_latency if average_latency > 0 else 0.0


# --------------------------------------------------
# PRINT RESULTS
# --------------------------------------------------

print("\n" + "=" * 55)
print("PARTY 2 EVALUATION RESULTS")
print("=" * 55)

print(f"Evaluation images : {len(samples)}")
print(f"mIoU              : {miou * 100:.2f}%")
print(f"Mean Dice         : {mean_dice * 100:.2f}%")
print(f"Pixel Accuracy    : {pixel_accuracy * 100:.2f}%")
print(f"Average Loss      : {average_loss:.6f}")
print(f"Average Latency   : {average_latency:.4f} seconds")
print(f"Inference FPS     : {fps:.2f}")

print("\nCLASS-WISE METRICS")
print("-" * 65)

class_rows = []

for class_id in range(NUM_CLASSES):

    class_name = IDD_CLASSES[class_id]

    iou_value = iou[class_id].item()
    dice_value = dice[class_id].item()

    print(
        f"{class_id:2d} | {class_name:45s} | "
        f"IoU: {iou_value * 100:7.2f}% | "
        f"Dice: {dice_value * 100:7.2f}%"
    )

    class_rows.append({
        "class_id": class_id,
        "class_name": class_name,
        "iou": iou_value,
        "dice": dice_value,
        "iou_percent": iou_value * 100,
        "dice_percent": dice_value * 100,
        "ground_truth_present": bool(union[class_id] > 0)
    })


# --------------------------------------------------
# SAVE REPORTS
# --------------------------------------------------

report = {
    "model": "IndiSegNet Party 2",
    "checkpoint": str(CHECKPOINT),
    "checkpoint_epoch": checkpoint["epoch"],
    "num_classes": NUM_CLASSES,
    "ignore_index": IGNORE_INDEX,
    "evaluation_split": "IDD validation subset",
    "number_of_images": len(samples),
    "sample_list": str(SAMPLE_LIST),
    "random_seed": 42,
    "metrics": {
        "miou": miou,
        "mean_dice": mean_dice,
        "pixel_accuracy": pixel_accuracy,
        "loss": average_loss,
        "average_latency_seconds": average_latency,
        "fps": fps
    },
    "class_metrics": class_rows
}

json_path = RESULTS_DIR / "party2_evaluation_report.json"

with json_path.open("w", encoding="utf-8") as f:
    json.dump(report, f, indent=4)

csv_path = RESULTS_DIR / "party2_class_metrics.csv"

with csv_path.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=class_rows[0].keys()
    )
    writer.writeheader()
    writer.writerows(class_rows)

print("\n" + "=" * 55)
print("EVALUATION COMPLETE")
print("=" * 55)
print("JSON report:", json_path)
print("Class metrics CSV:", csv_path)
