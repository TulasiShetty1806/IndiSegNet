import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from models.indisegnet import IndiSegNet
from data.dataset.idd_classes import IDD_CLASSES, NUM_CLASSES, IGNORE_INDEX


ROOT = Path(__file__).resolve().parent
CHECKPOINT = Path(r"D:\INDISEGNET\Saved_Models\IndiSegNet_Party2_Best_26.87_mIoU.pt")
CSV_PATH = ROOT / "outputs" / "runs" / "validation_100_seed42.csv"
OUTPUT_DIR = ROOT / "outputs" / "robustness_party2"

IMAGE_SIZE = (256, 256)
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
SEED = 42


def load_pairs():
    pairs = []
    with CSV_PATH.open("r", encoding="utf-8-sig") as f:
        import csv
        reader = csv.DictReader(f)
        for row in reader:
            image_path = ROOT / "data" / "idd" / "extracted" / "IDD_Segmentation" / "leftImg8bit" / "val" / row["image_relative_path"]
            mask_path = ROOT / "data" / "idd" / "extracted" / "IDD_Segmentation" / "gtFine" / "val" / row["mask_relative_path"]

            if not image_path.is_file() or not mask_path.is_file():
                raise FileNotFoundError(
                    f"Missing validation pair:\n{image_path}\n{mask_path}"
                )
            pairs.append((image_path, mask_path))

    if not pairs:
        raise RuntimeError("No validation pairs found in CSV.")

    return pairs


def load_image_and_mask(image_path, mask_path):
    image = Image.open(image_path).convert("RGB")
    mask = Image.open(mask_path).convert("L")

    image = image.resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
    mask = mask.resize(IMAGE_SIZE, Image.Resampling.NEAREST)

    rgb = np.asarray(image, dtype=np.uint8).copy()
    target = torch.from_numpy(np.asarray(mask, dtype=np.int64).copy())

    return rgb, target


def corrupt_image(rgb, condition, rng):
    image = rgb.astype(np.float32).copy()
    h, w = image.shape[:2]

    if condition == "gaussian_noise":
        noise = rng.normal(0, 18, image.shape)
        image = np.clip(image + noise, 0, 255)

    elif condition == "blur":
        image = cv2.GaussianBlur(image, (7, 7), 1.5)

    elif condition == "rain":
        overlay = image.copy()
        for _ in range(100):
            x = int(rng.integers(0, w))
            y = int(rng.integers(0, h))
            end_x = min(w - 1, x + 3)
            end_y = min(h - 1, y + 10)
            cv2.line(
                overlay,
                (x, y),
                (end_x, end_y),
                (220, 220, 220),
                1
            )
        image = cv2.addWeighted(image, 0.82, overlay, 0.18, 0)

    elif condition == "occlusion":
        y1, y2 = int(h * 0.35), int(h * 0.60)
        x1, x2 = int(w * 0.35), int(w * 0.60)
        image[y1:y2, x1:x2] = 0

    return np.clip(image, 0, 255).astype(np.uint8)


def prepare_tensor(rgb, device):
    image = rgb.astype(np.float32) / 255.0
    image = (image - MEAN) / STD
    tensor = torch.from_numpy(image.transpose(2, 0, 1).copy())
    return tensor.unsqueeze(0).to(device)


def update_confusion_matrix(cm, prediction, target):
    prediction = prediction.reshape(-1).to(torch.int64)
    target = target.reshape(-1).to(torch.int64)

    valid = (
        (target != IGNORE_INDEX)
        & (target >= 0)
        & (target < NUM_CLASSES)
    )

    prediction = prediction[valid]
    target = target[valid]

    encoded = target * NUM_CLASSES + prediction
    cm += torch.bincount(
        encoded,
        minlength=NUM_CLASSES * NUM_CLASSES
    ).reshape(NUM_CLASSES, NUM_CLASSES)


def calculate_metrics(cm):
    cm = cm.to(torch.float64)

    tp = torch.diag(cm)
    gt_count = cm.sum(dim=1)
    pred_count = cm.sum(dim=0)
    union = gt_count + pred_count - tp

    iou = tp / union.clamp_min(1)
    dice = 2 * tp / (gt_count + pred_count).clamp_min(1)
    pixel_accuracy = tp.sum() / cm.sum().clamp_min(1)

    present = union > 0

    return {
        "miou": float(iou[present].mean()),
        "mean_dice": float(dice[present].mean()),
        "pixel_accuracy": float(pixel_accuracy),
        "class_iou": {
            IDD_CLASSES[i]: float(iou[i])
            for i in range(NUM_CLASSES)
        },
        "class_dice": {
            IDD_CLASSES[i]: float(dice[i])
            for i in range(NUM_CLASSES)
        },
        "class_gt_pixels": {
            IDD_CLASSES[i]: int(gt_count[i])
            for i in range(NUM_CLASSES)
        }
    }


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    if not CHECKPOINT.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT}")

    if not CSV_PATH.is_file():
        raise FileNotFoundError(f"Validation CSV not found: {CSV_PATH}")

    device = torch.device("cpu")
    torch.set_num_threads(6)

    print("=" * 55)
    print("INDISEGNET PARTY 2 - ROBUSTNESS EVALUATION")
    print("=" * 55)
    print("Device:", device)
    print("Checkpoint:", CHECKPOINT.name)

    checkpoint = torch.load(
        CHECKPOINT,
        map_location=device,
        weights_only=False
    )

    if checkpoint["num_classes"] != NUM_CLASSES:
        raise ValueError("Checkpoint class count does not match IDD mapping.")

    if checkpoint["ignore_index"] != IGNORE_INDEX:
        raise ValueError("Checkpoint ignore index does not match configuration.")

    model = IndiSegNet(num_classes=NUM_CLASSES, pretrained=False).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()

    pairs = load_pairs()
    print("Validation images:", len(pairs))
    print("Classes:", NUM_CLASSES)
    print("Ignore index:", IGNORE_INDEX)

    conditions = [
        "clean",
        "gaussian_noise",
        "blur",
        "rain",
        "occlusion"
    ]

    results = {}

    for condition in conditions:
        print(f"\nEvaluating condition: {condition}")

        cm = torch.zeros(
            (NUM_CLASSES, NUM_CLASSES),
            dtype=torch.int64
        )

        total_latency = 0.0

        for index, (image_path, mask_path) in enumerate(pairs):
            rgb, target = load_image_and_mask(image_path, mask_path)

            if condition != "clean":
                rng = np.random.default_rng(SEED + index)
                rgb = corrupt_image(rgb, condition, rng)

            input_tensor = prepare_tensor(rgb, device)
            target = target.unsqueeze(0)

            start = time.perf_counter()

            with torch.inference_mode():
                logits = model(input_tensor)
                prediction = logits.argmax(dim=1).cpu()

            total_latency += time.perf_counter() - start
            update_confusion_matrix(cm, prediction, target)

            if (index + 1) % 20 == 0 or index + 1 == len(pairs):
                print(f"  Processed {index + 1}/{len(pairs)}")

        metrics = calculate_metrics(cm)
        metrics["average_forward_latency_seconds"] = (
            total_latency / len(pairs)
        )
        metrics["forward_fps"] = (
            1.0 / metrics["average_forward_latency_seconds"]
        )

        results[condition] = metrics

        print(f"  mIoU: {metrics['miou'] * 100:.2f}%")
        print(f"  Mean Dice: {metrics['mean_dice'] * 100:.2f}%")
        print(f"  Pixel accuracy: {metrics['pixel_accuracy'] * 100:.2f}%")
        print(
            "  Average forward latency:",
            f"{metrics['average_forward_latency_seconds']:.4f} seconds"
        )

    clean_miou = results["clean"]["miou"]

    for condition in conditions:
        results[condition]["miou_change_vs_clean_percentage_points"] = (
            results[condition]["miou"] - clean_miou
        ) * 100

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    report_path = OUTPUT_DIR / "party2_robustness_report.json"
    report_path.write_text(
        json.dumps(results, indent=2),
        encoding="utf-8"
    )

    print("\n" + "=" * 55)
    print("ROBUSTNESS SUMMARY")
    print("=" * 55)

    for condition in conditions:
        result = results[condition]
        print(
            f"{condition:18s} "
            f"mIoU={result['miou'] * 100:6.2f}%  "
            f"Change={result['miou_change_vs_clean_percentage_points']:+6.2f} pp"
        )

    print("\nReport saved to:")
    print(report_path)


if __name__ == "__main__":
    main()


