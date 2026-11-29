
import time
import torch
import numpy as np
import matplotlib.pyplot as plt
import torch.nn.functional as F

from pathlib import Path
from PIL import Image
from matplotlib.colors import ListedColormap
from models.indisegnet import IndiSegNet

# ==========================================
# PATHS
# ==========================================

IMAGE_PATH = Path(
    r"D:\INDISEGNET\indisegnet_starter\data\idd\extracted\IDD_Segmentation\leftImg8bit\val\119\035471_leftImg8bit.png"
)

MASK_PATH = Path(
    r"D:\INDISEGNET\indisegnet_starter\data\idd\extracted\IDD_Segmentation\gtFine\val\119\035471_gtFine_labellevel3Ids.png"
)

CHECKPOINT_PATH = Path(
    r"D:\INDISEGNET\Saved_Models\IndiSegNet_Party2_Best_26.87_mIoU.pt"
)

OUTPUT_DIR = Path(r"D:\INDISEGNET\Results")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================
# VERIFY INPUT FILES
# ==========================================

if not IMAGE_PATH.exists():
    raise FileNotFoundError(f"Validation image not found: {IMAGE_PATH}")

if not MASK_PATH.exists():
    raise FileNotFoundError(f"Ground truth mask not found: {MASK_PATH}")

if not CHECKPOINT_PATH.exists():
    raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT_PATH}")

print("Validation image and mask verified.")

# ==========================================
# LOAD IMAGE AND GROUND TRUTH
# ==========================================

print("Loading validation image and ground truth...")

image = Image.open(IMAGE_PATH).convert("RGB")
ground_truth_image = Image.open(MASK_PATH).convert("L")

original_size = image.size

# ==========================================
# PREPROCESSING — SAME AS TRAINING
# ==========================================

resized = image.resize(
    (256, 256),
    Image.Resampling.BILINEAR
)

image_array = np.array(resized, dtype=np.float32) / 255.0

tensor = torch.from_numpy(image_array).permute(2, 0, 1)

mean = torch.tensor(
    [0.485, 0.456, 0.406]
).view(3, 1, 1)

std = torch.tensor(
    [0.229, 0.224, 0.225]
).view(3, 1, 1)

tensor = ((tensor - mean) / std).unsqueeze(0)

# ==========================================
# LOAD MODEL AND CHECKPOINT
# ==========================================

print("Loading IndiSegNet checkpoint on CPU...")

torch.set_num_threads(6)

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location="cpu",
    weights_only=False
)

model = IndiSegNet(
    num_classes=26,
    pretrained=False
)

model.load_state_dict(
    checkpoint["model_state_dict"],
    strict=True
)

model.eval()

print("Checkpoint loaded successfully.")
print("Checkpoint epoch:", checkpoint["epoch"])
print("Number of classes:", checkpoint["num_classes"])

# ==========================================
# CPU INFERENCE
# ==========================================

print("Running CPU inference...")

with torch.inference_mode():
    start = time.perf_counter()
    logits = model(tensor)
    inference_time = time.perf_counter() - start

print("Raw model output shape:", tuple(logits.shape))

# ==========================================
# GENERATE SEGMENTATION PREDICTION
# ==========================================

logits = F.interpolate(
    logits,
    size=(256, 256),
    mode="bilinear",
    align_corners=False
)

prediction = torch.argmax(
    logits,
    dim=1
)[0].numpy().astype(np.uint8)

# Resize class map to original image dimensions
prediction_image = Image.fromarray(prediction).resize(
    original_size,
    Image.Resampling.NEAREST
)

prediction = np.array(prediction_image)

ground_truth = np.array(ground_truth_image)

# ==========================================
# BUILD VISUALIZATION PALETTE
# ==========================================

cmap_a = plt.get_cmap("tab20")
cmap_b = plt.get_cmap("tab20b")

palette = [
    cmap_a(i)[:3] for i in range(20)
] + [
    cmap_b(i)[:3] for i in range(6)
]

# Ignore index displayed in black
palette.append((0, 0, 0))

class_cmap = ListedColormap(palette)

# ==========================================
# VISUALIZE RESULTS
# ==========================================

fig, axes = plt.subplots(
    1, 3,
    figsize=(18, 7)
)

axes[0].imshow(image)
axes[0].set_title(
    "Original IDD Validation Image",
    fontsize=13
)

axes[1].imshow(
    ground_truth,
    cmap=class_cmap,
    vmin=0,
    vmax=26
)

axes[1].set_title(
    "Ground Truth",
    fontsize=13
)

axes[2].imshow(
    prediction,
    cmap=class_cmap,
    vmin=0,
    vmax=26
)

axes[2].set_title(
    "IndiSegNet Prediction",
    fontsize=13
)

for ax in axes:
    ax.axis("off")

fig.suptitle(
    "IndiSegNet — Party 2 | Validation Image 035471",
    fontsize=16
)

plt.tight_layout()

# ==========================================
# SAVE OUTPUT
# ==========================================

output_path = (
    OUTPUT_DIR /
    "IndiSegNet_035471_Validation_Prediction.png"
)

plt.savefig(
    output_path,
    dpi=150,
    bbox_inches="tight"
)

plt.close()

# ==========================================
# INFERENCE SUMMARY
# ==========================================

print("\n========== VALIDATION INFERENCE RESULTS ==========")

print("Image ID: 035471")
print("Dataset split: Validation")
print("Original image size:", original_size)
print("Prediction size:", prediction.shape)
print("Inference latency:", round(inference_time, 4), "seconds")
print("Predicted classes:", np.unique(prediction).tolist())
print("Output saved:", output_path)

print("\nVALIDATION IMAGE INFERENCE COMPLETED SUCCESSFULLY!")
