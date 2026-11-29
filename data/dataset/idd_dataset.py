
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image


class IDDDataset(Dataset):

    def __init__(self, data_roots, split="train", image_size=(256, 256)):

        self.image_size = image_size
        self.samples = []

        for root in data_roots:
            root = Path(root)

            image_root = root / "leftImg8bit"
            mask_root = root / "gtFine"

            if root.name == "IDD_Segmentation":
                image_pattern = "*_leftImg8bit.png"
                image_suffix = "_leftImg8bit.png"

            elif root.name == "idd20kII":
                image_pattern = "*_leftImg8bit.jpg"
                image_suffix = "_leftImg8bit.jpg"

            else:
                raise ValueError(f"Unknown dataset: {root}")

            images = sorted(
                (image_root / split).rglob(image_pattern)
            )

            for image_path in images:
                relative_path = image_path.relative_to(image_root)

                mask_name = relative_path.name.replace(
                    image_suffix,
                    "_gtFine_labellevel3Ids.png"
                )

                mask_path = mask_root / relative_path.parent / mask_name

                if mask_path.exists():
                    self.samples.append((image_path, mask_path))

        if not self.samples:
            raise RuntimeError(
                f"No image-mask pairs found for split: {split}"
            )

        print(
            f"{split.upper()} dataset loaded: "
            f"{len(self.samples)} image-mask pairs"
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        image_path, mask_path = self.samples[index]

        # Load image and segmentation mask
        image = Image.open(image_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")

        # Resize image with bilinear interpolation
        image = image.resize(
            self.image_size,
            Image.Resampling.BILINEAR
        )

        # Resize mask with nearest-neighbour interpolation
        mask = mask.resize(
            self.image_size,
            Image.Resampling.NEAREST
        )

        # Convert image to PyTorch tensor
        image = np.array(image, dtype=np.float32) / 255.0
        image = torch.from_numpy(image).permute(2, 0, 1)

        # Normalize image using ImageNet statistics
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

        image = (image - mean) / std

        # Convert mask to integer class-ID tensor
        mask = np.array(mask, dtype=np.int64)
        mask = torch.from_numpy(mask)

        return image, mask
