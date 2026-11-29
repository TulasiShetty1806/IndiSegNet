
from torch.utils.data import DataLoader
from idd_dataset import IDDDataset

roots = [
    "data/idd/extracted/IDD_Segmentation",
    "data/idd/extracted/idd20kII"
]

train_dataset = IDDDataset(
    data_roots=roots,
    split="train"
)

val_dataset = IDDDataset(
    data_roots=roots,
    split="val"
)

train_loader = DataLoader(
    train_dataset,
    batch_size=2,
    shuffle=True
)

images, masks = next(iter(train_loader))

print("\nBATCH TEST RESULTS")
print("Image shape:", images.shape)
print("Mask shape:", masks.shape)
print("Image data type:", images.dtype)
print("Mask data type:", masks.dtype)
print("Unique mask IDs:", masks.unique().tolist())
