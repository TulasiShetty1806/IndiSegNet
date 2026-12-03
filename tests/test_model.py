import sys
from pathlib import Path

# Add project root to Python import path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import torch
from models.indisegnet import IndiSegNet


def test_model_forward():

    model = IndiSegNet(
        num_classes=26,
        pretrained=False
    )

    model.eval()

    dummy_input = torch.randn(1, 3, 256, 256)

    with torch.no_grad():
        output = model(dummy_input)

    assert output.shape == (1, 26, 256, 256)

    print("Model forward pass successful!")
    print("Output shape:", output.shape)


if __name__ == "__main__":
    test_model_forward()