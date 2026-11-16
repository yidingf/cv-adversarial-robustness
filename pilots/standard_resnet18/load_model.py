"""Load an ordinarily trained CIFAR-10 ResNet-18 checkpoint.

Source: https://github.com/huyvnphan/PyTorch_CIFAR10
Architecture reference: 641cac24371b17052b9bb6e56af1c83b5e97cd7f
"""

import hashlib
import io
from pathlib import Path

import torch
from torch import nn
from torchvision.models import resnet18

from adapters import Normalize


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = PROJECT_ROOT / "data/checkpoints/standard_resnet18.pt"


def standard():
    """Return an eval-mode model accepting raw RGB images in [0, 1]."""
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(f"找不到权重文件：{CHECKPOINT}")

    content = CHECKPOINT.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    print(f"Checkpoint SHA256: {digest}")

    model = resnet18(weights=None, num_classes=10)

    # Match the author's CIFAR-10 architecture.
    # The original maxpool layer is retained.
    model.conv1 = nn.Conv2d(
        in_channels=3,
        out_channels=64,
        kernel_size=3,
        stride=1,
        padding=1,
        bias=False,
    )

    state_dict = torch.load(
        io.BytesIO(content),
        map_location="cpu",
        weights_only=True,
    )
    model.load_state_dict(state_dict, strict=True)

    # Apply the checkpoint's training normalization exactly once.
    return Normalize(
        model,
        mean=(0.4914, 0.4822, 0.4465),
        std=(0.2471, 0.2435, 0.2616),
    ).eval()


def main():
    torch.set_num_threads(2)
    model = standard()

    # Synthetic inputs check loading and output shape, not accuracy.
    images = torch.rand(2, 3, 32, 32)

    with torch.no_grad():
        logits = model(images)

    assert logits.shape == (2, 10), f"Unexpected shape: {logits.shape}"
    assert torch.isfinite(logits).all(), "Output contains NaN or infinity"

    print("Model loaded successfully: two test inputs each produced 10 class logits.")
    print("This checks model loading only; it does not measure accuracy.")


if __name__ == "__main__":
    main()