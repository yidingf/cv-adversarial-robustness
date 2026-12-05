"""Load the two archived CIFAR-10 models for clean and corruption inference."""

from collections import OrderedDict
import hashlib
import io
from pathlib import Path
import sys
import types

import torch


SABRE_SHA256 = "2229336db40dc6d5d64041e404763ea9953e94d841d1339aff2e3b403134358d"
AT_SHA256 = "a8fd58136e2e1ed78fd87f9fb105d4786b40db4bf5611aaec6db47729bc93f13"


class DisabledBPDA(torch.nn.Module):
    """Satisfy the historical constructor's unused compatibility hook."""

    def __init__(self, _transform):
        super().__init__()

    def forward(self, *_args, **_kwargs):
        raise RuntimeError("The corruption pilot only supports clean inference")


def load_weights(path: Path, sha256: str):
    checkpoint_bytes = path.read_bytes()
    if hashlib.sha256(checkpoint_bytes).hexdigest() != sha256:
        raise ValueError(f"Checkpoint digest does not match the pilot: {path.name}")
    return torch.load(io.BytesIO(checkpoint_bytes), map_location="cpu", weights_only=True)


def load_models(assets_root: Path):
    expected_source = assets_root / "historical_sabre"
    if not (expected_source / "core/defenses/sabre.py").is_file():
        raise FileNotFoundError(f"Archived SABRE sources are required at {expected_source}")

    # The historical wrapper constructs this hook even when use_bpda is false.
    # The pilot's dedicated Python process uses only the clean forward path.
    bpda = types.ModuleType("advertorch.bpda")
    bpda.BPDAWrapper = DisabledBPDA
    advertorch = types.ModuleType("advertorch")
    advertorch.bpda = bpda
    sys.modules.update({"advertorch": advertorch, "advertorch.bpda": bpda})
    sys.path.insert(0, str(expected_source))
    from core.defenses.sabre import SabreWrapper
    from models.cifar10 import Cifar10Model, resnet18

    checkpoints = assets_root / "checkpoints"
    baseline = resnet18().eval()
    baseline_state = load_weights(checkpoints / "addepalli2022efficient_cifar10_resnet18_at.pt", AT_SHA256)
    baseline_state = OrderedDict(
        (key.removeprefix("module."), value) for key, value in baseline_state.items()
    )
    baseline.load_state_dict(baseline_state, strict=True)

    sabre = SabreWrapper(
        eps=8 / 255, use_rand=True, n_variants=10,
        base_model=Cifar10Model(), use_bpda=False,
    ).eval()
    # Register the lazy wavelet buffers and classifier alias before strict load.
    sabre.core.build_transforms(torch.zeros(1, 3, 32, 32))
    sabre.base_model.denoise.classifier = sabre.base_model.classifier
    state = load_weights(checkpoints / "sabre_cifar10_resnet18.pth", SABRE_SHA256)
    sabre.load_state_dict(state, strict=True)
    torch.autograd.set_detect_anomaly(False)
    return sabre, baseline
