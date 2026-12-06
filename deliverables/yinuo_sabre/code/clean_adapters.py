"""Clean CIFAR-10 model factories for the course evaluator."""

from importlib.util import module_from_spec, spec_from_file_location
import os
from pathlib import Path
import sys
from threading import Lock


ASSETS_ENV = "CV_SABRE_ASSETS_ROOT"
_LOAD_LOCK = Lock()


def _load_archived_models():
    configured_root = os.environ.get(ASSETS_ENV, "")
    if not configured_root.strip():
        raise ValueError(f"Set {ASSETS_ENV} to the directory containing the lab model assets.")
    try:
        assets_root = Path(configured_root).expanduser().resolve()
        is_directory = assets_root.is_dir()
    except (OSError, RuntimeError, ValueError) as error:
        raise ValueError(f"{ASSETS_ENV} must name an existing directory.") from error
    if not is_directory:
        raise ValueError(f"{ASSETS_ENV} must name an existing directory: {assets_root}")

    loader_path = Path(__file__).with_name("load_models.py")
    spec = spec_from_file_location("cv_midpoint_load_models", loader_path)
    loader = module_from_spec(spec)
    spec.loader.exec_module(loader)

    with _LOAD_LOCK:
        # The midpoint loader temporarily installs an advertorch stub and adds
        # the historical source to the search path. Keep those changes scoped.
        stub_names = ("advertorch", "advertorch.bpda")
        previous_modules = {name: sys.modules[name] for name in stub_names if name in sys.modules}
        previous_path = sys.path.copy()
        cuda_launch_blocking = os.environ.get("CUDA_LAUNCH_BLOCKING")
        torch = loader.torch
        try:
            with torch.autograd.set_detect_anomaly(
                torch.is_anomaly_enabled(), check_nan=torch.is_anomaly_check_nan_enabled()
            ):
                return loader.load_models(assets_root)
        finally:
            sys.path[:] = previous_path
            for name in stub_names:
                sys.modules.pop(name, None)
            sys.modules.update(previous_modules)
            if cuda_launch_blocking is None:
                os.environ.pop("CUDA_LAUNCH_BLOCKING", None)
            else:
                os.environ["CUDA_LAUNCH_BLOCKING"] = cuda_launch_blocking


def sabre_clean():
    """Return the archived SABRE classifier, accepting RGB tensors in [0, 1]."""
    sabre, _ = _load_archived_models()
    return sabre


def addepalli_clean():
    """Return the archived Addepalli classifier, accepting RGB tensors in [0, 1]."""
    _, addepalli = _load_archived_models()
    return addepalli
