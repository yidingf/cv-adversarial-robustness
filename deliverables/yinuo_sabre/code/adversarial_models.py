"""Archived SABRE variants and BPDA gradients for the CIFAR-10 evaluation.

Two parts of SABRE block or distort the input gradient:

1. The wavelet transform (random variant choice, thresholds, min-max scaling).
   `use_bpda` replaces its Jacobian with the identity.
2. The reconstruction context. `DenoisingCNN.forward` builds `ctx_fwd` and
   `ctx_bwd` from a detached copy of the input, so no gradient reaches the
   input through 6 of the 9 reconstruction input channels. Each context image
   is the input plus a detached one-step attack, then the archived
   normalization (if the model normalizes). `ctx_bpda` replaces the Jacobian
   of the detached step with the identity and keeps the exact gradient of the
   normalization.

Neither switch changes forward values. Both are off by default, so scoring
always uses the native model.
"""

import math

import torch

from clean_adapters import sabre_clean


SABRE_VARIANTS = ("full", "no_randomization", "no_coefficient_filter", "no_reconstruction")


class _TransformWithIdentityBackward(torch.autograd.Function):
    @staticmethod
    def forward(_context, images, transform):
        return transform(images)

    @staticmethod
    def backward(_context, output_gradient):
        return output_gradient, None


class _TransformBPDA(torch.nn.Module):
    """Run the archived transform and approximate its Jacobian by the identity."""

    def __init__(self, transform):
        super().__init__()
        self.transform = transform

    def forward(self, images):
        return _TransformWithIdentityBackward.apply(images, self.transform)


class _ContextWithIdentityBackward(torch.autograd.Function):
    """Keep the context images; send their gradient to the reference image.

    The reference is the source image after the same normalization as the
    context images, so autograd adds the exact normalization gradient.
    """

    @staticmethod
    def forward(_context, context_images, reference):
        return context_images.clone()

    @staticmethod
    def backward(_context, output_gradient):
        forward_part, backward_part = output_gradient.split(output_gradient.shape[1] // 2, dim=1)
        return None, forward_part + backward_part


class _LayersWithContextBPDA(torch.nn.Module):
    """Wrap `DenoisingCNN.layers`, whose input is cat(inputs, ctx_fwd, ctx_bwd)."""

    def __init__(self, layers, channels):
        super().__init__()
        self.layers = layers
        self.channels = channels
        self.enabled = False
        self.source = None
        self.normalize = None

    def forward(self, stacked):
        source, normalize = self.source, self.normalize
        self.source = self.normalize = None
        if self.enabled:
            if source is None:
                raise RuntimeError("Context BPDA is enabled but no reconstruction context was captured")
            reference = source if normalize is None else normalize(source)
            c = self.channels
            if stacked.shape[1] != 3 * c or reference.shape != stacked[:, :c].shape:
                raise RuntimeError(f"Unexpected reconstruction shapes {tuple(stacked.shape)} and {tuple(reference.shape)}")
            context = _ContextWithIdentityBackward.apply(stacked[:, c:], reference)
            stacked = torch.cat((stacked[:, :c], context), dim=1)
        return self.layers(stacked)


def _install_context_bpda(model):
    """Add the `ctx_bpda` switch to a SabreWrapper whose reconstruction is active."""
    denoise = model.base_model.denoise
    wrapper = _LayersWithContextBPDA(denoise.layers, denoise.in_channels)
    denoise.layers = wrapper

    def capture_context(module, args):
        _inputs, context = args
        height, width = context.shape[-2:]
        if math.isqrt(height * width) ** 2 != height * width:
            raise RuntimeError("Context BPDA expects square inputs, which the archived reshape leaves unchanged")
        wrapper.source = context
        # DenoisingCNN applies this function to ctx_fwd and ctx_bwd before concatenation.
        wrapper.normalize = module.normalize_data

    denoise.register_forward_pre_hook(capture_context)
    return wrapper


def _skip_reconstruction(denoised, _context):
    return denoised


def make_sabre(variant: str = "full", context_bpda: bool = True) -> torch.nn.Module:
    """Load the verified archived model with one optional pilot ablation.

    `context_bpda=False` builds the model without the context wrapper. Use it
    only to check that the wrapper does not change forward values.
    """
    if variant not in SABRE_VARIANTS:
        raise ValueError(f"Unknown SABRE variant {variant!r}. Choose from {SABRE_VARIANTS}.")

    model = sabre_clean()
    if variant == "no_randomization":
        model.core.use_rand = False
    elif variant == "no_coefficient_filter":
        core = model.core

        def roundtrip_wavelet(batch):
            return core.iwt(core.fwt(batch))

        core.apply_wavelet_processing = roundtrip_wavelet
    elif variant == "no_reconstruction":
        model.reconstruct = _skip_reconstruction

    model.transform_bpda = _TransformBPDA(model.transform_fn)
    model.use_bpda = False
    model.context_bpda_layers = None
    if context_bpda and variant != "no_reconstruction":
        model.context_bpda_layers = _install_context_bpda(model)
    return model.eval()


def set_context_bpda(model, enabled: bool):
    """Turn the context straight-through gradient on or off."""
    layers = getattr(model, "context_bpda_layers", None)
    if layers is None:
        if enabled:
            raise ValueError("This model has no reconstruction context BPDA")
        return
    layers.enabled = enabled


def context_bpda_enabled(model) -> bool:
    layers = getattr(model, "context_bpda_layers", None)
    return bool(layers is not None and layers.enabled)
