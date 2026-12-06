"""Unit test of the context BPDA with the archived DenoisingCNN and a toy classifier.

Needs only torch and the historical SABRE source (models/denoise.py).
Set SABRE_SOURCE, or CV_SABRE_ASSETS_ROOT (uses its historical_sabre folder).
Both context paths are tested: with and without the archived normalization.
"""

import copy
import os
from pathlib import Path
import sys
import unittest

import torch
from torch import nn
from torch.nn import functional as F

source = os.environ.get('SABRE_SOURCE') or str(Path(os.environ.get('CV_SABRE_ASSETS_ROOT', '.')) / 'historical_sabre')
sys.path.insert(0, source)
from models.denoise import DenoisingCNN  # noqa: E402

import adversarial_models as am  # noqa: E402

torch.autograd.set_detect_anomaly(False)

MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).reshape(-1, 1, 1)
STD = torch.tensor([0.2023, 0.1994, 0.2010]).reshape(-1, 1, 1)


class Base(nn.Module):
    """Same attributes that SabreWrapper uses on Cifar10Model."""

    def __init__(self, normalize):
        super().__init__()
        self.classifier = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
                                        nn.Flatten(), nn.Linear(8, 10))
        self.denoise = DenoisingCNN(in_channels=3, num_layers=3, num_features=8, classifier=self.classifier,
                                    eps=10 / 255, normalized=True)
        self.normalize = normalize

    def normalize_data(self, x):
        if self.normalize:
            x = (x - MEAN.to(x.device)) / STD.to(x.device)
        return x


class ToySabre(nn.Module):
    """Same call pattern as SabreWrapper.preprocessing followed by classify."""

    def __init__(self, normalize):
        super().__init__()
        self.base_model = Base(normalize)

    def forward(self, x):
        context = x.clone()
        denoised = self.base_model.normalize_data(0.9 * x + 0.05)
        self.base_model.denoise.normalize_data = self.base_model.normalize_data
        reconstructed = self.base_model.denoise(denoised, context)
        return self.base_model.classifier(reconstructed)


class ContextBPDATest:
    normalize = None

    def setUp(self):
        torch.manual_seed(0)
        self.plain = ToySabre(self.normalize).eval()
        self.model = copy.deepcopy(self.plain)
        self.layers = am._install_context_bpda(self.model)
        self.images = torch.rand(4, 3, 32, 32)
        self.labels = torch.tensor([0, 1, 2, 3])

    def gradient(self, enabled):
        self.layers.enabled = enabled
        inputs = self.images.clone().requires_grad_(True)
        loss = F.cross_entropy(self.model(inputs), self.labels)
        return torch.autograd.grad(loss, inputs)[0]

    def test_forward_unchanged(self):
        with torch.no_grad():
            expected = self.plain(self.images)
            for enabled in (False, True):
                self.layers.enabled = enabled
                torch.testing.assert_close(self.model(self.images), expected, rtol=0, atol=0)

    def test_disabled_gradient_matches_plain_model(self):
        inputs = self.images.clone().requires_grad_(True)
        expected = torch.autograd.grad(F.cross_entropy(self.plain(inputs), self.labels), inputs)[0]
        torch.testing.assert_close(self.gradient(False), expected, rtol=0, atol=0)

    def test_enabled_gradient_adds_both_context_channels(self):
        captured = {}

        def keep_input(_module, args):
            args[0].retain_grad()
            captured['stacked'] = args[0]

        handle = self.layers.layers.register_forward_pre_hook(keep_input)
        self.layers.enabled = True
        inputs = self.images.clone().requires_grad_(True)
        F.cross_entropy(self.model(inputs), self.labels).backward()
        handle.remove()
        stacked_gradient = captured['stacked'].grad
        context_part = stacked_gradient[:, 3:6] + stacked_gradient[:, 6:9]
        if self.normalize:
            # Exact gradient of (x - mean) / std after the identity step.
            context_part = context_part / STD
        self.assertGreater(context_part.abs().max().item(), 0)
        torch.testing.assert_close(inputs.grad - self.gradient(False), context_part, rtol=1e-5, atol=1e-6)

    def test_context_is_released_after_each_forward(self):
        with torch.no_grad():
            self.model(self.images)
        self.assertIsNone(self.layers.source)
        self.assertIsNone(self.layers.normalize)

    def test_enabled_without_reconstruction_fails(self):
        self.layers.enabled = True
        with self.assertRaises(RuntimeError):
            self.layers(torch.rand(2, 9, 32, 32))


class UnnormalizedContextTest(ContextBPDATest, unittest.TestCase):
    normalize = False


class NormalizedContextTest(ContextBPDATest, unittest.TestCase):
    normalize = True


if __name__ == '__main__':
    unittest.main()
