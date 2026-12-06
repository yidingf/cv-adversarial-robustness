"""Check the archived forward, input gradient, and attack outputs on lab CUDA."""

import argparse
import json
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from adversarial_models import make_sabre
from evaluate_sabre import attack_factory, seed_all
from official_test_batch import load_test_batch


VARIANTS = ('full', 'no_randomization', 'no_coefficient_filter', 'no_reconstruction')


def check_gradient(model, images, labels, seed):
    seed_all(seed)
    inputs = images.detach().requires_grad_(True)
    logits = model(inputs)
    assert logits.shape == (len(labels), 10)
    assert torch.isfinite(logits).all(), 'Nonfinite logits'
    gradient = torch.autograd.grad(F.cross_entropy(logits, labels), inputs)[0]
    assert torch.isfinite(gradient).all(), 'Nonfinite input gradient'
    assert (gradient.flatten(1).abs().amax(1) > 0).all(), 'Zero input gradient'


def check_attacks(model, images, labels, config):
    names = tuple(config['attacks'])
    for name in names:
        seed_all(config['seed'])
        start = time.perf_counter()
        examples = attack_factory(name, model, config)(images, labels).detach()
        distance = (examples - images).abs().flatten(1).amax(1)
        assert examples.shape == images.shape
        assert torch.isfinite(examples).all()
        assert examples.min() >= 0 and examples.max() <= 1
        assert distance.max() <= config['epsilon'] + 1e-5
        assert not model.use_bpda, 'Surrogate active during evaluation'
        print(f'{name}: peak L-inf {distance.max().item():.6f}, {time.perf_counter() - start:.2f}s', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--test-batch', type=Path, required=True)
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    config = json.loads(args.protocol.read_text(encoding='utf-8'))
    device = torch.device(args.device)
    dataset = load_test_batch(args.test_batch)
    order = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(config['seed']))
    images, labels = dataset[order[config['num_samples']:config['num_samples'] + config['batch_size']]]
    images, labels = images.to(device), labels.to(device)

    for variant in VARIANTS:
        model = make_sabre(variant).requires_grad_(False).to(device).eval()
        seed_all(config['seed'])
        with torch.no_grad():
            expected = model(images)
        model.use_bpda = True
        seed_all(config['seed'])
        with torch.no_grad():
            actual = model(images)
        torch.testing.assert_close(expected, actual, rtol=0, atol=0)
        for mode in (False, True):
            model.use_bpda = mode
            check_gradient(model, images, labels, config['seed'])
            check_gradient(model, images, labels, config['seed'] + 1)
        model.use_bpda = False
        print(f'{variant}: matched native and BPDA forward, both finite gradients at batch size {len(labels)}', flush=True)
        if variant == 'full':
            config['attacks']['BPDAEOT'] = config['attacks']['EOTPGD'].copy()
            check_attacks(model, images[:2], labels[:2], config)
        del model

    if device.type == 'cuda':
        print(f'Device: {torch.cuda.get_device_name(device)}; peak allocated VRAM: {torch.cuda.max_memory_allocated(device) / 2**20:.0f} MiB')


if __name__ == '__main__':
    main()
