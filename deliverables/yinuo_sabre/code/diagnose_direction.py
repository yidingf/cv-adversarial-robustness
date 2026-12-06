"""Check attack direction and true-label scoring outside the shared attack subset."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from torchattacks import FGSM

from adversarial_models import make_sabre
from clean_adapters import addepalli_clean
from evaluate_sabre import seed_all
from official_test_batch import load_test_batch


def forward(model, images, labels, seed):
    seed_all(seed)
    with torch.no_grad():
        logits = model(images)
    return logits.argmax(1), F.cross_entropy(logits, labels, reduction='none')


def probe(model, model_name, images, labels, seed, epsilon):
    clean_pred, clean_loss = forward(model, images, labels, seed)
    seed_all(seed)
    inputs = images.detach().requires_grad_(True)
    logits = model(inputs)
    torch.testing.assert_close(logits.argmax(1), clean_pred)
    sign = torch.autograd.grad(F.cross_entropy(logits, labels), inputs)[0].sign()
    assert torch.isfinite(sign).all() and sign.ne(0).flatten(1).any(dim=1).all()
    ascent = (images + epsilon * sign).clamp(0, 1)
    seed_all(seed)
    packaged = FGSM(model, eps=epsilon)(images, labels)
    torch.testing.assert_close(ascent, packaged, rtol=0, atol=0)

    cases = {
        'clean': images,
        'fgsm': packaged,
        'opposite_gradient': (images - epsilon * sign).clamp(0, 1),
        'small_positive_step': (images + 1e-4 * sign).clamp(0, 1),
        'small_negative_step': (images - 1e-4 * sign).clamp(0, 1),
    }
    for name, candidate in cases.items():
        predicted, loss = forward(model, candidate, labels, seed)
        print(json.dumps({
            'model': model_name,
            'condition': name,
            'count': len(labels),
            'correct': predicted.eq(labels).sum().item(),
            'clean_correct_to_wrong': (clean_pred.eq(labels) & predicted.ne(labels)).sum().item(),
            'clean_wrong_to_correct': (clean_pred.ne(labels) & predicted.eq(labels)).sum().item(),
            'mean_cross_entropy': loss.mean().item(),
            'loss_increases': (loss > clean_loss).sum().item(),
        }), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--test-batch', required=True, type=Path)
    parser.add_argument('--config', required=True, type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding='utf-8'))
    seed = config['seed']
    dataset = load_test_batch(args.test_batch)
    ordering = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(seed))
    indices = ordering[config['num_samples']:config['num_samples'] + 96]
    for name, factory in (('sabre_full', make_sabre), ('addepalli_reference', addepalli_clean)):
        model = factory().requires_grad_(False).cuda().eval()
        for part in indices.split(config['batch_size']):
            images, labels = dataset[part]
            probe(model, name, images.cuda(), labels.cuda(), seed, config['epsilon'])


if __name__ == '__main__':
    main()
