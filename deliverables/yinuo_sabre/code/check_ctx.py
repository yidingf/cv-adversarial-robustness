"""Check the reconstruction-context BPDA on lab CUDA before the 1,000-image run.

Gate 1 (forward): the wrapper and both BPDA switches leave logits unchanged.
Gate 2 (gradient): gradients are finite; the context gradient is nonzero.
Gate 3 (direction): one FGSM step along each gradient, scored by the native
model, on 96 images outside the 1,000-image attack subset.

Gates 1 and 2 raise on failure. Gate 3 is reported as `direction_gate`.
"""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from adversarial_models import make_sabre, set_context_bpda
from evaluate_sabre import seed_all
from official_test_batch import load_test_batch


VARIANTS = ('full', 'no_randomization', 'no_coefficient_filter')
MODES = {
    'native': (False, False),
    'transform_bpda': (True, False),
    'transform_and_context_bpda': (True, True),
}


def set_mode(model, mode):
    use_bpda, use_context = MODES[mode]
    model.use_bpda = use_bpda
    set_context_bpda(model, use_context)


def native_scores(model, images, labels, seed):
    set_mode(model, 'native')
    seed_all(seed)
    with torch.no_grad():
        logits = model(images)
    return logits.argmax(1), F.cross_entropy(logits, labels, reduction='none')


def input_gradient(model, images, labels, seed, mode):
    set_mode(model, mode)
    seed_all(seed)
    inputs = images.detach().clone().requires_grad_(True)
    loss = F.cross_entropy(model(inputs), labels)
    gradient = torch.autograd.grad(loss, inputs)[0]
    set_mode(model, 'native')
    return gradient


def check_forward(plain, model, images, seed):
    for draw_seed in (seed, seed + 1):
        seed_all(draw_seed)
        with torch.no_grad():
            expected = plain(images)
        for mode in MODES:
            set_mode(model, mode)
            seed_all(draw_seed)
            with torch.no_grad():
                actual = model(images)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        set_mode(model, 'native')


def probe(model, images, labels, seed, epsilon):
    clean_pred, clean_loss = native_scores(model, images, labels, seed)
    gradients = {mode: input_gradient(model, images, labels, seed, mode) for mode in MODES}
    for mode, gradient in gradients.items():
        assert torch.isfinite(gradient).all(), f'{mode}: nonfinite gradient'
    full = gradients['transform_and_context_bpda'].flatten(1)
    old = gradients['transform_bpda'].flatten(1)
    assert (full.abs().amax(1) > 0).all(), 'Zero context-BPDA gradient'
    assert not torch.equal(full, old), 'Context BPDA did not change the gradient'

    steps = {mode: epsilon * gradient.sign() for mode, gradient in gradients.items()}
    steps['opposite_of_context_bpda'] = -steps['transform_and_context_bpda']
    rows = []
    for name, step in steps.items():
        candidate = (images + step).clamp(0, 1)
        pred, loss = native_scores(model, candidate, labels, seed)
        rows.append({
            'gradient': name,
            'count': len(labels),
            'clean_correct': clean_pred.eq(labels).sum().item(),
            'correct': pred.eq(labels).sum().item(),
            'correct_to_wrong': (clean_pred.eq(labels) & pred.ne(labels)).sum().item(),
            'wrong_to_correct': (clean_pred.ne(labels) & pred.eq(labels)).sum().item(),
            'clean_loss_sum': clean_loss.sum().item(),
            'loss_sum': loss.sum().item(),
            'loss_increases': (loss > clean_loss).sum().item(),
        })
    similarity = {
        'cosine_context_vs_transform_only_sum': F.cosine_similarity(full, old, dim=1).sum().item(),
        'sign_agreement_context_vs_transform_only_sum': full.sign().eq(old.sign()).float().mean(1).sum().item(),
    }
    return rows, similarity


def add_rows(total, rows):
    for row in rows:
        target = total.setdefault(row['gradient'], {key: 0 for key in row if key != 'gradient'})
        for key, value in row.items():
            if key != 'gradient':
                target[key] += value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--test-batch', required=True, type=Path)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path, help='new JSON file')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--images', type=int, default=96)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    config = json.loads(args.config.read_text(encoding='utf-8'))
    seed, epsilon, batch = config['seed'], config['epsilon'], config['batch_size']
    device = torch.device(args.device)
    dataset = load_test_batch(args.test_batch)
    order = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(seed))
    indices = order[config['num_samples']:config['num_samples'] + args.images]

    report = {'indices': indices.tolist(), 'epsilon': epsilon, 'seed': seed, 'variants': {}}
    if device.type == 'cuda':
        report['gpu'] = torch.cuda.get_device_name(device)
    for variant in VARIANTS:
        plain = make_sabre(variant, context_bpda=False).requires_grad_(False).to(device).eval()
        model = make_sabre(variant).requires_grad_(False).to(device).eval()
        totals, similarity = {}, {}
        for part in indices.split(batch):
            images, labels = dataset[part]
            images, labels = images.to(device), labels.to(device)
            check_forward(plain, model, images, seed)
            rows, part_similarity = probe(model, images, labels, seed, epsilon)
            add_rows(totals, rows)
            for key, value in part_similarity.items():
                similarity[key] = similarity.get(key, 0.0) + value
        count = len(indices)
        similarity = {key.removesuffix('_sum') + '_mean': value / count for key, value in similarity.items()}
        context = totals['transform_and_context_bpda']
        gate = context['loss_sum'] > context['clean_loss_sum'] and context['correct_to_wrong'] > context['wrong_to_correct']
        report['variants'][variant] = {
            'forward_identical': True,
            'gradients_finite': True,
            'fgsm': totals,
            'similarity': similarity,
            'direction_gate': 'pass' if gate else 'fail',
        }
        print(json.dumps({'variant': variant, **report['variants'][variant]}), flush=True)
        del plain, model
    if device.type == 'cuda':
        report['peak_vram_mib'] = round(torch.cuda.max_memory_allocated(device) / 2**20)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
