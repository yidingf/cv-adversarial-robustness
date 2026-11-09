"""Shared evaluator. Run --help. Smoke runs are never research results."""
import argparse, csv, hashlib, importlib, json, platform, random, time
from pathlib import Path
import numpy as np
import torch
import torchattacks
from torch.utils.data import DataLoader, TensorDataset, Subset

ROOT = Path(__file__).resolve().parent

def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

def attack_factory(name, model, protocol):
    opts = dict(protocol['attacks'][name], eps=protocol['epsilon'])
    if name in ('APGD', 'FAB', 'AutoAttack'):
        opts['seed'] = protocol['seed']
    return getattr(torchattacks, name)(model, **opts)

def predict(model, images, draws):
    with torch.no_grad():
        return torch.stack([model(images) for _ in range(draws)]).mean(0).argmax(1)

def sync(device):
    if device.type == 'cuda': torch.cuda.synchronize()
    elif device.type == 'mps': torch.mps.synchronize()

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--factory', required=True, help='module:function, e.g. adapters:standard')
    p.add_argument('--model', required=True)
    p.add_argument('--checkpoint-info', required=True, help='checkpoint path/hash/source and normalization description')
    p.add_argument('--config', type=Path, default=ROOT/'config/protocol.json')
    p.add_argument('--out', type=Path, required=True, help='new directory; cannot overwrite previous run')
    p.add_argument('--data', default=str(ROOT/'data'))
    p.add_argument('--device', default='cpu')
    p.add_argument('--attacks', nargs='+', help='subset only for pilot checks; must match between compared models')
    p.add_argument('--smoke', action='store_true', help='8 synthetic images and short attack iterations; NOT CIFAR results')
    a = p.parse_args()
    cfg = json.loads(a.config.read_text())
    if a.smoke:
        cfg['num_samples'], cfg['batch_size'] = 8, 4
        for opts in cfg['attacks'].values():
            if 'steps' in opts: opts['steps'] = 2
            if 'eot_iter' in opts: opts['eot_iter'] = 2
    names = a.attacks or list(cfg['attacks'])
    if not set(names) <= set(cfg['attacks']): p.error('Unknown attack')
    if len(set(names)) != len(names): p.error('Duplicate attacks')
    if cfg['prediction_draws'] < 1: p.error('prediction_draws must be positive')
    seed_all(cfg['seed'])
    device = torch.device(a.device)
    module, factory = a.factory.split(':')
    model = getattr(importlib.import_module(module), factory)().to(device).eval()
    if a.smoke:
        x = torch.rand(8, 3, 32, 32)
        # Balanced correctness is unnecessary: this is only a software fixture.
        y = predict(model, x.to(device), cfg['prediction_draws']).cpu()
        data = TensorDataset(x, y)
        ids = list(range(8))
    else:
        from torchvision.datasets import CIFAR10
        from torchvision.transforms import ToTensor
        data = CIFAR10(a.data, train=False, download=True, transform=ToTensor())
        ids = torch.randperm(len(data), generator=torch.Generator().manual_seed(cfg['seed']))[:cfg['num_samples']].tolist()
    if not 0 < len(ids) == cfg['num_samples'] <= len(data): raise ValueError('Invalid sample count')
    a.out.mkdir(parents=True, exist_ok=False)
    protocol_hash = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
    meta = dict(model=a.model, factory=a.factory, checkpoint_info=a.checkpoint_info,
                protocol=cfg, protocol_hash=protocol_hash, sample_indices=ids,
                attacks=names, smoke=a.smoke, device=str(device), python=platform.python_version(),
                torch=torch.__version__, torchattacks=torchattacks.__version__)
    (a.out/'metadata.json').write_text(json.dumps(meta, indent=2))
    def clean_pass(dataset):
        good = []
        for images, labels in DataLoader(dataset, batch_size=cfg['batch_size'], shuffle=False):
            good.extend(predict(model, images.to(device), cfg['prediction_draws']).cpu().eq(labels).tolist())
        return good
    seed_all(cfg['seed'])
    full_clean = clean_pass(data)
    clean = [full_clean[i] for i in ids]
    summary_fields = ['model','attack','epsilon','num_samples','clean_accuracy','subset_clean_accuracy','robust_accuracy','random_seed','runtime','protocol_hash','smoke']
    with (a.out/'summary.csv').open('w', newline='') as sf, (a.out/'per_image.csv').open('w', newline='') as pf:
        sw = csv.DictWriter(sf, fieldnames=summary_fields); sw.writeheader()
        pw = csv.DictWriter(pf, fieldnames=['model','attack','sample_index','label','clean_correct','adv_correct','robust_correct','linf']); pw.writeheader()
        for name in names:
            seed_all(cfg['seed'])
            atk = attack_factory(name, model, cfg)
            count, offset = 0, 0
            sync(device); start = time.perf_counter()
            for images, labels in DataLoader(Subset(data, ids), batch_size=cfg['batch_size'], shuffle=False):
                images, labels = images.to(device), labels.to(device)
                adv = atk(images, labels).detach()
                delta = (adv-images).abs().flatten(1).amax(1)
                if not torch.isfinite(adv).all() or adv.min() < -1e-6 or adv.max() > 1+1e-6 or delta.max() > cfg['epsilon']+1e-5:
                    raise ValueError(f'{name}: invalid adversarial examples')
                correct = predict(model, adv, cfg['prediction_draws']).eq(labels).cpu().tolist()
                for j, ok in enumerate(correct):
                    k = offset+j; robust = bool(clean[k] and ok); count += robust
                    pw.writerow(dict(model=a.model, attack=name, sample_index=ids[k], label=labels[j].item(), clean_correct=int(clean[k]), adv_correct=int(ok), robust_correct=int(robust), linf=delta[j].item()))
                offset += len(labels)
            sync(device)
            row = dict(model=a.model, attack=name, epsilon=cfg['epsilon'], num_samples=len(ids), clean_accuracy=sum(full_clean)/len(full_clean), subset_clean_accuracy=sum(clean)/len(clean), robust_accuracy=count/len(ids), random_seed=cfg['seed'], runtime=time.perf_counter()-start, protocol_hash=protocol_hash, smoke=a.smoke)
            sw.writerow(row); sf.flush(); pf.flush()
            print(json.dumps(row), flush=True)
    (a.out/'COMPLETE').write_text('All requested attacks finished.\n')

if __name__ == '__main__': main()
