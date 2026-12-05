"""Plot audited aggregate experiment tables for the final report working draft."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit', type=Path, required=True)
    args = parser.parse_args()
    root = args.audit
    with (root/'liam_attacks.csv').open() as stream:
        attacks = list(csv.DictReader(stream))
    with (root/'corruption_pilot.csv').open() as stream:
        pilot = list(csv.DictReader(stream))
    ablation = json.loads((root/'sabre_recomputed.json').read_text())
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, ax = plt.subplots(figsize=(9, 5))
    values = [float(row['accuracy_percent']) for row in attacks]
    bars = ax.bar([row['attack'] for row in attacks], values, color='#246887')
    ax.axhline(54.6, color='#b04c30', linestyle='--', label='Across-attack worst case: 54.6%')
    ax.set(ylabel='Robust accuracy (%)', ylim=(0, 100), title='Addepalli2021Towards_RN18 on 1,000 fixed CIFAR-10 images')
    ax.bar_label(bars, labels=[f'{value:.1f}' for value in values], padding=3, fontsize=9)
    ax.tick_params(axis='x', rotation=35)
    ax.legend(loc='upper right', frameon=False)
    fig.text(.01,.01,'Linf budget 8/255 | seed 2026 | source commit 1d773c59 | clean subset accuracy 80.3%', fontsize=8)
    fig.tight_layout(rect=(0,.045,1,1))
    fig.savefig(root/'liam_attack_accuracy.png', dpi=200)
    plt.close(fig)

    conditions = ['clean', 'gaussian_noise', 'gaussian_blur']
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(3)
    for position, (row, color) in enumerate(zip(pilot, ['#596b7a','#bd7b36','#277e78'])):
        values = [float(row[c]) for c in conditions]
        bars = ax.bar(x+(position-1)*.25, values, width=.24, label=row['model'], color=color)
        ax.bar_label(bars, labels=[f'{value:.1f}' for value in values], padding=3, fontsize=8)
    ax.set(xticks=x, xticklabels=['Clean','Gaussian noise','Gaussian blur'], ylabel='Top-1 accuracy (%)', ylim=(0,112), title='Common-corruption pilot on 500 paired images')
    ax.legend(loc='upper center', bbox_to_anchor=(.5, 1.01), ncol=3, frameon=False, fontsize=9)
    fig.text(.01,.01,'50 images/class | SABRE averaged over seeds 17 and 83 | pilot AT checkpoint differs from Liam\'s', fontsize=8)
    fig.tight_layout(rect=(0,.05,1,1))
    fig.savefig(root/'corruption_pilot.png', dpi=200)
    plt.close(fig)

    variants = ['sabre_no_randomization','sabre_no_coefficient_filter','sabre_no_reconstruction']
    names = ['Randomization removed','Coefficient filtering removed','Reconstruction bypassed']
    fig, axes = plt.subplots(1,3, figsize=(11,4), sharex=True, sharey=True)
    for ax, condition, title in zip(axes, conditions, ['Clean','Gaussian noise','Gaussian blur']):
        rows = [ablation['conditions'][condition][variant] for variant in variants]
        values = np.array([row['full_minus_variant_pp'] for row in rows])
        bounds = np.array([row['paired_bootstrap_95_ci_pp'] for row in rows])
        ax.errorbar(values, range(3), xerr=np.stack([values-bounds[:,0],bounds[:,1]-values]), fmt='o', color='#246887', capsize=4)
        ax.axvline(0, color='#9aa6ad', linewidth=1)
        ax.set(title=title, xlim=(-8,13), xlabel='Full minus ablated accuracy (pp)')
        ax.set_yticks(range(3), names)
        ax.grid(axis='x', alpha=.2)
    axes[0].invert_yaxis()
    fig.suptitle('SABRE component effects under common corruptions', y=1.01)
    fig.text(.01,.01,'Paired class-stratified image bootstrap, 4,000 draws | two seeds held fixed | 500 images', fontsize=8)
    fig.tight_layout(rect=(0,.05,1,1))
    fig.savefig(root/'sabre_component_effects.png', dpi=200, bbox_inches='tight')
    plt.close(fig)
    print('Created three evidence figures in',root)


if __name__ == '__main__':
    main()
