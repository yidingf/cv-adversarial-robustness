"""Validate comparable completed runs; aggregate real per-image attack outcomes."""
import argparse, csv, json
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('runs', nargs='+', type=Path)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--allow-smoke', action='store_true')
    a=p.parse_args(); combined=[]; main_rows=[]; signature=None; models=set()
    for run in a.runs:
        if not (run/'COMPLETE').exists(): raise ValueError(f'Incomplete run: {run}')
        m=json.loads((run/'metadata.json').read_text())
        if m['smoke'] and not a.allow_smoke: raise ValueError('Smoke data excluded by default')
        sig=(m['protocol_hash'],m['sample_indices'],sorted(m['attacks']),m['smoke'])
        if signature is not None and sig != signature: raise ValueError('Protocol, samples or attacks differ')
        signature=sig
        if m['model'] in models: raise ValueError('Duplicate model')
        models.add(m['model'])
        rows=list(csv.DictReader((run/'summary.csv').open()))
        if len(rows)!=len(m['attacks']) or {r['attack'] for r in rows}!=set(m['attacks']): raise ValueError('Missing or repeated summary rows')
        entries=list(csv.DictReader((run/'per_image.csv').open()))
        expected={(attack,str(i)) for attack in m['attacks'] for i in m['sample_indices']}
        actual=[(r['attack'],r['sample_index']) for r in entries]
        if len(actual)!=len(set(actual)) or set(actual)!=expected: raise ValueError('Missing or duplicate per-image records')
        clean={}; worst={str(i):True for i in m['sample_indices']}
        for r in entries:
            i=r['sample_index']; c=int(r['clean_correct'])
            if i in clean and clean[i]!=c: raise ValueError('Clean outcomes inconsistent')
            clean[i]=c; worst[i] &= bool(int(r['robust_correct']))
        for r in rows:
            score=sum(int(e['robust_correct']) for e in entries if e['attack']==r['attack'])/len(worst)
            if abs(score-float(r['robust_accuracy']))>1e-9: raise ValueError('Summary does not match per-image outcomes')
        combined.extend(rows)
        scores={r['attack']:r['robust_accuracy'] for r in rows}
        main_rows.append(dict(model=m['model'], clean_accuracy=rows[0]['clean_accuracy'], subset_clean_accuracy=rows[0]['subset_clean_accuracy'], PGD=scores.get('PGD',''), AutoAttack=scores.get('AutoAttack',''), worst_case_accuracy=sum(worst.values())/len(worst), attacks_evaluated=len(rows), smoke=m['smoke']))
    a.out.mkdir(parents=True,exist_ok=False)
    for name,rows in [('all_attacks.csv',combined),('main_table.csv',main_rows)]:
        with (a.out/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(7,4.5))
    for r in main_rows:
        x=float(r['subset_clean_accuracy'])*100; y=float(r['worst_case_accuracy'])*100
        ax.scatter(x,y); ax.annotate(r['model'],(x,y),xytext=(5,5),textcoords='offset points')
    ax.set(xlabel='Clean accuracy on attack subset (%)',ylabel='Worst-case robust accuracy (%)',xlim=(-3,103),ylim=(-3,103),title='SOFTWARE SMOKE CHECK ONLY' if signature[3] else 'CIFAR-10: clean vs. robust accuracy')
    ax.grid(alpha=.25); fig.tight_layout(); fig.savefig(a.out/'comparison.png',dpi=180); plt.close(fig)
    print(a.out/'main_table.csv')
if __name__=='__main__': main()
