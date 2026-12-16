"""Aggregate candidate support for Fig. 15."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

MECHANISMS = ('ARX', 'SOPDT', 'Wiener-Hammerstein')
METHODS = ('NCC', 'OE(1)', 'OE(2)', 'TANO')
SEEDS = {1, 11, 101, 1001, 2026}


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def analyze(path):
    import json
    cfg = json.loads((path.parent / 'config.json').read_text())
    with np.load(path, allow_pickle=False) as v:
        methods = v['methods'].astype(str).tolist()
        truth = v['truth'].astype(int)
        row = dict(mechanism=cfg['mechanism'], seed=int(cfg['seed']))
        support = v['relative_support']
        profiles = {}
        for name in METHODS:
            p = support[methods.index(name)]
            for offset in range(-6, 7):
                j = truth+offset
                mask = (j>=0)&(j<26)
                values = np.take_along_axis(p, np.clip(j,0,25)[...,None],-1)[...,0][mask]
                profiles[name,offset] = float(values.mean()) if len(values) else np.nan
    return row, profiles


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs', nargs='+', required=True, type=Path, help='One candidate_evidence.npz or analysis directory per mechanism and seed')
    p.add_argument('--output', type=Path, default=Path('outputs/evidence/summary'))
    p.add_argument('--plots', action='store_true')
    args = p.parse_args()
    results = [analyze(x/'candidate_evidence.npz' if x.is_dir() else x) for x in args.inputs]
    keys = [(r['mechanism'], r['seed']) for r,_ in results]
    if len(set(keys)) != len(keys) or set(keys) != {(m,s) for m in MECHANISMS for s in SEEDS}:
        p.error('Supply one preselected run for each of the three mechanisms and five seeds')
    args.output.mkdir(parents=True, exist_ok=True)
    aligned = []
    for m in MECHANISMS:
        part = [(r,q) for r,q in results if r['mechanism']==m]
        for name in METHODS:
            for off in range(-6,7):
                vals = [q[name,off] for _,q in part]
                aligned.append(dict(mechanism=m,method=name,offset=off,mean=np.mean(vals),std=np.std(vals,ddof=1)))
    write_csv(args.output/'aligned.csv',aligned)
    if not args.plots:
        return
    fig, axes = plt.subplots(1,3,figsize=(12,4.2),sharey=True)
    styles = [('0.5','--','o'),('#b38640','-.','^'),('#489487',':','v'),('#337ba7','-','s')]
    for i,(m,ax) in enumerate(zip(MECHANISMS,axes)):
        for name,(c,ls,marker) in zip(METHODS,styles):
            r = [x for x in aligned if x['mechanism']==m and x['method']==name]
            ax.plot([x['offset'] for x in r],[x['mean'] for x in r],label=name,color=c,ls=ls,marker=marker,lw=1.9,ms=4)
        ax.axvline(0,color='0.7',ls=':'); ax.set(title=f'({chr(97+i)}) {m}',xlabel='Delay offset (steps)',xlim=(-6.2,6.2),ylim=(-.02,1.04))
        ax.grid(axis='y',alpha=.18)
    axes[0].set_ylabel('Mean relative candidate support')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=4,frameon=False)
    fig.tight_layout(rect=(0,.09,1,1))
    fig.savefig(args.output/'Fig15.pdf'); fig.savefig(args.output/'Fig15.png',dpi=600); plt.close(fig)


if __name__ == '__main__':
    main()
