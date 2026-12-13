"""Summarize paired ablations at the fixed final checkpoint."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
SEEDS={1,11,101,1001,2026}
GROUPS=('full','A1','A2','A3','B','C')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs',required=True,nargs='+',type=Path)
    p.add_argument('--output',type=Path,default=ROOT/'results'/'ablation'/'summary')
    args=p.parse_args(); rows={}
    for run in args.runs:
        cfg=json.loads((run/'config.json').read_text()); seed=cfg['parameters']['seed']; group=cfg.get('ablation','full')
        if cfg['parameters']['updates']!=1200 or cfg.get('mechanism','ARX')!='ARX' or 'held_mode' in cfg:
            p.error('Use fixed 1200-update main ARX runs')
        if (group,seed) in rows: p.error('Select one paired run per group and seed')
        with np.load(run/'test'/'1200_pre.npz',allow_pickle=False) as v:
            truth=[]
            for rid in v['record_ids'].astype(str):
                with np.load(ROOT/'data/ARX/evaluation/window_labels/UL_test'/f'{rid}.npz',allow_pickle=False) as y:
                    truth.append(y['window_tau_steps'].astype(int))
            y=np.stack(truth); b=v['base'].astype(int); a=np.floor(v['actions']+.5).astype(int)
            e=a-y; cor=int(((b!=y)&(a==y)).sum());dam=int(((b==y)&(a!=y)).sum())
            rows[group,seed]=dict(group=group,seed=seed,acc=100*(e==0).mean(),mae=np.abs(e).mean(),rmse=np.sqrt((e**2).mean()),delta_mae=np.abs(np.diff(e,axis=1)).mean(),cor=cor,dam=dam,net=cor-dam)
    if set(rows)!={(g,s) for g in GROUPS for s in SEEDS}: p.error('Supply six configurations for all five seeds')
    aggregate=[]
    for group in GROUPS:
        row=dict(group=group)
        for k in ('acc','mae','rmse','delta_mae','cor','dam','net'):
            values=[rows[group,s][k] for s in sorted(SEEDS)];row[k+'_mean']=np.mean(values);row[k+'_std']=np.std(values,ddof=1)
        aggregate.append(row)
    args.output.mkdir(parents=True,exist_ok=True)
    for name,data in [('by_seed.csv',list(rows.values())),('aggregate.csv',aggregate)]:
        with (args.output/name).open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    with (args.output/'interaction.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['seed','interaction_net'])
        for s in sorted(SEEDS):w.writerow([s,rows['full',s]['net']-rows['A1',s]['net']-rows['A2',s]['net']+rows['A3',s]['net']])


if __name__=='__main__':main()
