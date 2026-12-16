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
    p.add_argument('--output',type=Path,default=ROOT/'outputs'/'ablation'/'summary')
    args=p.parse_args(); rows={}; history=[]; corrections={}
    for run in args.runs:
        cfg=json.loads((run/'config.json').read_text()); seed=cfg['parameters']['seed']; group=cfg.get('ablation')
        if group not in GROUPS: p.error('Use the ablation runner, including --ablation full')
        if cfg['parameters']['updates']!=1200 or cfg.get('mechanism','ARX')!='ARX' or 'held_mode' in cfg:
            p.error('Use fixed 1200-update main ARX runs')
        if (group,seed) in rows: p.error('Select one paired run per group and seed')
        with np.load(run/'test'/'1200_pre.npz',allow_pickle=False) as v:
            truth=[]
            for rid in v['record_ids'].astype(str):
                with np.load(ROOT/'data/ARX/evaluation/window_labels/UL_test'/f'{rid}.npz',allow_pickle=False) as y:
                    truth.append(y['window_tau_steps'].astype(int))
            y=np.stack(truth); b=v['base'].astype(int); a=np.floor(v['actions']+.5).astype(int)
            score=v['combined_score']; target=np.take_along_axis(score,y[...,None],axis=-1)
            ranks=1+(score>target).sum(-1)+.5*((score==target).sum(-1)-1)
            corrections[group,seed]=((b!=y)&(a==y),v['local_probability'].copy(),v['probabilities'].copy(),y,b)
            e=a-y; cor=int(((b!=y)&(a==y)).sum());dam=int(((b==y)&(a!=y)).sum())
            rows[group,seed]=dict(group=group,seed=seed,acc=100*(e==0).mean(),mae=np.abs(e).mean(),rmse=np.sqrt((e**2).mean()),delta_mae=np.abs(np.diff(e,axis=1)).mean(),cor=cor,dam=dam,net=cor-dam,local_acc=100*(b==y).mean(),local_mae=np.abs(b-y).mean(),local_rank=ranks.mean(),local_top3=100*(ranks<=3).mean())
        for r in json.loads((run/'test/metrics.json').read_text()):
            history.append(dict(group=group,seed=seed,tag=r['tag'],cor=r['COR'],dam=r['DAM'],net=r['NC']))
    if set(rows)!={(g,s) for g in GROUPS for s in SEEDS}: p.error('Supply six configurations for all five seeds')
    aggregate=[]
    for group in GROUPS:
        row=dict(group=group)
        for k in ('acc','mae','rmse','delta_mae','cor','dam','net','local_acc','local_mae','local_rank','local_top3'):
            values=[rows[group,s][k] for s in sorted(SEEDS)];row[k+'_mean']=np.mean(values);row[k+'_std']=np.std(values,ddof=1)
        aggregate.append(row)
    args.output.mkdir(parents=True,exist_ok=True)
    for name,data in [('by_seed.csv',list(rows.values())),('aggregate.csv',aggregate),('decision_history.csv',history)]:
        with (args.output/name).open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    overlap=[]
    for seed in sorted(SEEDS):
        f,lp,fp,y,b=corrections['full',seed]; c,clp,cp,cy,cb=corrections['C',seed]
        if not np.array_equal(y,cy) or not np.array_equal(b,cb):
            raise ValueError('Full and C local predictions differ')
        only=f&~c
        def gap(prob):
            return (np.take_along_axis(prob,y[...,None],axis=-1)-np.take_along_axis(prob,b[...,None],axis=-1))[...,0][only]
        for name,prob in [('full_local',lp),('C_local',clp),('full_policy',fp),('C_policy',cp)]:
            values=gap(prob)
            overlap.append(dict(seed=seed,source=name,both=int((f&c).sum()),full_only=int(only.sum()),C_only=int((c&~f).sum()),gap_sum=float(values.sum()),count=int(values.size)))
    with (args.output/'anchor_overlap.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(overlap[0]));w.writeheader();w.writerows(overlap)
    with (args.output/'interaction.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['seed','interaction_net'])
        for s in sorted(SEEDS):w.writerow([s,rows['full',s]['net']-rows['A1',s]['net']-rows['A2',s]['net']+rows['A3',s]['net']])


if __name__=='__main__':main()
