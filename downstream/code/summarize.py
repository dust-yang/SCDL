import argparse, json, csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from dataio import ROOT, SEEDS, GROUPS, MODELS, RATIOS, write_csv


def collect(task,allow_partial):
    rows=[]; missing=[]
    for model in MODELS[task]:
        for group in GROUPS[task]:
            for seed in SEEDS:
                folder=ROOT/'results'/('E'+task)/model/group/str(seed)
                runs=[]
                for status in folder.glob('*/status.json'):
                    p=status.parent; cfg=json.loads((p/'config.json').read_text())
                    if json.loads(status.read_text())['complete'] and not cfg['smoke']:
                        runs.append((p,cfg))
                if not runs:
                    missing.append((model,group,seed)); continue
                if len(runs)!=1: raise ValueError(f'Multiple formal runs: {folder}')
                p,cfg=runs[0]; met=json.loads((p/'metrics.json').read_text())
                rows.append(dict(model=model,group=group,seed=seed,steps=cfg['steps'],batch=cfg['batch'],device=cfg['device'],n_estimators=cfg.get('n_estimators'),label_manifest_sha256=cfg['label_manifest_sha256'],**{f'{s}_{k}':v for s,m in met.items() for k,v in m.items()}))
    if missing and not allow_partial: raise ValueError(f'E{task}: {len(missing)} missing runs: {missing[:5]}')
    if len({r['label_manifest_sha256'] for r in rows})>1: raise ValueError(f'E{task}: inconsistent label libraries')
    for model in MODELS[task]:
        sub=[r for r in rows if r['model']==model]
        if len({(r['steps'],r['batch'],r['device'],r['n_estimators']) for r in sub})>1: raise ValueError(f'E{task}: inconsistent configurations for {model}')
        if any((r['n_estimators']!=100 if model=='rf' else (r['steps'],r['batch'])!=(1200,32)) for r in sub): raise ValueError(f'E{task}: nonstandard training budget for {model}')
    return rows


def aggregate(rows):
    out=[]
    for model,group in dict.fromkeys((r['model'],r['group']) for r in rows):
        sub=[r for r in rows if r['model']==model and r['group']==group]; d=dict(model=model,group=group,seeds=len(sub))
        for key in sub[0]:
            if key.startswith(('train_','test_')) and not key.endswith('_n'):
                a=np.array([r[key] for r in sub],float); d[key+'_mean']=float(a.mean()); d[key+'_std']=float(a.std(ddof=1)) if len(a)>1 else None
        out.append(d)
    return out


def plots31(rows,out):
    fig,axs=plt.subplots(2,2,figsize=(9,6),sharex=True)
    for i,model in enumerate(MODELS['3.1']):
        d={r['group']:r for r in rows if r['model']==model}
        for j,key in enumerate(('test_mae','test_acc')):
            ax=axs[j,i]
            for kind,label in [('human','Human-only'),('mixed','Human + TempoAnno')]:
                pts=[(p,d.get('human_100' if p==100 else f'{kind}_{p}')) for p in RATIOS]
                pts=[(p,r) for p,r in pts if r is not None]
                if pts: ax.errorbar([p for p,r in pts],[r[key+'_mean'] for p,r in pts],yerr=[r[key+'_std'] or 0 for p,r in pts],marker='o',capsize=3,label=label)
            ax.set_title(model.upper()); ax.set_ylabel('MAE (steps)' if j==0 else 'Acc (%)'); ax.set_xlabel('Human labels (%)'); ax.grid(alpha=.2); ax.legend(fontsize=8)
    fig.tight_layout()
    for ext in ('png','svg'): fig.savefig(out/f'E3.1.{ext}',dpi=300)
    plt.close(fig)


def plots32(rows,out):
    fig,axs=plt.subplots(1,2,figsize=(8,3.5))
    for ax,key in zip(axs,('test_mae','test_rmse')):
        for i,model in enumerate(MODELS['3.2']):
            d={r['group']:r for r in rows if r['model']==model}; groups=[g for g in GROUPS['3.2'] if g in d]
            if groups: ax.bar([GROUPS['3.2'].index(g)+(.34*i-.17) for g in groups],[d[g][key+'_mean'] for g in groups],.34,yerr=[d[g][key+'_std'] or 0 for g in groups],capsize=3,label=model)
        ax.set_xticks(range(3),['Raw','TempoAnno','Oracle']); ax.set_ylabel(key.split('_')[1].upper()); ax.legend(); ax.grid(axis='y',alpha=.2)
    fig.tight_layout()
    for ext in ('png','svg'): fig.savefig(out/f'E3.2.{ext}',dpi=300)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(); p.add_argument('--task',choices=['3.1','3.2','all'],default='all'); p.add_argument('--allow-partial',action='store_true'); a=p.parse_args()
    out=ROOT/'results'/'summary'; out.mkdir(parents=True,exist_ok=True)
    for task in (GROUPS if a.task=='all' else (a.task,)):
        rows=collect(task,a.allow_partial)
        if not rows: continue
        agg=aggregate(rows); write_csv(out/f'E{task}_runs.csv',rows); write_csv(out/f'E{task}_summary.csv',agg)
        (plots31 if task=='3.1' else plots32)(agg,out)
        print(f'E{task}: {len(rows)} runs')
if __name__=='__main__': main()
