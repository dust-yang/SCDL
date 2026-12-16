"""Compare each mode when seen and held out, using fixed final predictions."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

SEEDS = {1,11,101,1001,2026}
ROOT = Path(__file__).resolve().parents[2]


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs', nargs='+', required=True, type=Path)
    p.add_argument('--data-dir', type=Path, default=ROOT/'data'/'ARX')
    p.add_argument('--output', type=Path, default=ROOT/'outputs'/'holdout'/'summary')
    args=p.parse_args()
    records={}
    for run in args.runs:
        cfg=json.loads((run/'config.json').read_text())
        held=cfg.get('held_mode',6); seed=cfg['parameters']['seed']
        if cfg['parameters']['updates']!=1200 or cfg.get('mechanism','ARX')!='ARX' or 'ablation' in cfg:
            p.error('Use the fixed 1200-update ARX TANO runs')
        if (held,seed) in records: p.error('Select one run per fold and seed')
        with np.load(run/'TANO'/'predictions.npz',allow_pickle=False) as v:
            by_mode={}
            for rid in v['record_ids'].astype(str):
                a=v[f'{rid}/actions']
                mode=int(rid.split('_')[0][4:])
                with np.load(args.data_dir/'evaluation/window_labels/UL_test'/f'{rid}.npz',allow_pickle=False) as y:
                    e=np.floor(a+.5).astype(int)-y['window_tau_steps'].astype(int)
                by_mode[mode]=np.array([100*(e==0).mean(),np.abs(e).mean(),np.sqrt((e**2).mean()),np.abs(np.diff(e)).mean()])
        if set(by_mode)!=set(range(1,7)): p.error('Expected six test modes per run')
        records[held,seed]=by_mode
    if set(records)!={(m,s) for m in range(1,7) for s in SEEDS}: p.error('Supply six folds for all five seeds')
    rows=[]; unseen=[]
    for m in range(1,7):
        a=np.array([np.mean([records[h,s][m][0] for h in range(1,7) if h!=m]) for s in sorted(SEEDS)])
        b=np.array([records[m,s][m] for s in sorted(SEEDS)])
        for condition,vals in [('Seen',a),('Unseen',b[:,0])]:
            rows.append(dict(mode=m,condition=condition,mean=vals.mean(),std=vals.std(ddof=1)))
        unseen.append(b)
    table=[]
    for m,arr in [*enumerate(unseen,1),('Average',np.mean(unseen,axis=0))]:
        row=dict(mode=m)
        for k,v in zip(('acc','mae','rmse','delta_mae'),arr.T):
            row[k+'_mean']=v.mean();row[k+'_std']=v.std(ddof=1)
        table.append(row)
    args.output.mkdir(parents=True,exist_ok=True)
    write_csv(args.output/'seen_unseen.csv',rows);write_csv(args.output/'unseen_metrics.csv',table)


if __name__=='__main__': main()
