"""Aggregate the five independent E7 runs at their fixed endpoints."""
import argparse
import csv
import json
from pathlib import Path
import statistics

SEEDS = (1, 11, 101, 1001, 2026)
METRICS = ('acc', 'mae', 'rmse', 'delta_mae')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(root, plots=False):
    rows = []
    for seed in SEEDS:
        runs = list((root/'tempo'/str(seed)).glob('*/status.json'))
        if len(runs) != 1 or any(read(runs[0]).get(p) != 'complete' for p in ('fewshot','train','test','conlabel')):
            raise ValueError(f'TempoAnno seed {seed}: expected exactly one completed run')
        run = runs[0].parent
        cfg = read(run/'config.json')['parameters']
        if any(cfg[k] != v for k,v in dict(seed=seed, epochs=100, warm=174, updates=1200, refresh_steps=174, interval=100).items()):
            raise ValueError(f'Nonstandard training budget: {run}')
        end = next(r for r in read(run/'test/metrics.json') if r['tag']=='1200_pre')
        if end['windows'] != 454:
            raise ValueError(f'Unexpected evaluation count: {run}')
        rows.append(dict(method='TempoAnno',seed=seed,**{k:end['rl'][k] for k in METRICS}))
        for method, name in [('tcn','Supervised TCN'),('timesiam','TimeSiam')]:
            folder = root/'baselines'/method/str(seed)
            final = folder/read(folder/'final.json')['directory']
            job = read(final/'job.json')
            if job['seed'] != seed or job['limit'] != (1200 if method=='tcn' else 50):
                raise ValueError(f'Nonstandard training budget: {final}')
            if method=='timesiam' and read(folder/'pretrain/job.json')['limit'] != 100:
                raise ValueError(f'Nonstandard pretraining budget: {folder}')
            m = read(final/'metrics.json')['test/all']
            if m['n'] != 454 or m['edges'] != 431:
                raise ValueError(f'Unexpected evaluation count: {final}')
            rows.append(dict(method=name,seed=seed,acc=m['accuracy'],**{k:m[k] for k in METRICS[1:]}))
    for row in rows:
        row['acc'] *= 100
    methods = ('Supervised TCN','TimeSiam','TempoAnno')
    aggregate = []
    for method in methods:
        group = [r for r in rows if r['method']==method]
        result = dict(method=method,seeds=len(group))
        for k in METRICS:
            values = [r[k] for r in group]
            result.update({k+'_mean':statistics.mean(values),k+'_std':statistics.stdev(values)})
        aggregate.append(result)
    write(root/'seed_summary.csv',rows)
    write(root/'aggregate.csv',aggregate)
    if plots:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1,4,figsize=(12,3.5))
        for ax, key, label in zip(axes,METRICS,('Accuracy (%)','MAE (s)','RMSE (s)','ΔMAE (s)')):
            for i,m in enumerate(methods):
                vals = [r[key] for r in rows if r['method']==m]
                ax.scatter([i]*len(vals),vals,alpha=.7)
                ax.errorbar(i,statistics.mean(vals),yerr=statistics.stdev(vals),fmt='k_',capsize=3)
            ax.set_xticks(range(3),['TCN','TimeSiam','TempoAnno'],rotation=20)
            ax.set_ylabel(label)
        fig.tight_layout(); fig.savefig(root/'performance.png',dpi=180); plt.close(fig)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--plots',action='store_true')
    a=p.parse_args(); summarize(a.run_dir.resolve(),a.plots)
