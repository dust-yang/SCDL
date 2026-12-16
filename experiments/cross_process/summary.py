"""Aggregate Batch Distillation results at the fixed training endpoint."""
import argparse
import csv
import json
from pathlib import Path
import statistics
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent / "code"))
from settings import DEFAULTS

from baseline_config import DEEP, WEAK, METHODS, NAMES, SEEDS, PRE_EPOCHS, FINE_LR
METRICS = ('acc', 'mae', 'rmse', 'delta_mae')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(root, plots=False, tano_only=False, methods=None, tano_run_dir=None):
    selected = tuple(dict.fromkeys(methods or (('TANO',) if tano_only else METHODS)))
    tano_root = tano_run_dir or root
    if tano_only and selected != ('TANO',):
        raise ValueError('Conflicting method selection')
    rows = []
    for seed in SEEDS if 'TANO' in selected else ():
        runs = list((tano_root/'TANO'/str(seed)).glob('*/status.json'))
        if len(runs) != 1 or any(read(runs[0]).get(p) != 'complete' for p in ('fewshot','train','test')):
            raise ValueError(f'TANO seed {seed}: expected exactly one completed run')
        run = runs[0].parent
        cfg = read(run/'config.json')['parameters']
        if cfg != dict(DEFAULTS, seed=seed):
            raise ValueError(f'Nonstandard training budget: {run}')
        end = read(run/'TANO/metrics.json')
        complete = read(run/'TANO/complete.json')
        expected = cfg['pretrain_steps'] + ((cfg['updates'] - 1) // cfg['interval']) * cfg['refresh_steps']
        if complete['encoder_updates'] != expected or complete['rl_updates'] != cfg['updates']:
            raise ValueError(f'Incomplete training: {run}')
        if end['windows'] != 454:
            raise ValueError(f'Unexpected evaluation count: {run}')
        rows.append(dict(method='TANO',seed=seed,**{k:end[k] for k in METRICS}))

    for method in selected:
        if method == 'TANO':
            continue
        for seed in (1,) if method in WEAK else SEEDS:
            folder = root/'baselines'/method/str(seed)
            final = folder/read(folder/'final.json')['directory']
            job = read(final/'job.json')
            expected_method = 'timesiam_fine' if method == 'timesiam' else method
            if (job['seed'] != seed or job['limit'] != DEEP.get(method, 1)
                    or job['method'] != expected_method or job['fold'] != 0 or job['smoke']
                    or not read(final/'status.json')['complete']):
                raise ValueError(f'Nonstandard or incomplete training: {final}')
            if method == 'mt' and job['horizon'] != DEEP[method]:
                raise ValueError(f'Nonstandard Mean Teacher schedule: {final}')
            if method == 'timesiam':
                pre = read(folder/'pretrain/job.json')
                if (pre['limit'] != PRE_EPOCHS or pre['seed'] != seed or pre['smoke']
                        or not read(folder/'pretrain/status.json')['complete'] or job['lr'] != FINE_LR):
                    raise ValueError(f'Nonstandard pretraining budget: {folder}')
            m = read(final/'metrics.json')['test/all']
            if m['n'] != 454 or m['edges'] != 431:
                raise ValueError(f'Unexpected evaluation count: {final}')
            rows.append(dict(method=NAMES[method],seed=seed,acc=m['accuracy'],**{k:m[k] for k in METRICS[1:]}))
    for row in rows:
        row['acc'] *= 100
    methods = tuple(NAMES[m] for m in METHODS if m in selected and m != 'TANO') + (('TANO',) if 'TANO' in selected else ())
    aggregate = []
    for method in methods:
        group = [r for r in rows if r['method']==method]
        result = dict(method=method,seeds=len(group))
        for k in METRICS:
            values = [r[k] for r in group]
            result.update({k+'_mean':statistics.mean(values),k+'_std':statistics.stdev(values) if len(values)>1 else ''})
        aggregate.append(result)
    write(root/'seed_summary.csv',rows)
    write(root/'aggregate.csv',aggregate)
    if plots:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1,4,figsize=(16,4.5))
        for ax, key, label in zip(axes,METRICS,('Accuracy (%)','MAE (s)','RMSE (s)','ΔMAE (s)')):
            for i,m in enumerate(methods):
                vals = [r[key] for r in rows if r['method']==m]
                ax.scatter([i]*len(vals),vals,alpha=.7)
                ax.errorbar(i,statistics.mean(vals),yerr=statistics.stdev(vals) if len(vals)>1 else None,fmt='k_',capsize=3)
            ax.set_xticks(range(len(methods)), ['TCN' if m=='Supervised TCN' else m for m in methods],rotation=55,ha='right')
            ax.set_ylabel(label)
        fig.tight_layout(); fig.savefig(root/'performance.png',dpi=180); plt.close(fig)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--plots',action='store_true')
    p.add_argument('--tano-only',action='store_true')
    p.add_argument('--methods',choices=METHODS,nargs='+')
    p.add_argument('--tano-run-dir',type=Path,help='Use completed TANO runs from a separate directory')
    a=p.parse_args()
    summarize(a.run_dir.resolve(),a.plots,a.tano_only,a.methods,
              a.tano_run_dir.resolve() if a.tano_run_dir else None)
