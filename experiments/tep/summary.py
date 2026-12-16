"""Summarize the fixed final checkpoint of each run."""
import argparse
import csv
import json
import os
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(run, data, tag, held):
    errors = {}
    with np.load(run/'TANO'/'predictions.npz', allow_pickle=False) as v:
        for rid in v['record_ids'].astype(str):
            with np.load(data/'evaluation/window_labels/UL_test'/f'{rid}.npz', allow_pickle=False) as y:
                e = np.floor(v[f'{rid}/actions']+.5).astype(int)-y['window_tau_steps'].astype(int)
            errors[int(rid.split('_')[0][4:])] = e
    if set(errors) != set(range(1,7)):
        raise ValueError('Expected six test modes')
    rows = []
    for split, modes in [('all', range(1,7)), ('seen', [m for m in errors if m!=held]), ('unseen',[held])]:
        e = np.concatenate([errors[m] for m in modes])
        delta = np.concatenate([np.abs(np.diff(errors[m])) for m in modes])
        rows.append(dict(split=split, windows=len(e), acc=100*(e==0).mean(),
                         mae=np.abs(e).mean(), rmse=np.sqrt((e**2).mean()), delta_mae=delta.mean()))
    return rows


def summarize(rows):
    keys = [k for k in rows[0] if k not in ('group', 'seed', 'run', 'split', 'windows')]
    result = []
    for group, split in sorted({(r['group'], r['split']) for r in rows}):
        part = [r for r in rows if r['group'] == group and r['split'] == split]
        seeds = sorted({r['seed'] for r in part})
        row = dict(group=group, split=split, seeds=len(seeds), runs=len(part), windows=part[0]['windows'])
        for key in keys:
            values = [np.mean([r[key] for r in part if r['seed'] == seed]) for seed in seeds]
            row[key + '_mean'] = np.mean(values)
            row[key + '_std'] = np.std(values, ddof=1) if len(values) > 1 else ''
        result.append(row)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs', nargs='+', type=Path)
    p.add_argument('--results-dir', type=Path, default=ROOT / 'outputs')
    p.add_argument('--data-dir', type=Path, help='Test data for relocated archives')
    p.add_argument('--group', help='Group name for imported runs without experiment metadata')
    p.add_argument('--output', type=Path)
    p.add_argument('--updates', type=int, default=1200)
    p.add_argument('--device', choices=('cpu', 'cuda', 'auto'), default='cpu')
    args = p.parse_args()
    os.environ['TANO_DEVICE'] = args.device
    runs = args.runs or sorted(f.parent for f in args.results_dir.rglob('config.json')
                               if (f.parent / 'TANO' / 'predictions.npz').is_file()
                               and (f.parent / 'status.json').is_file()
                               and not any(k in json.loads(f.read_text(encoding='utf-8')) for k in ('ablation', 'held_mode')))
    if not runs:
        p.error('No evaluated runs found')
    rows = []
    for run in runs:
        cfg = json.loads((run / 'config.json').read_text(encoding='utf-8'))
        params = cfg['parameters']
        if params['updates'] != args.updates:
            raise ValueError(f'{run}: training budget differs from --updates')
        held = cfg.get('held_mode', 6)
        group = cfg.get('mechanism') or next((part for part in reversed(run.parts) if part in ('ARX','SOPDT','Wiener-Hammerstein')), None) or args.group
        if not group:
            p.error('Use --group for imported runs without experiment metadata')
        if group.startswith('Mode') and group != f'Mode{held}':
            raise ValueError('Imported held mode differs from its configuration')
        if group not in ('ARX','SOPDT','Wiener-Hammerstein'):
            raise ValueError(f'Unknown mechanism: {group}')
        data = (args.data_dir or ROOT / 'data' / group).resolve()
        for r in evaluate(run, data, f'{args.updates}_pre', held):
            rows.append(dict(group=group, seed=params['seed'], run=str(run.resolve()), **r))
    out = args.output or args.results_dir / 'summary'
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / 'endpoints.csv', rows)
    aggregate = summarize(rows)
    write_csv(out / 'aggregate.csv', aggregate)
    print(out)


if __name__ == '__main__':
    main()
