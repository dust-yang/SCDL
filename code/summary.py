"""Summarize the fixed final checkpoint of each run."""
import argparse
import csv
import json
import os
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(run, data, tag, held):
    with np.load(run / 'test' / f'{tag}.npz', allow_pickle=False) as v:
        ids = v['record_ids'].astype(str)
        local = v['base'].astype(int)
        final = np.floor(v['actions'] + .5).astype(int)
    truth = []
    for rid in ids:
        with np.load(data / 'evaluation/window_labels/UL_test' / f'{rid}.npz', allow_pickle=False) as v:
            truth.append(v['window_tau_steps'].astype(int))
    truth = np.stack(truth)
    if local.shape != truth.shape or final.shape != truth.shape:
        raise ValueError(f'{run}: incompatible truth and predictions')
    modes = np.array([int(rid.split('_')[0][4:]) for rid in ids])
    if sorted(modes.tolist()) != list(range(1, 7)):
        raise ValueError(f'{run}: expected six distinct test modes')
    # Teacher and warm-start performance are evaluated only after training.
    from dataset import load_observation
    import fewshot
    cfg = json.loads((run / 'config.json').read_text(encoding='utf-8'))
    seed = cfg['parameters']['seed']
    fewshot.DATA = data
    teacher = fewshot.HyRSMFeatures(seed, run / 'fewshot/checkpoints' / f'hyrsm_seed{seed}.pt')
    teacher_scores = np.stack([teacher.encode(load_observation(data / 'semi-synthetic/UL_test' / f'{rid}.npz'), return_embeddings=False)[0] for rid in ids])
    teacher_pred = teacher_scores.argmax(-1)
    with np.load(run / 'test/0_pre.npz', allow_pickle=False) as v:
        initial = v['base'].astype(int)
        if not np.array_equal(v['record_ids'].astype(str), ids):
            raise ValueError('Initial and final record order differs')
    with (run / 'fewshot/ul_train_anchors.csv').open(encoding='utf-8') as f:
        anchors = list(csv.DictReader(f))
    correct = 0
    for anchor in anchors:
        with np.load(data / 'evaluation/window_labels/UL_train' / f"{anchor['record_id']}.npz", allow_pickle=False) as v:
            correct += int(int(anchor['tau_steps']) == v['window_tau_steps'][int(anchor['window_idx'])])
    rows = []
    for split, mask in [('all', modes > 0), ('seen', modes != held), ('unseen', modes == held)]:
        y, b, a = truth[mask], local[mask], final[mask]
        row = dict(split=split, windows=int(y.size), teacher_acc=100*(teacher_pred[mask]==y).mean(), initial_acc=100*(initial[mask]==y).mean(), anchors=len(anchors), anchor_correct=correct, anchor_acc=100*correct/len(anchors) if anchors else float('nan'))
        for name, p in [('local', b), ('tempo', a)]:
            e = p - y
            row.update({f'{name}_acc': 100 * (e == 0).mean(),
                        f'{name}_mae': np.abs(e).mean(),
                        f'{name}_rmse': np.sqrt((e**2).mean()),
                        f'{name}_delta_mae': np.abs(np.diff(e, axis=1)).mean()})
        row['COR'] = int(((b != y) & (a == y)).sum())
        row['DAM'] = int(((b == y) & (a != y)).sum())
        row['NC'] = row['COR'] - row['DAM']
        rows.append(row)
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
    p.add_argument('--results-dir', type=Path, default=ROOT / 'results')
    p.add_argument('--data-dir', type=Path, help='Test data for relocated archives')
    p.add_argument('--group', help='Group name for imported runs without experiment metadata')
    p.add_argument('--output', type=Path)
    p.add_argument('--updates', type=int, default=1200)
    p.add_argument('--device', choices=('cpu', 'cuda', 'auto'), default='cpu')
    args = p.parse_args()
    os.environ['TEMPO_DEVICE'] = args.device
    runs = args.runs or sorted(f.parent for f in args.results_dir.rglob('config.json')
                               if (f.parent / 'test' / f'{args.updates}_pre.npz').is_file()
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
