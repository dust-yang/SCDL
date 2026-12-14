"""Annotate observed I/O with a saved TempoAnno model."""
import argparse
import csv
import json
import os
import sys
from pathlib import Path
import numpy as np
import torch

sys.path.append(str(Path(__file__).resolve().parents[2] / "code"))


def annotate(run, inputs=None, checkpoint=None, output=None):
    cfg = json.loads((run / 'config.json').read_text(encoding='utf-8'))
    ablation = cfg.get('ablation', 'full')
    os.environ['TEP_DATA'] = cfg['data_dir']
    os.environ['TEMPO_DEVICE'] = cfg.get('device', 'cpu')
    from dataset import load_observation, visible_records, STEP_MINUTES
    from slstm import RelationSLSTM
    from train import DEVICE, build_cache, encode, build_relation_record, update_distribution, set_decision_features
    from unirl import UniAgent, state, rollout, features

    updates = cfg['parameters']['updates']
    checkpoint = checkpoint or run / 'train' / f'{updates}_pre.pt'
    output = output or run / 'conlabel'
    torch.set_num_threads(1)
    records = ([load_observation(path) for path in inputs] if inputs else
               [r for split in ('ul_test_seen', 'ul_test_unseen') for r in visible_records(split)])
    if not records or len({r.rid for r in records}) != len(records):
        raise ValueError('Input record names must be nonempty and unique')
    cache = build_cache(records)
    ck = torch.load(checkpoint, map_location=DEVICE, weights_only=True)
    model = RelationSLSTM(dynamic=ablation != "B").to(DEVICE)
    model.load_state_dict(ck['model'])
    cal = ck['cal']
    enc = [encode(model, rec, cache, components=True) for rec in records]
    rr = [build_relation_record(rec, (s-s.max(1, keepdims=True))*cal['scale'], z, {}) for rec, (s, z, _, _, _) in zip(records, enc)]
    static = dict(mean=np.asarray(cal['mu'], 'f'), std=np.asarray(cal['sd'], 'f'),
                  observation={r.rid: features(r) for r in records})
    update_distribution(rr, cal['temperature'], static)
    set_decision_features(rr, enc)
    c, f = state(rr[0], 0, [])
    agent = UniAgent(len(c), f.shape[-1], cal['temperature'], ablation)
    agent.a.load_state_dict(ck['actor'])
    groups = {}
    for i, rec in enumerate(records):
        groups.setdefault(rec.count, []).append(i)
    output.mkdir(parents=True, exist_ok=True)
    arrays, rows = {}, []
    for indices in groups.values():
        a, p, sh, _ = rollout([rr[i] for i in indices], agent)
        for j, i in enumerate(indices):
            rec, r = records[i], rr[i]
            labels = np.floor(a[j]+.5).astype(int)
            local = r['sc'].argmax(1)
            for key, val in dict(local=local, tau_steps=labels,
                    continuous_action=a[j], tau_minutes=a[j]*STEP_MINUTES,
                    candidate_probability=p[j], shift=sh[j]).items():
                arrays[f'{rec.rid}/{key}'] = val
            for k in range(rec.count):
                rows.append(dict(record_id=rec.rid, window_idx=k, local=int(local[k]),
                                 tau_steps=int(labels[k]), continuous_action=float(a[j,k]),
                                 tau_minutes=float(a[j,k]*STEP_MINUTES), support=float(p[j,k].max())))
    np.savez_compressed(output / 'labels.npz', **arrays)
    with (output / 'labels.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    from test import record_figures
    record_figures(output, [r.rid for r in records],
                   [arrays[f'{r.rid}/local'] for r in records],
                   [arrays[f'{r.rid}/continuous_action'] for r in records],
                   [arrays[f'{r.rid}/candidate_probability'] for r in records])
    print(f'Annotated {len(records)} records, {len(rows)} windows', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--input', nargs='+', type=Path)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    annotate(args.run_dir.resolve(), args.input, args.checkpoint, args.output)
