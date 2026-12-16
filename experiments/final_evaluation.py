"""Evaluate the fixed final TANO model; no intermediate-model metrics."""
import csv
import json
from pathlib import Path
import numpy as np
import torch


def evaluate(run):
    import dataset as ds
    from slstm import RelationSLSTM
    from train import DEVICE, build_cache, encode, build_relation_record, update_distribution, set_decision_features
    from unirl import UniAgent, state, rollout, features

    torch.set_num_threads(1)
    cfg = json.loads((run / 'config.json').read_text())
    # Dataset and device are set by the phase runner before imports.
    out = run / 'TANO'
    ck = torch.load(out / 'model.pt', map_location=DEVICE, weights_only=True)
    if ck['u'] != cfg['parameters']['updates']:
        raise ValueError('Unexpected decision endpoint')
    test = ds.visible_records('ul_test_seen') + ds.visible_records('ul_test_unseen')
    model = RelationSLSTM().to(DEVICE)
    model.load_state_dict(ck['model'])
    cal = ck['cal']
    cache = build_cache(test)
    enc = [encode(model, r, cache, components=True) for r in test]
    rr = [build_relation_record(r, (v[0]-v[0].max(1, keepdims=True))*cal['scale'], v[1], {})
          for r, v in zip(test, enc)]
    static = dict(mean=np.asarray(cal['mu'], 'f'), std=np.asarray(cal['sd'], 'f'),
                  observation={r.rid: features(r) for r in test})
    update_distribution(rr, cal['temperature'], static)
    set_decision_features(rr, enc)
    c, f = state(rr[0], 0, [])
    agent = UniAgent(len(c), f.shape[-1], cal['temperature'])
    agent.a.load_state_dict(ck['actor'])
    agent.q.load_state_dict(ck['q'])
    actions, probabilities, shifts, _ = rollout(rr, agent)
    labels = [np.floor(a + .5).astype(int) for a in actions]
    truth = [ds.load_window_truth(r.rid, 'UL_test') for r in test]
    arrays = {}
    rows = []
    errors, changes, ranks = [], [], []
    for r, a, p, sh, pred, y in zip(test, actions, probabilities, shifts, labels, truth):
        e = pred - y
        errors.extend(e)
        changes.extend(np.abs(np.diff(e)))
        t = p[np.arange(len(y)), y]
        rank = 1 + (p > t[:, None]).sum(1) + .5*((p == t[:, None]).sum(1)-1)
        ranks.extend(rank)
        for key, value in dict(actions=a, probabilities=p, shift=sh).items():
            arrays[f'{r.rid}/{key}'] = value
        for k in range(len(y)):
            rows.append(dict(record_id=r.rid, window_idx=k, truth=int(y[k]),
                             label=int(pred[k]), action=float(a[k]), rank=float(rank[k])))
    np.savez_compressed(out / 'predictions.npz', record_ids=np.array([r.rid for r in test]), **arrays)
    with (out / 'predictions.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    e, rank = np.asarray(errors), np.asarray(ranks)
    metrics = dict(windows=len(e), edges=len(changes), acc=float((e==0).mean()),
                   mae=float(np.abs(e).mean()), rmse=float(np.sqrt((e**2).mean())),
                   delta_mae=float(np.mean(changes)), mean_rank=float(rank.mean()),
                   top3=float((rank<=3).mean()),
                   **{f'within{d}':float((np.abs(e)<=d).mean()) for d in (1,2,3)})
    (out / 'metrics.json').write_text(json.dumps(metrics, indent=2)+'\n', encoding='utf-8')
    print(metrics, flush=True)
