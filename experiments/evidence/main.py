"""Compare observed candidate evidence with reference delays after training."""
import argparse
import csv
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT / "experiments" / "tep"))
MECHANISMS = ('ARX', 'SOPDT', 'Wiener-Hammerstein')
POLES = (.2, .3, .4, .5, .6, .7, .8, .9, .95)
D = np.arange(26)


def ncc(u, y):
    u = u - u.mean(0)
    y = y - y.mean()
    return (u.T @ y) / np.maximum(np.linalg.norm(u, axis=0) * np.linalg.norm(y), 1e-15)


def oe(u, y, order):
    best = np.full(26, np.inf)
    time = np.arange(100)
    for a in POLES:
        f = lfilter([1-a], [1, -a], u, axis=0)
        if order == 2:
            f = lfilter([1-a], [1, -a], f, axis=0)
        h = np.column_stack([np.ones(100), a**time] +
                            ([time*a**time] if order == 2 else []))
        q = np.linalg.qr(h)[0]
        r = y-q@(q.T@y)
        v = f-q@(q.T@f)
        rss = r@r-(r@v)**2/np.maximum((v*v).sum(0), 1e-15)
        best = np.minimum(best, np.maximum(rss, 0)/100)
    return -best


def observed(x, y):
    u = x[np.arange(25, 125)[:, None]-D[None, :]]
    return np.stack([ncc(u, y), oe(u, y, 1), oe(u, y, 2)])


def relative(s):
    low = s.min(-1, keepdims=True)
    span = s.max(-1, keepdims=True)-low
    return np.divide(s-low, span, out=np.zeros_like(s), where=span > 0)


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def summarize(names, scores, labels, truth, ids, held, out):
    support = relative(scores)
    rows, summary = [], []
    modes = np.array([int(r.split('_')[0][4:]) for r in ids])
    for i, name in enumerate(names):
        s, v, pred = scores[i], support[i], labels[i]
        best = s.argmax(-1)
        tv = np.take_along_axis(s, truth[..., None], -1)[..., 0]
        rank = 1 + (s > tv[..., None]).sum(-1) + .5*((s == tv[..., None]).sum(-1)-1)
        true_support = np.take_along_axis(v, truth[..., None], -1)[..., 0]
        top = np.sort(v, axis=-1)
        margin = top[..., -1]-top[..., -2]
        for j, rid in enumerate(ids):
            for k, t in enumerate(truth[j]):
                rows.append(dict(method=name, record=rid, window=k, truth=int(t),
                                 label=int(pred[j,k]), candidate_argmax=int(best[j,k]),
                                 rank=rank[j,k], true_support=true_support[j,k], margin=margin[j,k]))
        for group, mask in [('all', modes > 0), ('seen', modes != held), ('unseen', modes == held)]:
            if not mask.any():
                continue
            e = pred[mask]-truth[mask]
            summary.append(dict(method=name, split=group, windows=e.size,
                                acc=100*(e==0).mean(), mae=np.abs(e).mean(),
                                rmse=np.sqrt((e**2).mean()), delta_mae=np.abs(np.diff(e,axis=1)).mean(),
                                candidate_top1=100*(best[mask]==truth[mask]).mean(),
                                top3=100*(rank[mask]<=3).mean(), mean_rank=rank[mask].mean(),
                                mean_true_support=true_support[mask].mean(), mean_margin=margin[mask].mean()))
    write_csv(out/'windows.csv', rows)
    write_csv(out/'summary.csv', summary)
    return support


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--mechanism', choices=MECHANISMS)
    p.add_argument('--data-dir', type=Path)
    p.add_argument('--results-dir', type=Path, default=ROOT/'outputs'/'evidence')
    args = p.parse_args()
    run = args.run_dir.resolve()
    cfg = json.loads((run/'config.json').read_text(encoding='utf-8'))
    seed = cfg['parameters']['seed']
    mechanism = args.mechanism or cfg.get('mechanism')
    if mechanism is None:
        p.error('Specify --mechanism')
    if cfg.get('mechanism', mechanism) != mechanism:
        p.error('Mechanism differs from the saved run')
    data = (args.data_dir or ROOT/'data'/mechanism).resolve()
    os.environ['TEP_DATA'] = str(data)
    os.environ['TANO_DEVICE'] = 'cpu'
    from dataset import load_observation, window
    tag = f"{cfg['parameters']['updates']}_pre"
    with np.load(run/'TANO'/'predictions.npz', allow_pickle=False) as v:
        ids = v['record_ids'].astype(str)
        final = np.stack([np.floor(v[f'{rid}/actions']+.5).astype(int) for rid in ids])
        policy = np.stack([v[f'{rid}/probabilities'] for rid in ids])
    records = [load_observation(data/'semi-synthetic/UL_test'/f'{rid}.npz') for rid in ids]
    truth = []
    for rid in ids:
        with np.load(data/'evaluation/window_labels/UL_test'/f'{rid}.npz', allow_pickle=False) as v:
            truth.append(v['window_tau_steps'].astype(int))
    truth = np.stack(truth)
    if truth.shape != final.shape:
        raise ValueError('Incompatible truth and predictions')
    # Each observation-only fit is independent of reference labels.
    raw = np.array([[observed(*window(r,k)) for k in range(r.count)] for r in records]).transpose(2,0,1,3)
    names = ['NCC','OE(1)','OE(2)']
    scores = list(raw)
    labels = [s.argmax(-1) for s in scores]
    names.append('TANO'); scores.append(policy); labels.append(final)
    scores, labels = np.stack(scores), np.stack(labels)
    if not np.isfinite(scores).all():
        raise ValueError('Non-finite candidate scores')
    out = args.results_dir.resolve()/mechanism/str(seed)/datetime.now().strftime('%Y%m%d%H%M%S')
    out.mkdir(parents=True, exist_ok=False)
    support = summarize(names,scores,labels,truth,ids,cfg.get('held_mode',6),out)
    np.savez_compressed(out/'candidate_evidence.npz', methods=np.array(names), record_ids=ids,
                        raw_scores=scores, relative_support=support, truth=truth, labels=labels,
                        policy_probability=policy)
    (out/'config.json').write_text(json.dumps(dict(run_dir=str(run), data_dir=str(data),
                              mechanism=mechanism, seed=seed, checkpoint=tag), indent=2), encoding='utf-8')
    print(out)


if __name__ == '__main__':
    main()
