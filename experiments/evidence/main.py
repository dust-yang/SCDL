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
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT / "code"))
MECHANISMS = ('ARX', 'SOPDT', 'Wiener-Hammerstein')
POLES = (.2, .3, .4, .5, .6, .7, .8, .9, .95)
D = np.arange(26)


def ncc(u, y):
    u = u - u.mean(0)
    y = y - y.mean()
    return (u.T @ y) / np.maximum(np.linalg.norm(u, axis=0) * np.linalg.norm(y), 1e-15)


def arx(u, y, order=2):
    target = y[4:]
    hist = np.column_stack([np.ones(len(target))] +
                           [y[4-j:100-j] for j in range(1, order+1)])
    out = []
    for col in u[4:].T:
        a = np.column_stack([hist, col])
        beta = np.linalg.lstsq(a, target, rcond=None)[0]
        out.append(-np.mean((target-a@beta)**2))
    return np.array(out)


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
    return np.stack([ncc(u, y), arx(u, y), oe(u, y, 1), oe(u, y, 2)])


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


def figures(names, support, labels, truth, ids, out):
    folder = out/'figures'
    folder.mkdir()
    for j, rid in enumerate(ids):
        n = len(truth[j])
        fig, axes = plt.subplots(len(names), 1, figsize=(10, 2.0*len(names)), sharex=True, constrained_layout=True)
        for i, (ax, name) in enumerate(zip(axes, names)):
            im = ax.imshow(support[i,j].T, aspect='auto', origin='lower', vmin=0, vmax=1,
                           extent=(-.5,n-.5,-.5,25.5), cmap='Blues')
            ax.plot(truth[j], color='black', lw=1.2, label='Reference')
            ax.plot(labels[i,j], color='tab:red', lw=.8, ls='--', label='Label')
            ax.set_ylabel('Delay (steps)')
            ax.set_title(name, loc='left', fontsize=10)
        axes[0].legend(loc='upper right', ncol=2, fontsize=8)
        axes[-1].set_xlabel('Window')
        fig.colorbar(im, ax=axes, label='Relative candidate support', shrink=.75)
        fig.savefig(folder/f'{rid}_support.png', dpi=180)
        plt.close(fig)

        # Fixed windows; no selection based on performance.
        idx = (0, n//2, n-1)
        fig, axes = plt.subplots(len(idx), 1, figsize=(8, 7), constrained_layout=True)
        for ax, k in zip(axes, idx):
            for i, name in enumerate(names):
                ax.plot(D, support[i,j,k], label=name, lw=1.1)
            ax.axvline(truth[j,k], color='black', ls='--', label='Reference')
            ax.set(title=f'Window {k}', ylabel='Relative support', xlim=(0,25))
        axes[0].legend(ncol=3, fontsize=7)
        axes[-1].set_xlabel('Candidate delay (steps)')
        fig.savefig(folder/f'{rid}_windows.png', dpi=180)
        plt.close(fig)

    # Align each profile by its true delay; missing offsets are not padded.
    offsets = np.arange(-25,26)
    aligned = []
    fig, ax = plt.subplots(figsize=(8,4), constrained_layout=True)
    for i, name in enumerate(names):
        means = []
        for offset in offsets:
            d = truth+offset
            mask = (d>=0)&(d<=25)
            values = np.take_along_axis(support[i], np.clip(d,0,25)[...,None], -1)[...,0][mask]
            mean = values.mean() if len(values) else np.nan
            means.append(mean)
            aligned.append(dict(method=name, offset=int(offset), windows=len(values), mean_support=mean))
        ax.plot(offsets, means, label=name)
    ax.axvline(0, color='black', ls='--')
    ax.set(xlabel='Candidate delay - reference delay (steps)', ylabel='Mean relative support')
    ax.legend(ncol=3, fontsize=8)
    fig.savefig(folder/'reference_aligned.png', dpi=220)
    plt.close(fig)
    write_csv(out/'reference_aligned.csv', aligned)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--mechanism', choices=MECHANISMS)
    p.add_argument('--data-dir', type=Path)
    p.add_argument('--results-dir', type=Path, default=ROOT/'results'/'evidence')
    p.add_argument('--no-teacher', action='store_true')
    args = p.parse_args()
    run = args.run_dir.resolve()
    cfg = json.loads((run/'config.json').read_text(encoding='utf-8'))
    seed = cfg['parameters']['seed']
    mechanism = args.mechanism or cfg.get('mechanism')
    if mechanism is None:
        # Older archives have no explicit mechanism field.
        p.error('Specify --mechanism for an original TempoAnno archive')
    if cfg.get('mechanism', mechanism) != mechanism:
        p.error('Mechanism differs from the saved run')
    data = (args.data_dir or ROOT/'data'/mechanism).resolve()
    os.environ['TEP_DATA'] = str(data)
    os.environ['TEMPO_DEVICE'] = 'cpu'
    from dataset import load_observation, window
    tag = f"{cfg['parameters']['updates']}_pre"
    with np.load(run/'test'/f'{tag}.npz', allow_pickle=False) as v:
        ids = v['record_ids'].astype(str)
        local = v['base'].astype(int)
        final = np.floor(v['actions']+.5).astype(int)
        combined, policy, local_probability = (v[k].astype(float) for k in
                                               ('combined_score','probabilities','local_probability'))
    records = [load_observation(data/'semi-synthetic/UL_test'/f'{rid}.npz') for rid in ids]
    truth = []
    for rid in ids:
        with np.load(data/'evaluation/window_labels/UL_test'/f'{rid}.npz', allow_pickle=False) as v:
            truth.append(v['window_tau_steps'].astype(int))
    truth = np.stack(truth)
    if truth.shape != local.shape or truth.shape != final.shape:
        raise ValueError('Incompatible truth and predictions')
    # Each observation-only fit is independent of reference labels.
    raw = np.array([[observed(*window(r,k)) for k in range(r.count)] for r in records]).transpose(2,0,1,3)
    names = ['NCC','ARX-LS(2)','OE(1)','OE(2)']
    scores = list(raw)
    labels = [s.argmax(-1) for s in scores]
    ck = run/'fewshot/checkpoints'/f'hyrsm_seed{seed}.pt'
    if not args.no_teacher:
        if not ck.is_file():
            p.error('Missing HyRSM++ checkpoint; use --no-teacher to omit it')
        from fewshot import HyRSMFeatures
        teacher = HyRSMFeatures(seed, ck)
        s = np.stack([teacher.encode(r, return_embeddings=False)[0] for r in records])
        names.append('HyRSM++'); scores.append(s); labels.append(s.argmax(-1))
    names.extend(['sLSTM','TempoAnno'])
    scores.extend([combined, policy]); labels.extend([local, final])
    scores, labels = np.stack(scores), np.stack(labels)
    if not np.isfinite(scores).all():
        raise ValueError('Non-finite candidate scores')
    out = args.results_dir.resolve()/mechanism/str(seed)/datetime.now().strftime('%Y%m%d%H%M%S')
    out.mkdir(parents=True, exist_ok=False)
    support = summarize(names,scores,labels,truth,ids,cfg.get('held_mode',6),out)
    np.savez_compressed(out/'candidate_evidence.npz', methods=np.array(names), record_ids=ids,
                        raw_scores=scores, relative_support=support, truth=truth, labels=labels,
                        local_probability=local_probability, policy_probability=policy)
    (out/'config.json').write_text(json.dumps(dict(run_dir=str(run), data_dir=str(data),
                              mechanism=mechanism, seed=seed, checkpoint=tag), indent=2), encoding='utf-8')
    figures(names,support,labels,truth,ids,out)
    print(out)


if __name__ == '__main__':
    main()
