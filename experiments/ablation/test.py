"""Evaluate saved checkpoints after training."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch
from dataset import visible_records, load_window_truth
from slstm import RelationSLSTM
from train import DEVICE, build_cache, encode, build_relation_record, update_distribution, dump, set_decision_features, candidate_values, value_summary
from unirl import UniAgent, state, rollout, features

def metrics(base, a, y):
    p = np.floor(a + 0.5).astype(int)
    b = base.astype(int)
    c = (b != y) & (p == y)
    d = (b == y) & (p != y)

    def m(q):
        e = q - y
        return dict(acc=float((e == 0).mean()), mae=float(np.abs(e).mean()), rmse=float(np.sqrt((e ** 2).mean())), delta_mae=float(np.abs(np.diff(q, axis=1) - np.diff(y, axis=1)).mean()))
    return dict(local=m(b), rl=m(p), COR=int(c.sum()), DAM=int(d.sum()), NC=int(c.sum() - d.sum()), windows=int(y.size))

def score_metrics(pure, dyn, fused, y):
    a = pure.argmax(-1)
    has_dynamic = np.isfinite(dyn).all()
    b = dyn.argmax(-1)
    f = fused
    result = {}
    for name, score in [('pure', pure), ('dynamic', dyn)]:
        if name == 'dynamic' and not has_dynamic:
            result.update({name + '_' + key: None for key in ('acc', 'mae', 'rank', 'top3')})
            continue
        t = np.take_along_axis(score, y[..., None], axis=-1)[..., 0]
        rank = 1 + (score > t[..., None]).sum(-1) + 0.5 * ((score == t[..., None]).sum(-1) - 1)
        pred = score.argmax(-1)
        result.update({name + '_acc': float((pred == y).mean()), name + '_mae': float(np.abs(pred - y).mean()), name + '_rank': float(rank.mean()), name + '_top3': float((rank <= 3).mean())})
    result.update(fusion_cor=int(((a != y) & (f == y)).sum()), fusion_dam=int(((a == y) & (f != y)).sum()), both_wrong=int(((a != y) & (b != y)).sum()) if has_dynamic else None, dyn_correct_rel_wrong=int(((a != y) & (b == y)).sum()) if has_dynamic else None)
    return result


def checkpoint_order(path):
    step, phase = path.stem.split('_')
    return int(step), phase == 'post'


def write_metrics(folder, rows):
    dump(folder / 'metrics.json', rows)
    flat = []
    for row in rows:
        flat.append(dict(tag=row['tag'], **{
            f'{name}_{key}': value for name in ('local', 'rl')
            for key, value in row[name].items()
        }, **{k: v for k, v in row.items() if k not in ('tag', 'local', 'rl')}))
    with (folder / 'metrics.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    tags = [r['tag'] for r in rows]
    for key in ('acc', 'mae', 'rmse', 'delta_mae'):
        scale = 100 if key == 'acc' else 1
        plot_lines(folder, key, tags,
                   {label: [scale*r[name][key] for r in rows]
                    for label, name in (('sLSTM', 'local'), ('Uni-RL', 'rl'))},
                   'Accuracy (%)' if key == 'acc' else key.upper()+' (steps)')
    plot_lines(folder, 'corrections', tags,
               {key: [r[key] for r in rows] for key in ('COR', 'DAM', 'NC')}, 'Windows')
    plot_lines(folder, 'score_comparison', tags,
               {'Relation head': [100*r['pure_acc'] for r in rows],
                **({'Dynamic evidence': [100*r['dynamic_acc'] for r in rows]} if rows[0]['dynamic_acc'] is not None else {}),
                'Combined': [100*r['local']['acc'] for r in rows],
                'Uni-RL': [100*r['rl']['acc'] for r in rows]}, 'Accuracy (%)')
    if all('Q_span' in r for r in rows):
        plot_lines(folder, 'candidate_values', tags,
                   {key: [r[key+'_span'] for r in rows] for key in ('R', 'F', 'Q')},
                   'Mean candidate value range')


def save_figure(folder, name, fig):
    import matplotlib.pyplot as plt
    figures = folder / 'figures'
    figures.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(figures / (name+'.png'), dpi=160)
    plt.close(fig)


def plot_lines(folder, name, x, series, ylabel, xlabel='Checkpoint'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for label, values in series.items():
        ax.plot(x, values, label=label, linewidth=1.4)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    if isinstance(x[0], str):
        ax.tick_params(axis='x', rotation=65, labelsize=8)
    ax.grid(alpha=.2)
    ax.legend()
    save_figure(folder, name, fig)


def training_figures(folder, stats):
    if stats:
        plot_lines(folder, 'reward', list(stats),
                   {'Mean reward': [r['reward'] for r in stats.values()]}, 'Mean reward')
    loss = folder / 'rl_losses.csv'
    if loss.exists():
        with loss.open(newline='', encoding='utf-8') as f:
            rows = list(csv.DictReader(f))
        if rows:
            plot_lines(folder, 'rl_losses', [int(r['update']) for r in rows],
                       {key: [float(r[key]) for r in rows] for key in ('critic_loss', 'value_loss')},
                       'Loss', 'RL update')
    refresh = folder / 'refresh.json'
    rows = [dict(update=0, **json.loads((folder / 'warm_start.json').read_text()))]
    if refresh.exists():
        rows.extend(json.loads(refresh.read_text()))
    plot_lines(folder, 'encoder_losses', [r['update'] for r in rows],
               {key: [r[key] for r in rows] for key in ('dynamic_loss', 'ce', 'prior_loss', 'weighted_loss')},
               'Mean loss', 'RL update')


def record_figures(folder, record_ids, base, actions, probabilities, truth=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import re
    for i, rid in enumerate(record_ids):
        name = re.sub(r'[^A-Za-z0-9_.-]', '_', str(rid))
        b, a, p = base[i], actions[i], probabilities[i]
        x = np.arange(len(a))
        fig, ax = plt.subplots(figsize=(10, 3.8))
        if truth is not None:
            ax.step(x, truth[i], where='mid', label='Reference', color='black', linewidth=1.6)
        ax.step(x, b, where='mid', label='sLSTM', alpha=.8)
        ax.plot(x, a, label='Uni-RL', linewidth=1.5)
        ax.set(xlabel='Window', ylabel='Delay (steps)', title=str(rid))
        ax.legend(); ax.grid(alpha=.2)
        save_figure(folder, name+'_delay', fig)
        fig, ax = plt.subplots(figsize=(10, 4))
        image = ax.imshow(p.T, origin='lower', aspect='auto', interpolation='nearest',
                          extent=(-.5, len(a)-.5, -.5, p.shape[1]-.5), vmin=0, vmax=1)
        ax.plot(x, a, color='white', linewidth=1, label='Uni-RL')
        if truth is not None:
            ax.plot(x, truth[i], color='orange', linestyle='--', linewidth=1, label='Reference')
        ax.set(xlabel='Window', ylabel='Candidate delay (steps)', title=str(rid))
        ax.legend(loc='upper right')
        fig.colorbar(image, ax=ax, label='Candidate support')
        save_figure(folder, name+'_support', fig)
    if truth is None:
        return
    labels = np.floor(actions+.5).astype(int)
    for key, measure, scale, ylabel in (
        ('accuracy_by_record', lambda p: (p == truth).mean(1), 100, 'Accuracy (%)'),
        ('mae_by_record', lambda p: np.abs(p-truth).mean(1), 1, 'MAE (steps)')):
        fig, ax = plt.subplots(figsize=(max(9, .8*len(record_ids)), 4.5))
        idx = np.arange(len(record_ids))
        ax.bar(idx-.18, scale*measure(base), .36, label='sLSTM')
        ax.bar(idx+.18, scale*measure(labels), .36, label='Uni-RL')
        ax.set_xticks(idx, record_ids, rotation=65, ha='right', fontsize=8)
        ax.set(ylabel=ylabel); ax.legend()
        save_figure(folder, key, fig)
    support = probabilities.max(-1).ravel()
    correct = (labels == truth).ravel()
    order = np.argsort(-support, kind='stable')
    ends = np.r_[np.flatnonzero(np.diff(support[order]) != 0), len(order)-1]
    counts = ends+1
    accuracy = np.cumsum(correct[order])[ends]/counts
    plot_lines(folder, 'accuracy_coverage', (100*counts/len(order)).tolist(),
               {'Uni-RL': 100*accuracy}, 'Accuracy (%)', 'Coverage (%)')


def evaluate(run):
    torch.set_num_threads(1)
    cfg = json.loads((run / 'config.json').read_text(encoding='utf-8'))
    ablation = cfg.get('ablation', 'full')
    import dataset
    dataset.DATA = Path(cfg['data_dir'])
    dataset.OBSERVATIONS = dataset.DATA / 'semi-synthetic'
    dataset.DL_LABELS = dataset.DATA / 'labels' / 'DL'
    dataset.WINDOW_LABELS = dataset.DATA / 'evaluation' / 'window_labels'
    train_dir = run / 'train'
    test_dir = run / 'test'
    test_dir.mkdir(exist_ok=True)
    ul = visible_records('ul_train_seen')
    test = [r for split in ('ul_test_seen', 'ul_test_unseen') for r in visible_records(split)]
    cache = build_cache(test)
    y = np.stack([load_window_truth(r.rid, 'UL_train') for r in ul])
    yt = np.stack([load_window_truth(r.rid, 'UL_test') for r in test])
    train_rows, test_rows = [], []
    stats_file = train_dir / 'checkpoint_stats.jsonl'
    stats = {r['tag']: r for r in map(json.loads, stats_file.read_text().splitlines())} if stats_file.exists() else {}
    paths = sorted(train_dir.glob('[0-9]*_*.pt'), key=checkpoint_order)
    previous_encoder = None
    previous_cal = None
    for path in paths:
        tag = path.stem
        with np.load(train_dir / f'{tag}.npz') as v:
            base = np.stack([v[f'{r.rid}/base'] for r in ul])
            actions = np.stack([v[f'{r.rid}/a'] for r in ul])
            pure = np.stack([v[f'{r.rid}/pure'] for r in ul])
            dyn = np.stack([v[f'{r.rid}/dynamic'] for r in ul])
        train_rows.append(dict(tag=tag, **metrics(base, actions, y),
                               **score_metrics(pure, dyn, base, y),
                               **{k: v for k, v in stats.get(tag, {}).items() if k != 'tag'}))
        ck = torch.load(path, map_location=DEVICE, weights_only=True)
        cal = ck['cal']
        # Reuse features when encoder parameters are unchanged.
        if previous_encoder is None or not all(torch.equal(v, previous_encoder[k]) for k, v in ck['model'].items()):
            model = RelationSLSTM(dynamic=ablation != "B").to(DEVICE)
            model.load_state_dict(ck['model'])
            enc = [encode(model, r, cache, components=True) for r in test]
            rr = [build_relation_record(r, (s-s.max(1, keepdims=True))*cal['scale'], z, {})
                  for r, (s, z, _, _, _) in zip(test, enc)]
            static = dict(mean=np.asarray(cal['mu'], 'f'), std=np.asarray(cal['sd'], 'f'),
                          observation={r.rid: features(r) for r in test})
            update_distribution(rr, cal['temperature'], static)
            set_decision_features(rr, enc)
            previous_encoder = ck['model']
            previous_cal = cal
        else:
            assert cal == previous_cal
        c, f = state(rr[0], 0, [])
        agent = UniAgent(len(c), f.shape[-1], cal['temperature'], ablation)
        agent.a.load_state_dict(ck['actor'])
        agent.q.load_state_dict(ck['q'])
        a, p, sh, mean_reward = rollout(rr, agent)
        values = candidate_values(rr, agent, a)
        b = np.stack([r['sc'].argmax(1) for r in rr])
        pure = np.stack([v[2] for v in enc])
        dyn = np.stack([v[3] for v in enc])
        test_rows.append(dict(tag=tag, **metrics(b, a, yt),
                              **score_metrics(pure, dyn, b, yt), reward=float(mean_reward),
                              **value_summary(values)))
        arrays = dict(base=b, actions=a, probabilities=p, shift=sh,
                      pure_score=pure, dynamic_score=dyn,
                      combined_score=np.stack([v[0] for v in enc]),
                      record_ids=np.asarray([r.rid for r in test]))
        if path == paths[-1]:
            arrays['embeddings'] = np.stack([v[1] for v in enc])
            arrays['rl_embeddings'] = np.stack([r['em'] for r in rr])
            arrays['local_probability'] = np.stack([r['q'] for r in rr])
            for i, key in enumerate(('immediate_reward', 'continuation_value', 'candidate_value')):
                arrays[key] = values[..., i]
            record_figures(test_dir, [r.rid for r in test], b, a, p, yt)
            final_rows = []
            for i, r in enumerate(test):
                for k in range(r.count):
                    label = int(np.floor(a[i, k]+.5))
                    final_rows.append(dict(record_id=r.rid, window_idx=k, truth=int(yt[i,k]),
                        local=int(b[i,k]), label=label, action=float(a[i,k]),
                        corrected=int(b[i,k] != yt[i,k] and label == yt[i,k]),
                        damaged=int(b[i,k] == yt[i,k] and label != yt[i,k])))
            with (test_dir / 'predictions.csv').open('w', newline='', encoding='utf-8') as out:
                writer = csv.DictWriter(out, fieldnames=list(final_rows[0]))
                writer.writeheader()
                writer.writerows(final_rows)
        np.savez_compressed(test_dir / f'{tag}.npz', **arrays)
        print(f'Test {tag}: local={test_rows[-1]["local"]["acc"]:.4f}, '
              f'RL={test_rows[-1]["rl"]["acc"]:.4f}', flush=True)
    write_metrics(train_dir, train_rows)
    write_metrics(test_dir, test_rows)
    training_figures(train_dir, stats)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    evaluate(parser.parse_args().run_dir.resolve())
