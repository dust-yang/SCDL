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


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    evaluate(parser.parse_args().run_dir.resolve())
