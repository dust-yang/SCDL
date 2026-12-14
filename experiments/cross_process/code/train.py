"""Train the relation encoder and Uni-RL."""
from __future__ import annotations
import argparse
import csv
import json
import os
import sys
import time
from collections import deque
from pathlib import Path
from torch import nn
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from dataset import visible_records, reference_labels, MAX_LAG, WINDOW, N_CANDIDATES
from slstm import RelationSLSTM, candidate_input, gap
from unirl import UniAgent, rollout, collect, sample, reward
import numpy as np
import torch
from torch.nn import functional as F
from dataset import compute_device
import unirl
from unirl import state, nodes, features
DEVICE=compute_device()
CANDIDATES=np.arange(N_CANDIDATES)

def raw_relation_features(record):
    count = record.count
    x = (record.x - record.x.mean()) / max(float(record.x.std()), 1e-6)
    y = (record.y - record.y.mean()) / max(float(record.y.std()), 1e-6)
    shifted_x = np.stack(
        [
            np.stack(
                [x[MAX_LAG + WINDOW * k - delay : MAX_LAG + WINDOW * (k+1) - delay] for delay in CANDIDATES]
            )
            for k in range(count)
        ]
    )
    output_y = np.stack(
        [y[MAX_LAG + WINDOW * k : MAX_LAG + WINDOW * (k+1)] for k in range(count)]
    )
    return np.concatenate(
        [
            shifted_x.reshape(count, N_CANDIDATES, 10, WINDOW//10).mean(-1),
            np.broadcast_to(
                output_y.reshape(count, 1, 10, WINDOW//10).mean(-1),
                (count, N_CANDIDATES, 10),
            ),
        ],
        axis=-1,
    ).astype("f")


def prepare_static_features(ul_records):
    raw = {record.rid: raw_relation_features(record) for record in ul_records}
    observation = {record.rid: features(record) for record in ul_records}
    all_features = np.concatenate(list(observation.values()))
    return {
        "raw": raw,
        "observation": observation,
        "mean": all_features.mean(0),
        "std": np.maximum(all_features.std(0), 1e-6),
    }


def build_relation_record(record, scores, embeddings, anchors, raw_features=None):
    count = record.count
    if raw_features is None:
        raw_features = raw_relation_features(record)
    normalized_embeddings = embeddings / np.maximum(
        np.linalg.norm(embeddings, axis=-1, keepdims=True), 1e-6
    )
    return {
        "id": record.rid,
        "raw": raw_features,
        "sc": scores.astype("f"),
        "em": normalized_embeddings.astype("f"),
        "anchors": np.asarray(
            [anchors.get((record.rid, index), -1) for index in range(count)]
        ),
    }


def update_distribution(records, temperature, static_features):
    mean, std = static_features["mean"], static_features["std"]
    for record in records:
        score = record["sc"]
        probability = np.exp((score - score.max(1, keepdims=True)) / temperature)
        probability /= probability.sum(1, keepdims=True)
        record["q"] = probability
        record["local"] = 0.35 * np.clip(
            (score - score.max(1, keepdims=True)) / 2.0, -3.0, 0.0
        )
        explore = np.exp((score - score.max(1, keepdims=True)) / 0.05)
        explore /= explore.sum(1, keepdims=True)
        record["explore"] = 0.9 * explore + 0.1 / N_CANDIDATES

        observation_features = (static_features["observation"][record["id"]] - mean) / std
        observation_features /= np.maximum(
            np.linalg.norm(observation_features, axis=1, keepdims=True), 1e-8
        )
        record['history_features'] = np.concatenate((
            observation_features, np.einsum('ij,ijd->id', probability, record['em']), probability
        ), axis=1).astype('f')
        change = np.r_[0.0, np.linalg.norm(np.diff(observation_features, axis=0), axis=1)]
        confidence = probability.max(1)
        record["omega"] = np.exp(-1.5 * change)
        record["omega2"] = np.r_[1.0, np.minimum(record["omega"][1:], record["omega"][:-1])]
        record["beta1"] = np.r_[0.0, 1.0 - np.minimum(confidence[1:], confidence[:-1])]
        record["beta2"] = np.r_[
            0.0,
            0.0,
            1.0 - np.minimum(
                np.minimum(confidence[2:], confidence[1:-1]), confidence[:-2]
            ),
        ][: len(confidence)]


def check_reward_consistency(records, scalar_reward):
    # Compare both implementations at the float32 action nodes used by Uni-RL.
    actions = nodes.flatten().astype(np.float32).astype(np.float64)
    for record in records:
        indices = sorted(set([0, 1, 2] + np.flatnonzero(record["anchors"] >= 0).tolist()))
        contexts, reward_vectors, expected = [], [], []
        indices = [i for i in indices if i < len(record["sc"])]
        for index in indices:
            history = list(record["sc"][:index].argmax(1).astype(float))
            context, _ = state(record, index, history, rem=1)
            contexts.append(context)
            reward_vectors.append(unirl.base_rewards(record, index))
            expected.append(
                [scalar_reward(record, index, history, action) for action in actions]
            )
        vector = unirl.immediate(
            torch.as_tensor(np.asarray(contexts), device=DEVICE),
            torch.as_tensor(np.asarray(reward_vectors), device=DEVICE),
            torch.as_tensor(actions[None], dtype=torch.float32, device=DEVICE).expand(len(indices), -1),
        ).cpu().numpy()
        expected = np.asarray(expected, dtype=np.float64)
        if not (np.isfinite(vector).all() and np.isfinite(expected).all()):
            raise AssertionError(f"Non-finite reward: {record['id']}")
        close = np.isclose(vector, expected, rtol=1e-5, atol=1e-6)
        if not close.all():
            i, j = np.argwhere(~close)[0]
            raise AssertionError(
                f"Reward implementation mismatch: record={record['id']}, "
                f"window={indices[i]}, action={actions[j]:.9g}, "
                f"scalar={expected[i, j]:.9g}, batch={vector[i, j]:.9g}, "
                f"abs_error={abs(vector[i, j] - expected[i, j]):.9g}"
            )



def dump(path, data):
    path.write_text(json.dumps(data, indent=2), encoding='utf-8')

def build_cache(records):
    result = {}
    for rec in records:
        x = torch.from_numpy(np.stack([np.stack([candidate_input(rec.x, rec.y, k, d) for d in range(N_CANDIDATES)]) for k in range(rec.count)]))
        y = torch.from_numpy(np.stack([rec.y[MAX_LAG + WINDOW*k:MAX_LAG + WINDOW*(k+1)] for k in range(rec.count)]))
        result[rec.rid] = (x.to(DEVICE), y.to(DEVICE))
    return result


@torch.no_grad()
def encode(model, rec, cache, components=False):
    x, y = cache[rec.rid]
    model.eval()
    out = [[], [], [], [], []]
    for i in range(0, rec.count, 2):
        v = model.components(x[i:i+2].flatten(0, 1), y[i:i+2].repeat_interleave(N_CANDIDATES, dim=0))
        for buf, val in zip(out, (v[0], v[1], v[2], v[3], v[5])):
            buf.append(val.cpu().numpy().reshape(-1, N_CANDIDATES, *val.shape[1:]))
    values = tuple(np.concatenate(v) for v in out)
    return values if components else values[:2]


def set_decision_features(records, enc):
    """Use pooled temporal features for current candidates after building history."""
    for item, values in zip(records, enc):
        h = values[4]
        item['em'] = (h / np.maximum(np.linalg.norm(h, axis=-1, keepdims=True), 1e-6)).astype('f')


def refresh(model, ul, refs, labels, held, anchors, static, cache):
    enc = [encode(model, r, cache, components=True) for r in ul]
    g = gap([v[0] for v in enc])
    assert g > 1e-08
    scale = 0.05 / g
    rr = [build_relation_record(r, (s - s.max(1, keepdims=True)) * scale, z, anchors, static['raw'][r.rid]) for r, (s, z, _, _, _) in zip(ul, enc)]
    for r, (_, _, pure, dyn, _) in zip(rr, enc):
        r['pure_score'] = pure
        r['dynamic_score'] = dyn
    hs = np.concatenate([encode(model, refs[rid], cache)[0] for rid in sorted(held)])
    hs = (hs - hs.max(1, keepdims=True)) * scale
    hy = np.asarray([labels[rid] for rid in sorted(held)])

    def nll(t):
        v = hs / t
        return float(np.mean(logsumexp(v, axis=1) - v[np.arange(len(hy)), hy]))
    opt = minimize_scalar(lambda lt: nll(np.exp(lt)) + 0.1 * (lt - np.log(0.05)) ** 2, bounds=(np.log(0.01), np.log(1.0)), method='bounded')
    temp = float(max(np.exp(opt.x), 0.05 / np.log(4)))
    update_distribution(rr, temp, static)
    set_decision_features(rr, enc)
    return (rr, dict(scale=float(scale), temperature=temp, mu=static['mean'].tolist(), sd=static['std'].tolist(), held_correct=int((hs.argmax(1) == hy).sum()), held_nll=nll(temp)))

def optimize(model, opt, legal, cache, steps, seed, unknown, teacher=None):
    rng = np.random.default_rng(seed)
    queues = [[], []]
    model.train()
    logs = []
    for step in range(steps):
        u = int(step % 4 == 3)
        pool = unknown if u else legal
        if not queues[u]:
            queues[u].extend(rng.permutation(len(pool)).tolist())
        rid, k, target = pool[queues[u].pop()]
        delays = list(range(N_CANDIDATES)) if target < 0 else sorted({target} | {target+i for i in (-2,-1,1,2) if 0 <= target+i < N_CANDIDATES})
        x, y = cache[rid]
        score, z, pure, dyn, e, _ = model.components(x[k, delays], y[k])
        ce = e.new_zeros(())
        if target >= 0:
            j = delays.index(target)
            dloss = e[j]
            ce = F.cross_entropy(score[None], torch.tensor([j], device=DEVICE))
            loss = dloss + .01*ce
        else:
            dloss = (dyn.detach().softmax(0)*e).sum()
            loss = dloss
        prior = e.new_zeros(())
        if teacher is not None:
            prior = F.mse_loss(z, teacher[rid][k, delays])
            loss = loss + prior
        if not torch.isfinite(loss):
            raise FloatingPointError('Non-finite encoder loss')
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        logs.append([float(v.detach()) for v in (dloss, ce, prior, loss)])
    return dict(zip(('dynamic_loss', 'ce', 'prior_loss', 'weighted_loss'), np.mean(logs, axis=0).tolist()))


@torch.no_grad()
def candidate_values(records, agent, actions):
    """Evaluate integer candidates under the actual rollout history."""
    contexts, candidate_features, rewards = [], [], []
    for rec, path in zip(records, actions):
        for k in range(len(path)):
            rem = min(unirl.H - k % unirl.H, len(path) - k)
            c, f = state(rec, k, path[:k].tolist(), rem=rem)
            contexts.append(c)
            candidate_features.append(f)
            rewards.append(unirl.base_rewards(rec, k))
    values = []
    for start in range(0, len(contexts), 128):
        sl = slice(start, start + 128)
        c, f, r = [torch.as_tensor(np.asarray(v[sl]), device=DEVICE)
                   for v in (contexts, candidate_features, rewards)]
        a = torch.arange(N_CANDIDATES, dtype=torch.float32, device=DEVICE)[None].expand(len(c), -1)
        immediate = unirl.immediate(c, r, a)
        q = agent.qval(agent.q, c, f, r, a)
        values.append(torch.stack((immediate, q-immediate, q), dim=-1).cpu().numpy())
    return np.concatenate(values).reshape(-1, N_CANDIDATES, 3)


def value_summary(values):
    return {key + '_span': float(np.ptp(values[..., i], axis=-1).mean())
            for i, key in enumerate(('R', 'F', 'Q'))}


def snapshot(out, tag, rr, agent, model, cal, n):
    a, p, sh, r = rollout(rr, agent)
    base = [v['sc'].argmax(1) for v in rr]
    assert all(np.array_equal(np.floor(v+0.5).astype(int), w.argmax(1)) for v,w in zip(a,p))
    if tag == '0_pre':
        assert all(np.array_equal(v,w) for v,w in zip(a,base))
        assert all(np.allclose(w,v['q'],atol=1e-6 if DEVICE.type=='cpu' else 1e-4) for v,w in zip(rr,p))
    result = {f"{v['id']}/{key}": val for i, v in enumerate(rr) for key, val in [('a', a[i]), ('p', p[i]), ('base', base[i]), ('shift', sh[i]), ('prior', v['q']), ('pure', v['pure_score']), ('dynamic', v['dynamic_score'])]}
    np.savez_compressed(out / f'{tag}.npz', **result)
    torch.save({'model': model.state_dict(), 'actor': agent.a.state_dict(), 'q': agent.q.state_dict(), 'qt': agent.qt.state_dict(), 'v': agent.v.state_dict(), 'w': agent.w.state_dict(), 'ref': agent.ref.state_dict(), 'cal': cal, 'u': agent.u, 'encoder_updates': n}, out / f'{tag}.pt')
    with (out / 'checkpoint_stats.jsonl').open('a', encoding='utf-8') as log:
        log.write(json.dumps(dict(tag=tag, reward=float(r),
                                  **value_summary(candidate_values(rr, agent, a)))) + '\n')
    print(out.name, tag, 'reward', round(float(r), 5), 'encoder updates', n, flush=True)

def train(out, ul, refs, labels, held, anchors, legal, static, cache, updates, refresh_steps, seed, warm, interval, teacher_path, teacher_access):
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(seed)
    model = RelationSLSTM().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=.0002, weight_decay=1e-5)
    unknown = [(r.rid, k, -1) for r in ul for k in range(r.count)]
    with np.load(teacher_path, allow_pickle=False) as a:
        teacher = {rid: torch.as_tensor(a[rid], device=DEVICE) for rid in a.files if rid not in held}
    warm_loss = optimize(model, opt, legal, cache, warm, seed, unknown, teacher)
    del teacher
    teacher_access[0] = False
    try:
        with open(teacher_path, 'rb'):
            raise AssertionError('Teacher accessible after pretraining')
    except PermissionError:
        pass
    dump(out / 'warm_start.json', dict(updates=warm, **warm_loss))
    opt = torch.optim.AdamW(model.parameters(), lr=.0002, weight_decay=1e-5)
    rr, cal = refresh(model, ul, refs, labels, held, anchors, static, cache)
    torch.manual_seed(seed)
    c, f = state(rr[0], 0, [])
    agent = UniAgent(len(c), f.shape[-1], cal['temperature'])
    dump(out / 'initial_audit.json', dict(teacher_blocked_after_warm=True, cal=cal, anchors=len(anchors), warm=warm))
    check_reward_consistency(rr, reward)
    rng = np.random.default_rng(seed)
    replay_rng = np.random.default_rng(seed + 1021)
    buffer = deque(maxlen=30000)
    n = 0
    rl_logs = []
    refresh_logs = []
    t = time.monotonic()
    for u in range(updates + 1):
        if u % interval == 0 or u == updates:
            snapshot(out, f'{u}_pre', rr, agent, model, cal, n)
            if 0 < u < updates and u % interval == 0:
                loss = optimize(model, opt, legal, cache, refresh_steps, seed + u, unknown)
                n += refresh_steps
                loss.update(dynamic_updates=refresh_steps)
                rr, cal = refresh(model, ul, refs, labels, held, anchors, static, cache)
                agent.t = cal['temperature']
                buffer.clear()
                agent.qt.load_state_dict(agent.q.state_dict())
                check_reward_consistency(rr, reward)
                refresh_logs.append(dict(update=u, **loss))
                dump(out / 'refresh.json', refresh_logs)
                snapshot(out, f'{u}_post', rr, agent, model, cal, n)
        if u == updates:
            break
        if u % 25 == 0 or not buffer:
            collect(rr, agent, rng, buffer)
        critic_loss, value_loss = agent.update(sample(buffer, rng, 64), sample(buffer, replay_rng, 12))
        rl_logs.append((u + 1, float(critic_loss), float(value_loss)))
        if (u + 1) % 25 == 0 or u + 1 == updates:
            with (out / 'rl_losses.csv').open('a', newline='', encoding='utf-8') as log:
                writer = csv.writer(log)
                if u + 1 == 25 or u < 25:
                    writer.writerow(['update', 'critic_loss', 'value_loss'])
                writer.writerows(rl_logs)
            rl_logs.clear()
        if (u + 1) % 25 == 0:
            print('RL', u + 1, 'elapsed', round(time.monotonic() - t, 1), flush=True)
    dump(out / 'complete.json', dict(rl_updates=agent.u, encoder_updates=n, dynamic_updates=n + warm, seconds=time.monotonic() - t))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', type=Path, required=True)
    args = parser.parse_args()
    run = args.run_dir.resolve()
    config = json.loads((run / 'config.json').read_text(encoding='utf-8'))
    params = config['parameters']
    seed = params['seed']
    src = run / 'fewshot'
    cfg = json.loads((src / 'config.json').read_text(encoding='utf-8'))
    if cfg['primary_seed'] != seed or cfg['seed_group'] != list(range(seed, seed + 3)):
        raise ValueError('Few-shot seed group differs from the run configuration')

    teacher_access = [True]

    def guard(event, args):
        if event == 'open' and args and isinstance(args[0], (str, bytes, os.PathLike)):
            name = os.fsdecode(args[0]).replace('\\', '/').lower()
            if '/evaluation/' in name or '/ul_test/' in name or '/ul_unused/' in name:
                raise PermissionError(name)
            if not teacher_access[0] and '/fewshot/' in name:
                raise PermissionError(name)
    sys.addaudithook(guard)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    ul = visible_records('ul_train_seen')
    refs = {r.rid: r for r in visible_records('dl_train')}
    labels = {r['id']: int(r['tau_steps']) for r in reference_labels()}
    held = set(cfg['held_dl'])
    with (src / 'ul_train_anchors.csv').open(newline='', encoding='utf-8') as f:
        anchors = {(r['record_id'], int(r['window_idx'])): int(r['tau_steps']) for r in csv.DictReader(f)}
    legal = [(rid, 0, y) for rid, y in labels.items() if rid not in held]
    cache = build_cache(ul + list(refs.values()))
    static = prepare_static_features(ul)
    train(run / 'train', ul, refs, labels, held, anchors, legal, static, cache,
          params['updates'], params['refresh_steps'], seed, params['warm'], params['interval'], src / 'init_embeddings.npz', teacher_access)


if __name__ == '__main__':
    main()
