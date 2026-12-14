"""Evaluate saved checkpoints after training."""
import argparse
import csv
import json
import os
from pathlib import Path
import numpy as np
import torch
from dataset import visible_records, load_window_truth
from slstm import RelationSLSTM
from train import DEVICE, build_cache, encode, build_relation_record, update_distribution, dump, set_decision_features, candidate_values, value_summary
from unirl import UniAgent, state, rollout, features

def metrics(base, a, y):
    labels=[np.floor(v+.5).astype(int) for v in a]
    truth=np.concatenate(y); b=np.concatenate(base).astype(int); p=np.concatenate(labels)
    c=(b!=truth)&(p==truth); d=(b==truth)&(p!=truth)
    def m(q):
        e=np.concatenate(q)-truth
        delta=np.concatenate([np.abs(np.diff(v)-np.diff(t)) for v,t in zip(q,y)])
        return dict(acc=float((e==0).mean()),mae=float(np.abs(e).mean()),rmse=float(np.sqrt((e**2).mean())),delta_mae=float(delta.mean()) if len(delta) else None)
    return dict(local=m(base),rl=m(labels),COR=int(c.sum()),DAM=int(d.sum()),NC=int(c.sum()-d.sum()),windows=len(truth))

def score_metrics(pure, dyn, fused, y):
    a = pure.argmax(-1)
    b = dyn.argmax(-1)
    f = fused
    result = {}
    for name, score in [('pure', pure), ('dynamic', dyn)]:
        t = np.take_along_axis(score, y[..., None], axis=-1)[..., 0]
        rank = 1 + (score > t[..., None]).sum(-1) + 0.5 * ((score == t[..., None]).sum(-1) - 1)
        pred = score.argmax(-1)
        result.update({name + '_acc': float((pred == y).mean()), name + '_mae': float(np.abs(pred - y).mean()), name + '_rank': float(rank.mean()), name + '_top3': float((rank <= 3).mean())})
    result.update(fusion_cor=int(((a != y) & (f == y)).sum()), fusion_dam=int(((a == y) & (f != y)).sum()), both_wrong=int(((a != y) & (b != y)).sum()), dyn_correct_rel_wrong=int(((a != y) & (b == y)).sum()))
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
    if os.environ.get('TEMPO_PLOTS') != '1':
        return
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
                'Dynamic evidence': [100*r['dynamic_acc'] for r in rows],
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
    labels = [np.floor(v+.5).astype(int) for v in actions]
    for key, measure, scale, ylabel in (
        ('accuracy_by_record', lambda p: np.array([(v==t).mean() for v,t in zip(p,truth)]), 100, 'Accuracy (%)'),
        ('mae_by_record', lambda p: np.array([np.abs(v-t).mean() for v,t in zip(p,truth)]), 1, 'MAE (steps)')):
        fig, ax = plt.subplots(figsize=(max(9, .8*len(record_ids)), 4.5))
        idx = np.arange(len(record_ids))
        ax.bar(idx-.18, scale*measure(base), .36, label='sLSTM')
        ax.bar(idx+.18, scale*measure(labels), .36, label='Uni-RL')
        ax.set_xticks(idx, record_ids, rotation=65, ha='right', fontsize=8)
        ax.set(ylabel=ylabel); ax.legend()
        save_figure(folder, key, fig)
    support = np.concatenate([v.max(-1) for v in probabilities])
    correct = np.concatenate([v==t for v,t in zip(labels,truth)])
    order = np.argsort(-support, kind='stable')
    ends = np.r_[np.flatnonzero(np.diff(support[order]) != 0), len(order)-1]
    counts = ends+1
    accuracy = np.cumsum(correct[order])[ends]/counts
    plot_lines(folder, 'accuracy_coverage', (100*counts/len(order)).tolist(),
               {'Uni-RL': 100*accuracy}, 'Accuracy (%)', 'Coverage (%)')


def evaluate(run):
    torch.set_num_threads(1)
    cfg = json.loads((run / 'config.json').read_text(encoding='utf-8'))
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
    y = [load_window_truth(r.rid,'UL_train') for r in ul]
    yt = [load_window_truth(r.rid,'UL_test') for r in test]
    train_rows,test_rows=[],[]
    stats_file=train_dir/'checkpoint_stats.jsonl'
    stats={r['tag']:r for r in map(json.loads,stats_file.read_text().splitlines())} if stats_file.exists() else {}
    paths=sorted(train_dir.glob('[0-9]*_*.pt'),key=checkpoint_order)
    previous_encoder=None
    for path in paths:
        tag=path.stem
        with np.load(train_dir/f'{tag}.npz') as v:
            base=[v[f'{r.rid}/base'] for r in ul]; actions=[v[f'{r.rid}/a'] for r in ul]
            pure=np.concatenate([v[f'{r.rid}/pure'] for r in ul]); dyn=np.concatenate([v[f'{r.rid}/dynamic'] for r in ul])
        train_rows.append(dict(tag=tag,**metrics(base,actions,y),**score_metrics(pure,dyn,np.concatenate(base),np.concatenate(y)),**{k:v for k,v in stats.get(tag,{}).items() if k!='tag'}))
        ck=torch.load(path,map_location=DEVICE,weights_only=True); cal=ck['cal']
        if previous_encoder is None or not all(torch.equal(v,previous_encoder[k]) for k,v in ck['model'].items()):
            model=RelationSLSTM().to(DEVICE); model.load_state_dict(ck['model'])
            enc=[encode(model,r,cache,components=True) for r in test]
            rr=[build_relation_record(r,(v[0]-v[0].max(1,keepdims=True))*cal['scale'],v[1],{}) for r,v in zip(test,enc)]
            static=dict(mean=np.asarray(cal['mu'],'f'),std=np.asarray(cal['sd'],'f'),observation={r.rid:features(r) for r in test})
            update_distribution(rr,cal['temperature'],static);set_decision_features(rr,enc);previous_encoder=ck['model'];previous_cal=cal
        else: assert cal==previous_cal
        c,f=state(rr[0],0,[]);agent=UniAgent(len(c),f.shape[-1],cal['temperature']);agent.a.load_state_dict(ck['actor']);agent.q.load_state_dict(ck['q'])
        a,p,sh,mean_reward=rollout(rr,agent);values=candidate_values(rr,agent,a)
        b=[r['sc'].argmax(1) for r in rr];pure=np.concatenate([v[2] for v in enc]);dyn=np.concatenate([v[3] for v in enc])
        test_rows.append(dict(tag=tag,**metrics(b,a,yt),**score_metrics(pure,dyn,np.concatenate(b),np.concatenate(yt)),reward=float(mean_reward),**value_summary(values)))
        arrays={}; offset=0; final_rows=[]
        for i,r in enumerate(test):
            n=r.count;v=enc[i]
            data=dict(base=b[i],actions=a[i],probabilities=p[i],shift=sh[i],pure_score=v[2],dynamic_score=v[3],combined_score=v[0],truth=yt[i])
            if path==paths[-1]:
                data.update(embeddings=v[1],rl_embeddings=rr[i]['em'],local_probability=rr[i]['q'])
                for j,key in enumerate(('immediate_reward','continuation_value','candidate_value')):data[key]=values[offset:offset+n,:,j]
                for k in range(n):
                    label=int(np.floor(a[i][k]+.5)); t=int(yt[i][k]); local=int(b[i][k])
                    final_rows.append(dict(record_id=r.rid,window_idx=k,truth=t,local=local,label=label,action=float(a[i][k]),corrected=int(local!=t and label==t),damaged=int(local==t and label!=t)))
            arrays.update({f'{r.rid}/{key}':val for key,val in data.items()});offset+=n
        if path==paths[-1]:
            with (test_dir/'predictions.csv').open('w',newline='',encoding='utf-8') as out:
                writer=csv.DictWriter(out,fieldnames=list(final_rows[0]));writer.writeheader();writer.writerows(final_rows)
        np.savez_compressed(test_dir/f'{tag}.npz',**arrays)
        print(f'Test {tag}: local={test_rows[-1]["local"]["acc"]:.4f}, RL={test_rows[-1]["rl"]["acc"]:.4f}',flush=True)
    write_metrics(train_dir,train_rows);write_metrics(test_dir,test_rows)
    if os.environ.get('TEMPO_PLOTS') == '1':
        record_figures(test_dir,[r.rid for r in test],b,a,p,yt)
        training_figures(train_dir,stats)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    evaluate(parser.parse_args().run_dir.resolve())
