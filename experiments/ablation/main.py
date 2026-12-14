"""Run TempoAnno."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULTS = dict(seed=1, epochs=100, warm=174, updates=1200,
                refresh_steps=174, interval=100)
PHASES = ('fewshot', 'train', 'test', 'conlabel')
ABLATIONS = ('full', 'A1', 'A2', 'A3', 'B', 'C')


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')


def run_phase(phase, args, env, log):
    command = [sys.executable, '-u', str(ROOT / 'experiments' / 'run_phase.py'), 'ablation', phase, *map(str, args)]
    with log.open('w', encoding='utf-8') as f:
        with subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True,
                              encoding='utf-8', errors='replace') as process:
            for line in process.stdout:
                print(line, end='', flush=True)
                f.write(line)
                f.flush()
            if process.wait():
                raise subprocess.CalledProcessError(process.returncode, command)


def training_data_digest(data):
    """Fingerprint only observations and labeled references available to training."""
    digest = hashlib.sha256()
    for folder in ('semi-synthetic/DL', 'semi-synthetic/UL_train', 'labels/DL'):
        paths = sorted((data / folder).glob('*.npz'))
        if not paths:
            raise ValueError(f'Missing training data: {folder}')
        for path in paths:
            digest.update(path.relative_to(data).as_posix().encode())
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def check_source(source, params, data_hash):
    config = json.loads((source / 'config.json').read_text(encoding='utf-8'))
    status = json.loads((source / 'status.json').read_text(encoding='utf-8'))
    fewshot = source / 'fewshot'
    meta = json.loads((fewshot / 'config.json').read_text(encoding='utf-8'))
    seed = params['seed']
    seeds = list(range(seed, seed + 3))
    if (status.get('fewshot') != 'complete'
            or any(config['parameters'][k] != params[k] for k in ('seed', 'epochs'))
            or meta['primary_seed'] != seed or meta['seed_group'] != seeds
            or meta['epochs'] != params['epochs']):
        raise ValueError('Few-shot source must match seed and epochs and be complete')
    source_hash = config.get('training_data_sha256')
    if source_hash is None:
        source_hash = training_data_digest(Path(config['data_dir']))
    if source_hash != data_hash:
        raise ValueError('Few-shot source training data differs')
    files = ['init_embeddings.npz', 'ul_train_anchors.csv']
    for k in seeds:
        files += [f'checkpoints/hyrsm_seed{k}.pt', f'train_scores_{k}.npz', f'history_{k}.json']
    if not all((fewshot / name).is_file() for name in files):
        raise ValueError('Few-shot source is incomplete')
    return source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('all', *PHASES), default='all')
    parser.add_argument('--ablation', choices=ABLATIONS)
    reuse = parser.add_mutually_exclusive_group()
    reuse.add_argument('--reuse-fewshot', '--reuse_fewshot', action='store_true', help='Reuse latest matching full run for this seed')
    reuse.add_argument('--fewshot-source', '--fewshot_source', type=Path, help='Explicit source run directory')
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--data-dir', type=Path)
    parser.add_argument('--device', choices=('cpu', 'cuda', 'auto'))
    parser.add_argument('--results-dir', type=Path, default=ROOT / 'results' / 'ablation')
    parser.add_argument('--input', nargs='+', type=Path)
    for key, value in DEFAULTS.items():
        parser.add_argument('--' + key.replace('_', '-'), type=int,
                            help=f'Default: {value}')
    args = parser.parse_args()
    if args.input and args.phase not in ('all', 'conlabel'):
        parser.error('--input is for all or conlabel')

    source = None
    if args.run_dir:
        if args.phase == 'all':
            parser.error('Select a phase when using --run-dir')
        run = args.run_dir.resolve()
        cfg = json.loads((run / 'config.json').read_text(encoding='utf-8'))
        params = cfg['parameters']
        device = cfg.get('device', 'cpu')
        if args.device and args.device != device:
            parser.error('Device differs from run configuration')
        if args.ablation is not None and args.ablation != cfg['ablation']:
            parser.error('Ablation differs from the run configuration')
        if args.fewshot_source or args.reuse_fewshot:
            parser.error('Few-shot reuse requires a new run')
        data = Path(cfg['data_dir'])
        for key in DEFAULTS:
            value = getattr(args, key)
            if value is not None and value != params[key]:
                parser.error(f'{key} differs from the run configuration')
        if args.data_dir and args.data_dir.resolve() != data:
            parser.error('Data directory differs from the run configuration')
    else:
        if args.phase not in ('all', 'fewshot'):
            parser.error('This phase requires --run-dir')
        params = {key: getattr(args, key) if getattr(args, key) is not None else value
                  for key, value in DEFAULTS.items()}
        data = (args.data_dir or ROOT / 'data' / 'ARX').resolve()
        seed = params['seed']
        device = args.device or 'cpu'
        if not 0 <= seed <= 2**32 - 3:
            parser.error('seed must be in [0, 2**32 - 3]')
        if any(params[key] < 1 for key in DEFAULTS if key != 'seed'):
            parser.error('Training budgets must be positive')
        if params['updates'] % 25 or params['interval'] % 25:
            parser.error('updates and interval must be multiples of 25')
        results = args.results_dir.resolve()
        ablation = args.ablation or 'full'
        data_hash = training_data_digest(data)
        if args.fewshot_source:
            try:
                source = check_source(args.fewshot_source.resolve(), params, data_hash)
            except (ValueError, OSError, KeyError) as exc:
                parser.error(str(exc))
        elif args.reuse_fewshot:
            candidates = sorted([*(results / 'full' / str(seed)).glob('*'),
                                 *(results / str(seed)).glob('*')], reverse=True, key=lambda p: p.name)
            for candidate in candidates:
                if not candidate.is_dir():
                    continue
                try:
                    source = check_source(candidate, params, data_hash)
                    break
                except (ValueError, OSError, KeyError):
                    continue
            if source is None:
                parser.error('No matching full few-shot run; run full first or specify --fewshot-source')
        parent = results / ablation / str(seed)
        run = parent / datetime.now().strftime('%Y%m%d%H%M%S')
        try:
            run.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            run = parent / datetime.now().strftime('%Y%m%d%H%M%S%f')
            run.mkdir(parents=True, exist_ok=False)
        cfg = dict(framework='TempoAnno', device=device, mechanism='ARX', ablation=ablation, parameters=params, data_dir=str(data),
                   fewshot_seeds=[seed, seed+1, seed+2], training_data_sha256=data_hash)
        if source is not None:
            cfg['fewshot_source'] = str(source)
        save_json(run / 'config.json', cfg)

    status_file = run / 'status.json'
    status = json.loads(status_file.read_text(encoding='utf-8')) if status_file.exists() else {}
    env = os.environ.copy()
    env.update(TEP_DATA=str(data), TEMPO_DEVICE=device, MPLBACKEND='Agg', PYTHONUNBUFFERED='1')
    phases = PHASES if args.phase == 'all' else (args.phase,)
    if 'test' in phases and not (data / 'evaluation/window_labels/UL_test').is_dir():
        parser.error('Install the evaluation assets before running evaluation')
    for phase in phases:
        if phase in ('train', 'test', 'conlabel'):
            previous = 'fewshot' if phase == 'train' else 'train'
            if status.get(previous) != 'complete':
                raise ValueError(f'Complete {previous} first')
        if status.get(phase) == 'complete':
            raise ValueError(f'{phase} already completed')
        # Failed evaluations can be repeated. Training outputs are never overwritten.
        if phase in ('fewshot', 'train') and status.get(phase):
            raise ValueError(f'{phase} already started; create a new run')
        status[phase] = 'running'
        save_json(status_file, status)
        command = ['--run-dir', run]
        if phase == 'fewshot':
            command += ['--seed', params['seed'], '--epochs', params['epochs']]
        if phase == 'conlabel' and args.input:
            command += ['--input', *[path.resolve() for path in args.input]]
        try:
            if phase == 'fewshot' and source is not None:
                shutil.copytree(source / 'fewshot', run / 'fewshot')
                (run / 'fewshot.log').write_text(f'Reused {source}\n', encoding='utf-8')
            else:
                run_phase(phase, command, env, run / f'{phase}.log')
        except Exception:
            status[phase] = 'failed'
            save_json(status_file, status)
            raise
        status[phase] = 'complete'
        save_json(status_file, status)
    print(f'Results: {run}', flush=True)


if __name__ == '__main__':
    main()
