"""Run TANO."""
import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULTS = json.loads((ROOT / 'experiments/configs/tep.json').read_text())
PHASES = ('fewshot', 'train', 'test', 'conlabel')


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')


def run_phase(phase, args, env):
    command = [sys.executable, '-u', str(ROOT / 'experiments' / 'run_phase.py'), 'holdout', phase, *map(str, args)]
    subprocess.run(command, cwd=ROOT, env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('all', *PHASES), default='all')
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--held-mode', type=int, choices=range(1, 7))
    parser.add_argument('--data-dir', type=Path)
    parser.add_argument('--device', choices=('cpu', 'cuda', 'auto'))
    parser.add_argument('--results-dir', type=Path, default=ROOT / 'outputs' / 'holdout')
    parser.add_argument('--input', nargs='+', type=Path)
    for key, value in DEFAULTS.items():
        parser.add_argument('--' + key.replace('_', '-'), type=int,
                            help=f'Default: {value}')
    args = parser.parse_args()
    if args.input and args.phase not in ('all', 'conlabel'):
        parser.error('--input is for all or conlabel')

    if args.run_dir:
        if args.phase == 'all':
            parser.error('Select a phase when using --run-dir')
        run = args.run_dir.resolve()
        cfg = json.loads((run / 'config.json').read_text(encoding='utf-8'))
        params = cfg['parameters']
        device = cfg.get('device', 'cpu')
        if args.device and args.device != device:
            parser.error('Device differs from run configuration')
        if args.held_mode is not None and args.held_mode != cfg.get('held_mode', 6):
            parser.error('Held mode differs from the run configuration')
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
        source = (args.data_dir or ROOT / 'data' / 'ARX').resolve()
        if not (source / 'evaluation/window_labels/UL_test').is_dir():
            parser.error('Install the evaluation assets before preparing a fold')
        held = args.held_mode or 6
        seed = params['seed']
        device = args.device or 'cpu'
        if not 0 <= seed <= 2**32 - 3:
            parser.error('seed must be in [0, 2**32 - 3]')
        if any(params[key] < 1 for key in DEFAULTS if key != 'seed'):
            parser.error('Training budgets must be positive')
        if params['updates'] % 25 or params['interval'] % 25:
            parser.error('updates and interval must be multiples of 25')
        run = args.results_dir.resolve() / f'Mode{held}' / str(seed) / datetime.now().strftime('%Y%m%d%H%M%S')
        run.mkdir(parents=True, exist_ok=False)
        from fold import prepare_fold
        data = run / 'data'
        prepare_fold(source, data, held)
        cfg = dict(framework='TANO', device=device, mechanism='ARX', held_mode=held, parameters=params, data_dir=str(data),
                   fewshot_seeds=[seed, seed+1, seed+2])
        save_json(run / 'config.json', cfg)

    status_file = run / 'status.json'
    status = json.loads(status_file.read_text(encoding='utf-8')) if status_file.exists() else {}
    env = os.environ.copy()
    env.update(TEP_DATA=str(data), TANO_DEVICE=device, MPLBACKEND='Agg', PYTHONUNBUFFERED='1')
    phases = (('fewshot', 'train', 'test', 'conlabel') if args.input else ('fewshot', 'train', 'test')) if args.phase == 'all' else (args.phase,)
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
            run_phase(phase, command, env)
        except Exception:
            status[phase] = 'failed'
            save_json(status_file, status)
            raise
        status[phase] = 'complete'
        save_json(status_file, status)
    print(f'Results: {run}', flush=True)


if __name__ == '__main__':
    main()
