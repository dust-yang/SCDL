"""Run TANO."""
import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from settings import DEFAULTS, validate

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(Path(__file__).resolve().parents[2]))
from reuse import training_digest, copy_fewshot

PHASES = ('fewshot', 'train', 'test', 'conlabel')


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')


def run_phase(phase, args, env):
    command = [sys.executable, '-u', str(ROOT / 'code' / f'{phase}.py'), *map(str, args)]
    subprocess.run(command, cwd=ROOT, env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('all', *PHASES), default='all')
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--fewshot-source', type=Path, help='Reuse a matching completed few-shot run')
    parser.add_argument('--data-dir', type=Path)
    parser.add_argument('--results-dir', type=Path, default=ROOT.parents[1] / 'outputs' / 'BD' / 'TANO')
    parser.add_argument('--input', nargs='+', type=Path)
    for key, value in DEFAULTS.items():
        parser.add_argument('--' + key.replace('_', '-'), type=type(value),
                            help=f'Default: {value}')
    args = parser.parse_args()
    if args.input and args.phase not in ('all', 'conlabel'):
        parser.error('--input is for all or conlabel')

    if args.run_dir:
        if args.fewshot_source:
            parser.error('--fewshot-source requires a new run')
        if args.phase == 'all':
            parser.error('Select a phase when using --run-dir')
        run = args.run_dir.resolve()
        cfg = json.loads((run / 'config.json').read_text(encoding='utf-8'))
        params = cfg['parameters']
        if set(params) != set(DEFAULTS):
            parser.error('Run configuration does not match the training parameters')
        validate(params)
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
        data = (args.data_dir or ROOT.parents[1] / 'data' / 'Batch-Distillation').resolve()
        seed = params['seed']
        try:
            validate(params)
        except ValueError as exc:
            parser.error(str(exc))
        run = args.results_dir.resolve() / str(seed) / datetime.now().strftime('%Y%m%d%H%M%S')
        run.mkdir(parents=True, exist_ok=False)
        cfg = dict(framework='TANO', mechanism='Batch-Distillation', device='cpu', parameters=params, data_dir=str(data),
                   fewshot_seeds=[seed, seed+1, seed+2])
        cfg['training_data_sha256'] = training_digest(data)
        if args.fewshot_source:
            cfg['fewshot_source'] = str(args.fewshot_source.resolve())
        save_json(run / 'config.json', cfg)

    status_file = run / 'status.json'
    status = json.loads(status_file.read_text(encoding='utf-8')) if status_file.exists() else {}
    env = os.environ.copy()
    env.update(TANO_BD_DATA=str(data), TANO_DEVICE='cpu', CUDA_VISIBLE_DEVICES='-1',
               OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               MPLBACKEND='Agg', PYTHONUNBUFFERED='1', TANO_FEWSHOT_LR='0.001',
               TANO_FEWSHOT_WEIGHT_DECAY='0.0001')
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
            if phase == 'fewshot' and cfg.get('fewshot_source'):
                copy_fewshot(Path(cfg['fewshot_source']), run, cfg['training_data_sha256'], params)
            else:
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
