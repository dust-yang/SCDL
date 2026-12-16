"""Batch Distillation training queue."""
import argparse
import json
import os
import subprocess
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path

from baseline_config import METHODS, WEAK, SEEDS


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--jobs', type=int, default=1)
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    p.add_argument('--fast-cuda', action='store_true', help='Allow nondeterministic cuDNN algorithms for HPL and SSR-RCUS on CUDA.')
    p.add_argument('--seeds', type=int, nargs='+', default=list(SEEDS))
    p.add_argument('--methods', choices=METHODS, nargs='+', default=METHODS)
    p.add_argument('--plots', action='store_true')
    p.add_argument('--dry-run', action='store_true')
    args = p.parse_args()
    if args.device == "cuda" and (args.jobs != 1 or any(m in (*WEAK, "TANO") for m in args.methods)):
        p.error("CUDA queue requires --jobs 1 and learning baselines only; use a separate CPU queue for TANO and weak methods.")
    if args.fast_cuda and (args.device != 'cuda' or any(m not in ('hpl', 'rcus') for m in args.methods)):
        p.error('--fast-cuda requires --device cuda and HPL or SSR-RCUS only.')
    if args.jobs < 1 or len(set(args.seeds)) != len(args.seeds) or any(not 0 <= s <= 2**32-3 for s in args.seeds):
        p.error('Use positive jobs and distinct valid seeds.')
    root = Path(__file__).resolve().parent
    repo = root.parents[1]
    data = repo / "data" / "Batch-Distillation"
    output = repo/'outputs'/'BD'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    methods = tuple(dict.fromkeys(args.methods))
    tasks = []
    for i, seed in enumerate(args.seeds):
        for method in methods:
            if method == 'TANO':
                continue
            if method in WEAK:
                if i == 0:
                    tasks.append((1, method))
            else:
                tasks.append((seed, method))
    if 'TANO' in methods:
        tasks.extend((seed, 'TANO') for seed in args.seeds)
    env = dict(os.environ, OMP_NUM_THREADS='1',
               MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1',
               PYTHONUNBUFFERED='1', MPLBACKEND='Agg', TANO_BD_DATA=str(data))
    if args.device == 'cpu':
        env['CUDA_VISIBLE_DEVICES'] = '-1'
    def command(seed, method):
        if method == 'TANO':
            return [sys.executable, '-u', str(root/'code/main.py'), '--seed', str(seed),
                    '--data-dir', str(data), '--results-dir', str(output/'TANO')]
        return [sys.executable, '-u', str(root/'run_baselines.py'), '--method', method,
                '--seed', str(seed), '--device', args.device, '--out', str(output/'baselines'/method/str(seed)),
                *(['--fast-cuda'] if args.fast_cuda else []), *(['--plots'] if args.plots else [])]
    print(f'Output: {output}\nTasks: {len(tasks)} | Parallel slots: {args.jobs} | Device: {args.device} | Fast CUDA: {args.fast_cuda}', flush=True)
    if args.dry_run:
        for i, (s,m) in enumerate(tasks,1):
            print(f'{i:02d} seed={s} {m}: {subprocess.list2cmdline(command(s,m))}')
        return 0
    logs = output/'logs'; logs.mkdir(parents=True, exist_ok=False)
    states = {f'{m}_seed{s}': {'seed':s, 'method':m, 'device':args.device, 'fast_cuda':args.fast_cuda, 'status':'queued'} for s,m in tasks}
    def save():
        tmp = output/'queue_status.tmp'
        tmp.write_text(json.dumps(states,indent=2)+'\n', encoding='utf-8')
        tmp.replace(output/'queue_status.json')
    def stamp(): return datetime.now().isoformat(timespec='seconds')
    pending = deque(tasks)
    active = {}
    save()
    try:
        while pending or active:
            for key,(proc,fp,start) in list(active.items()):
                code = proc.poll()
                if code is None: continue
                fp.close(); del active[key]
                states[key].update(status='complete' if code == 0 else 'failed',
                                   returncode=code, ended=stamp(), elapsed_seconds=round(time.monotonic()-start,1))
                print(f'[{stamp()}] {states[key]["status"].upper()} {key} ({states[key]["elapsed_seconds"]/60:.1f} min)',flush=True)
                save()
            while pending and len(active) < args.jobs:
                s,m = pending.popleft(); key=f'{m}_seed{s}'
                log=logs/f'{key}.log'; cmd=command(s,m)
                states[key].update(command=cmd, log=str(log), started=stamp())
                fp=log.open('w',encoding='utf-8')
                try:
                    proc=subprocess.Popen(cmd,cwd=repo,env=env,stdout=fp,stderr=subprocess.STDOUT,
                                          **({'creationflags':subprocess.CREATE_NEW_PROCESS_GROUP} if os.name=='nt' else {'start_new_session':True}))
                except OSError as exc:
                    fp.close(); states[key].update(status='failed',error=str(exc),ended=stamp()); save()
                    print(f'FAILED {key}: {exc}',flush=True); continue
                active[key]=(proc,fp,time.monotonic())
                states[key].update(status='running',pid=proc.pid); save()
                print(f'[{stamp()}] START {key} | active={len(active)} | queued={len(pending)}',flush=True)
            if active: time.sleep(2)
    except KeyboardInterrupt:
        print('\nStopping running task trees; completed results are retained.',flush=True)
        for key,(proc,fp,start) in active.items():
            if proc.poll() is None:
                if os.name=='nt':
                    subprocess.run(['taskkill','/PID',str(proc.pid),'/T','/F'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
                else:
                    import signal
                    try: os.killpg(proc.pid,signal.SIGTERM)
                    except ProcessLookupError: pass
            fp.close(); states[key].update(status='interrupted',ended=stamp())
        save(); return 130
    complete=sum(s['status']=='complete' for s in states.values())
    failed=sum(s['status']=='failed' for s in states.values())
    print(f'Finished: {complete} complete, {failed} failed. {output}',flush=True)
    return 1 if failed else 0


if __name__=='__main__':
    sys.exit(main())
