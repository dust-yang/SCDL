"""Fixed-budget E7 baselines."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
DATA = REPO / 'data' / 'Batch-Distillation'


def run(method, seed, out, plots=False):
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, TEMPO_BD_DATA=str(DATA), CUDA_VISIBLE_DEVICES='-1',
               OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               TEMPO_PLOTS='1' if plots else '0', MPLBACKEND='Agg')
    sources = sorted((ROOT/'baselines').glob('*.py')) + sorted((REPO/'baselines').glob('*.py'))
    digest = hashlib.sha256(b''.join(p.read_bytes() for p in sources + [ROOT/'code/dataset.py'])).hexdigest()
    common = dict(seed=seed, device='cpu', threads=1, fold=0, smoke=False,
                  data=str(DATA), source=digest, fast_ema=False, infer_batch=4, fast_cuda=False)

    def call(folder, job, phases):
        folder.mkdir(parents=True, exist_ok=False)
        (folder/'job.json').write_text(json.dumps(job, indent=2), encoding='utf-8')
        for phase in phases:
            subprocess.run([sys.executable, '-u', str(ROOT/'baselines/worker.py'), phase, str(folder)],
                           cwd=REPO, env=env, check=True)

    if method == 'timesiam':
        pre = out/'pretrain'
        call(pre, dict(common, method='timesiam_pre', limit=100), ('train',))
        final = out/'final/n50/lr0.001'
        job = dict(common, method='timesiam_fine', limit=50, lr=.001,
                   pretrained=str(pre/'checkpoint.pt'))
    else:
        final = out/'final/n1200'
        job = dict(common, method='tcn', limit=1200)
    call(final, job, ('train', 'infer', 'evaluate'))
    (out/'final.json').write_text(json.dumps({'directory':final.relative_to(out).as_posix()}), encoding='utf-8')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--method', choices=('tcn','timesiam'), required=True)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--out', type=Path)
    p.add_argument('--plots', action='store_true')
    a = p.parse_args()
    run(a.method, a.seed, a.out or REPO/'results/E7'/a.method/str(a.seed)/datetime.now().strftime('%Y%m%d%H%M%S%f'), a.plots)
