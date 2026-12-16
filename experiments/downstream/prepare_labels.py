"""Export labels from a completed TANO ARX run."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--output', type=Path, default=ROOT/'outputs'/'annotation_labels')
    a = p.parse_args()
    run = a.run_dir.resolve()
    cfg = json.loads((run / 'config.json').read_text())
    if cfg.get('mechanism') != 'ARX' or cfg.get('held_mode', 6) != 6 or 'ablation' in cfg:
        p.error('Label reuse requires the main ARX run')
    seed = cfg['parameters']['seed']
    rows = []
    with np.load(run / 'TANO' / 'train_labels.npz', allow_pickle=False) as data:
        for key in sorted(k for k in data.files if k.endswith('/a')):
            rid = key.rsplit('/', 1)[0]
            for i, value in enumerate(np.floor(data[key] + .5).astype(int)):
                rows.append(('train', rid, i, int(value)))
    with (run / 'TANO' / 'predictions.csv').open(newline='') as f:
        for row in csv.DictReader(f):
            rows.append(('test', row['record_id'], int(row['window_idx']), int(row['label'])))
    expected = set()
    for split, folder in [('train', 'UL_train'), ('test', 'UL_test')]:
        for path in (ROOT / 'data' / 'ARX' / 'semi-synthetic' / folder).glob('*.npz'):
            with np.load(path, allow_pickle=False) as data:
                expected.update((split, path.stem, k) for k in range((len(data['x'])-25)//100))
    if len(rows) != len(expected) or {r[:3] for r in rows} != expected or any(not 0 <= r[3] <= 25 for r in rows):
        raise ValueError('Unexpected label coverage or delay range')
    out = a.output / str(seed) / 'TANO.csv'
    if out.exists():
        raise FileExistsError(f'{out} already exists; archive it before replacing')
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(('split', 'record_id', 'window_idx', 'tau_steps'))
        writer.writerows(sorted(rows))
    manifest = a.output / 'manifest.json'
    contents = json.loads(manifest.read_text()) if manifest.exists() else {}
    contents[str(seed)] = {'TANO': {'sha256': hashlib.sha256(out.read_bytes()).hexdigest()}}
    manifest.write_text(json.dumps(contents, indent=2) + '\n')
    print(out)


if __name__ == '__main__':
    main()
