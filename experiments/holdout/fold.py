"""Prepare a leave-one-operating-condition-out split."""
import json
import shutil
from pathlib import Path
from dataset import RECORD_ORDER


def prepare_fold(source, target, held):
    source, target = Path(source), Path(target)
    records = {}
    for folder in ('DL', 'UL_train', 'UL_test', 'UL_unused'):
        for path in (source / 'semi-synthetic' / folder).glob('*.npz'):
            mode, kind, run, _ = path.stem.split('_')
            key = (int(mode[4:]), kind, run)
            if key in records:
                raise ValueError(f'Duplicate record: {key}')
            records[key] = (folder, path.name)
    if len(records) != 48:
        raise ValueError('Expected all 48 original records')

    def swap(stem):
        mode, kind, run, _ = stem.split('_')
        mode = int(mode[4:])
        mode = 6 if mode == held else held if mode == 6 else mode
        return records[mode, kind, run][1][:-4]

    order = {key: [swap(stem) for stem in value]
             for key, value in RECORD_ORDER.items()}
    order['ul_unused'] = [records[held, 'cont', f'R{i:02d}'][1][:-4]
                          for i in range(1, 4)]
    locations = {name[:-4]: (folder, name) for folder, name in records.values()}
    mapping = {'dl_train': 'DL', 'ul_train_seen': 'UL_train',
               'ul_test_seen': 'UL_test', 'ul_test_unseen': 'UL_test',
               'ul_unused': 'UL_unused'}

    def copy(kind, old, new, name):
        out = target / kind / new / name
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / kind / old / name, out)

    for key, stems in order.items():
        for stem in stems:
            old, name = locations[stem]
            new = mapping[key]
            copy('semi-synthetic', old, new, name)
            if (source / 'evaluation/pointwise_truth' / old / name).is_file():
                copy('evaluation/pointwise_truth', old, new, name)
            if key == 'dl_train':
                copy('labels', 'DL', 'DL', name)
            else:
                copy('evaluation/window_labels', old, new, name)
    manifest = json.loads((source / 'dataset_manifest.json').read_text(encoding='utf-8'))
    manifest['primary_experiment_split'] = {'held_mode': held,
        'training': 'Other five modes: DL and continuous R01-R03',
        'testing': 'All six modes: continuous R04',
        'not_used': 'Held mode: continuous R01-R03 and all DL references'}
    manifest['records'] = {k: {'records': n, 'windows': w} for k, n, w in
                           [('DL',20,20),('UL_train',15,1065),('UL_test',6,426),('UL_unused',3,213)]}
    manifest['training_access'] = 'DL and UL_train only; evaluation is post-training only.'
    (target / 'dataset_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    (target / 'split.json').write_text(json.dumps({'held_mode': held, 'records': order}, indent=2), encoding='utf-8')
