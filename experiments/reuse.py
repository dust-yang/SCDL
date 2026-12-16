"""Reuse matching few-shot outputs without re-fitting the teacher."""
import hashlib
import json
import shutil
from pathlib import Path


def training_digest(data):
    digest = hashlib.sha256()
    for folder in ('semi-synthetic/DL', 'semi-synthetic/UL_train', 'labels/DL'):
        paths = sorted((data/folder).glob('*.npz'))
        if not paths:
            raise ValueError(f'Missing training data: {folder}')
        for path in paths:
            digest.update(path.relative_to(data).as_posix().encode())
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def copy_fewshot(source, run, data_hash, params):
    cfg = json.loads((source/'config.json').read_text(encoding='utf-8'))
    meta = json.loads((source/'fewshot/config.json').read_text(encoding='utf-8'))
    status = json.loads((source/'status.json').read_text(encoding='utf-8'))
    seed = params['seed']
    digest = cfg.get('training_data_sha256') or training_digest(Path(cfg['data_dir']))
    if (status.get('fewshot') != 'complete' or digest != data_hash
            or meta['seed_group'] != [seed, seed+1, seed+2]
            or meta['primary_seed'] != seed or meta['epochs'] != params['epochs']):
        raise ValueError('Few-shot source does not match seed, data or epochs')
    shutil.copytree(source/'fewshot', run/'fewshot')
