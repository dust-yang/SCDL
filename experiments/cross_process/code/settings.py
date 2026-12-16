"""Batch Distillation training parameters."""

from math import isfinite

import json
from pathlib import Path

DEFAULTS = json.loads((Path(__file__).resolve().parents[2] / 'configs/bd.json').read_text())


def validate(params):
    if not 0 <= params['seed'] <= 2**32 - 3:
        raise ValueError('seed must be in [0, 2**32 - 3]')
    for key in DEFAULTS:
        if key != 'seed' and (not isfinite(params[key]) or params[key] <= 0):
            raise ValueError(f'{key} must be positive')
    if params['pretrain_steps'] < params['warm']:
        raise ValueError('pretrain_steps must include warm')
    if params['updates'] % 25 or params['interval'] % 25:
        raise ValueError('updates and interval must be multiples of 25')
