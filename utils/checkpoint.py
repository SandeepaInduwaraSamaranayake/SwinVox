# -*- coding: utf-8 -*-
#
# Developed by Sandeepa Samaranayake <sandeepasamaranayake@outlook.com> 

"""Checkpoint I/O and compatibility with checkpoints written before the fixes."""
import copy
import logging
import os
import random

import numpy as np
import torch

NAMES = ('encoder', 'decoder', 'refiner', 'merger')

ARCH_KEYS = {
    'NETWORK': ('USE_SWIN_T_MULTI_STAGE', 'SWIN_T_STAGES', 'USE_CROSS_VIEW_ATTENTION',
                'CROSS_ATT_REDUCTION_RATIO', 'ATT_SPATIAL_DOWNSAMPLE_RATIO', 'CROSS_ATT_NUM_HEADS',
                'USE_REFINER', 'USE_MERGER', 'DECODER_MODE', 'ATTENTION_MODE', 'REFINER_MODE'),
    'DATASET': ('MEAN', 'STD', 'COLOR_ORDER'),
    'TRAIN': ('EPOCH_START_USE_REFINER', 'EPOCH_START_USE_MERGER'),
}

# How checkpoints without an 'arch' entry were trained.
LEGACY_ARCH = {
    'NETWORK': {'DECODER_MODE': 'pool', 'ATTENTION_MODE': 'legacy', 'REFINER_MODE': 'legacy'},
    'DATASET': {'MEAN': [0.5, 0.5, 0.5], 'STD': [0.5, 0.5, 0.5], 'COLOR_ORDER': 'BGR'},
}


def unwrap(model):
    return model.module if isinstance(model, torch.nn.DataParallel) else model


def _strip(state):
    return {k[len('module.'):] if k.startswith('module.') else k: v for k, v in state.items()}


def read(path):
    # weights_only=False is needed for RNG states. Only load checkpoints you trust.
    return torch.load(path, map_location='cpu', weights_only=False)


def apply_arch(cfg, checkpoint):
    """Return a copy of cfg matching the architecture and preprocessing of the checkpoint."""
    cfg = copy.deepcopy(cfg)
    arch = checkpoint.get('arch')
    if arch is None:
        logging.warning('Legacy checkpoint: using legacy decoder/attention/refiner and BGR preprocessing.')
        arch = LEGACY_ARCH
    for section, values in arch.items():
        for key, value in values.items():
            cfg[section][key] = value
    return cfg


def load_models(checkpoint, models):
    """models: dict name -> module. Accepts state dicts with or without 'module.'."""
    for name, model in models.items():
        key = f'{name}_state_dict'
        if key in checkpoint:
            unwrap(model).load_state_dict(_strip(checkpoint[key]))
        elif name in ('encoder', 'decoder'):
            raise KeyError(f'Checkpoint has no {key}')
        else:
            logging.warning('Checkpoint has no %s weights.', name)


def save(path, cfg, models, **extra):
    checkpoint = {f'{n}_state_dict': unwrap(m).state_dict() for n, m in models.items()}
    checkpoint['arch'] = {s: {k: cfg[s][k] for k in keys} for s, keys in ARCH_KEYS.items()}
    checkpoint.update(extra)
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    torch.save(checkpoint, path + '.tmp')
    os.replace(path + '.tmp', path)  # an interrupted save cannot corrupt the old file


def rng_state():
    state = {'python': random.getstate(), 'numpy': np.random.get_state(),
             'torch': torch.get_rng_state()}
    if torch.cuda.is_available():
        state['cuda'] = torch.cuda.get_rng_state_all()
    return state


def set_rng_state(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if 'cuda' in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state['cuda'])


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def seed_worker(_worker_id):
    seed = torch.initial_seed() % 2 ** 32
    random.seed(seed)
    np.random.seed(seed)
