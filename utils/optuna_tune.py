# -*- coding: utf-8 -*-
# Developed by Sandeepa Samaranayake <sandeepasamaranayake@outlook.com>

"""Optuna tuning on the validation split, reusing the normal training loop."""

import copy
import json
import logging
import os

import optuna

from core.train import train_net


def optuna_tune(cfg, n_trials=10, timeout=72000):
    os.makedirs(cfg.DIR.OUT_PATH, exist_ok=True)

    def objective(trial):
        trial_cfg = copy.deepcopy(cfg)
        trial_cfg.TRAIN.BACKBONE_LEARNING_RATE = trial.suggest_float(
            'TRAIN.BACKBONE_LEARNING_RATE', 1e-5, 3e-4, log=True)
        head = trial.suggest_float('TRAIN.DECODER_LEARNING_RATE', 1e-4, 3e-3, log=True)
        for key in ('ENCODER', 'DECODER', 'REFINER', 'MERGER'):
            trial_cfg.TRAIN[f'{key}_LEARNING_RATE'] = head
        trial_cfg.TRAIN.WEIGHT_DECAY = trial.suggest_float('TRAIN.WEIGHT_DECAY', 1e-6, 5e-2, log=True)
        trial_cfg.TRAIN.NUM_EPOCHS = 20
        trial_cfg.TRAIN.RESUME_TRAIN = False
        trial_cfg.TEST.SURFACE_DURING_VAL = False
        trial_cfg.DIR.OUT_PATH = os.path.join(cfg.DIR.OUT_PATH, f'trial_{trial.number}')

        def report(epoch_idx, iou):
            trial.report(iou, epoch_idx)
            if trial.should_prune():
                raise optuna.TrialPruned()

        return train_net(trial_cfg, epoch_callback=report)

    study = optuna.create_study(direction='maximize', pruner=optuna.pruners.MedianPruner(n_warmup_steps=5),
                                sampler=optuna.samplers.TPESampler(seed=cfg.CONST.RNG_SEED))
    study.optimize(objective, n_trials=n_trials, timeout=timeout)

    best = dict(study.best_trial.params)
    for key in ('ENCODER', 'REFINER', 'MERGER'):
        best[f'TRAIN.{key}_LEARNING_RATE'] = best['TRAIN.DECODER_LEARNING_RATE']
    path = os.path.join(cfg.DIR.OUT_PATH, 'best_params.json')
    with open(path, 'w', encoding='utf-8') as file:
        json.dump(best, file, indent=2)
    logging.info(f'Best val IoU {study.best_value:.4f}. Train with: python runner.py --config-file {path}')
