# -*- coding: utf-8 -*-
# Developed by Sandeepa Samaranayake <sandeepasamaranayake@outlook.com>

"""Learning-rate range test. All groups are scaled together, keeping their ratios."""

import logging
import os
from datetime import datetime as dt

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.amp import GradScaler

import utils.checkpoint
import utils.helpers
from core.train import build_models, build_optimizer, build_train_loader, train_step


def find_lr(cfg):
    utils.checkpoint.seed_everything(cfg.CONST.RNG_SEED)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(cfg.DIR.OUT_PATH, exist_ok=True)

    loader = build_train_loader(cfg)
    models = {k: m.to(device).train() for k, m in build_models(cfg).items()}
    optimizer, _ = build_optimizer(cfg, models)
    scaler = GradScaler(device.type, enabled=device.type == 'cuda')

    # The swept value is the decoder LR; other groups keep their ratio to it.
    ratios = [g['initial_lr'] / cfg.TRAIN.DECODER_LEARNING_RATE for g in optimizer.param_groups]
    start, end = cfg.LR_FINDER.START_LR, cfg.LR_FINDER.END_LR
    n = min(cfg.LR_FINDER.NUM_BATCHES_TO_TEST, len(loader))
    lrs, smoothed, average, best = [], [], 0.0, float('inf')
    beta = cfg.LR_FINDER.AVG_BETA

    for i, (_, _, images, ground_truth) in enumerate(loader):
        if i >= n:
            break
        lr = start * (end / start) ** (i / max(1, n - 1))
        for group, ratio in zip(optimizer.param_groups, ratios):
            group['lr'] = lr * ratio
        _, loss = train_step(cfg, models, optimizer, scaler, utils.helpers.var_or_cuda(images),
                             utils.helpers.var_or_cuda(ground_truth), 0, device)
        average = beta * average + (1 - beta) * loss
        value = average / (1 - beta ** (i + 1))   # bias-corrected
        lrs.append(lr)
        smoothed.append(value)
        best = min(best, value)
        logging.info(f'Batch {i + 1}/{n}, LR {lr:.2e}, loss {loss:.4f}')
        if i > 10 and (not np.isfinite(value) or value > 4 * best):
            logging.info('Loss diverged. Stopping.')
            break

    suggested = None
    if len(smoothed) > 10:
        stop = int(np.nanargmin(smoothed))
        if stop > 2:
            gradient = np.gradient(np.array(smoothed[:stop]), np.log10(lrs[:stop]))
            suggested = lrs[int(np.argmin(gradient))]

    plt.figure(figsize=(10, 6))
    plt.plot(lrs, smoothed)
    plt.xscale('log')
    plt.xlabel('Decoder learning rate')
    plt.ylabel('Smoothed loss')
    if suggested is not None:
        plt.axvline(suggested, color='r', linestyle='--', label=f'{suggested:.2e}')
        plt.legend()
        logging.info(f'Suggested decoder LR: {suggested:.2e}')
    plt.savefig(os.path.join(cfg.DIR.OUT_PATH, f'lr_finder_{dt.now():%Y%m%d-%H%M%S}.png'))
    plt.close()
    return suggested
