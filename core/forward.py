# -*- coding: utf-8 -*-
#
# Developed by Sandeepa Samaranayake <sandeepasamaranayake@outlook.com>

"""The single definition of the SwinVox forward pass, shared by all entry points."""
import torch


def forward_volumes(cfg, encoder, decoder, refiner, merger, images, epoch_idx, use_merger=True):
    """Return (coarse_logits, final_logits, refined).

    With one view the merger's softmax is identically 1, so it is bypassed; it then gets
    no gradient and the optimizer leaves it untouched.
    """
    raw_features, volumes = decoder(encoder(images))
    n_views = volumes.shape[1]
    if n_views == 1:
        coarse = volumes[:, 0]
    elif use_merger and cfg.NETWORK.USE_MERGER and epoch_idx >= cfg.TRAIN.EPOCH_START_USE_MERGER:
        coarse = merger(raw_features, volumes)
    else:
        coarse = volumes.mean(dim=1)
    refined = cfg.NETWORK.USE_REFINER and epoch_idx >= cfg.TRAIN.EPOCH_START_USE_REFINER
    return coarse, (refiner(coarse) if refined else coarse), refined
