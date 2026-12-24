# -*- coding: utf-8 -*-
#
# Developed by Haozhe Xie <cshzxie@gmail.com>
# Modified by Sandeepa Samaranayake <sandeepasamaranayake@outlook.com>

import json
import logging
import math
import os
import random
from datetime import datetime as dt
from time import time

import torch
import torch.backends.cudnn
import torch.utils.data
from tensorboardX import SummaryWriter
from torch.amp import autocast, GradScaler

import utils.checkpoint
import utils.data_loaders
import utils.data_transforms
import utils.helpers

from core.forward import forward_volumes
from core.test import test_net
from models.encoder import Encoder
from models.decoder import Decoder
from models.refiner import Refiner
from models.merger import Merger
from utils.average_meter import AverageMeter


def build_models(cfg):
    """Create the four networks, keeping pretrained backbone weights intact."""
    encoder, decoder = Encoder(cfg), Decoder(cfg)
    refiner, merger = Refiner(cfg), Merger(cfg)
    encoder.init_new_layers(utils.helpers.init_weights)
    for model in (decoder, refiner, merger):
        model.apply(utils.helpers.init_weights)
    return dict(encoder=encoder, decoder=decoder, refiner=refiner, merger=merger)


def amp_dtype(cfg, device):
    """Return the autocast dtype, or None for full precision."""
    precision = cfg.TRAIN.PRECISION
    if precision not in ('auto', 'bf16', 'fp16', 'fp32'):
        raise ValueError(f'Unknown TRAIN.PRECISION {precision}')
    if device.type != 'cuda' or precision == 'fp32':
        return None
    if precision == 'auto':
        # Native bfloat16 needs Ampere (compute capability 8) or newer; a T4 uses fp16.
        precision = 'bf16' if torch.cuda.get_device_capability()[0] >= 8 else 'fp16'
    return torch.bfloat16 if precision == 'bf16' else torch.float16


def build_optimizer(cfg, models):
    """One optimizer. Parameters with no gradient (bypassed modules) are skipped entirely,
    including their weight decay."""
    encoder = utils.checkpoint.unwrap(models['encoder'])
    backbone = list(encoder.backbone_parameters())
    backbone_ids = {id(p) for p in backbone}
    modules = [
        ([p for p in encoder.parameters() if id(p) not in backbone_ids], cfg.TRAIN.ENCODER_LEARNING_RATE),
        (backbone, cfg.TRAIN.BACKBONE_LEARNING_RATE),
        (list(models['decoder'].parameters()), cfg.TRAIN.DECODER_LEARNING_RATE),
        (list(models['refiner'].parameters()), cfg.TRAIN.REFINER_LEARNING_RATE),
        (list(models['merger'].parameters()), cfg.TRAIN.MERGER_LEARNING_RATE),
    ]
    milestones = [cfg.TRAIN.ENCODER_LR_MILESTONES, cfg.TRAIN.ENCODER_LR_MILESTONES,
                  cfg.TRAIN.DECODER_LR_MILESTONES, cfg.TRAIN.REFINER_LR_MILESTONES,
                  cfg.TRAIN.MERGER_LR_MILESTONES]
    groups, schedules = [], []
    for (params, lr), steps in zip(modules, milestones):
        # No weight decay on biases and normalisation parameters.
        for decay, selected in ((cfg.TRAIN.WEIGHT_DECAY, [p for p in params if p.ndim > 1]),
                                (0.0, [p for p in params if p.ndim <= 1])):
            if selected:
                groups.append({'params': selected, 'lr': lr, 'weight_decay': decay})
                schedules.append(steps)

    if cfg.TRAIN.POLICY == 'adamw':
        fused = all(p.is_cuda for g in groups for p in g['params'])
        optimizer = torch.optim.AdamW(groups, betas=cfg.TRAIN.BETAS, fused=fused)
    elif cfg.TRAIN.POLICY == 'adam':
        optimizer = torch.optim.Adam(groups, betas=cfg.TRAIN.BETAS)
    elif cfg.TRAIN.POLICY == 'sgd':
        optimizer = torch.optim.SGD(groups, momentum=cfg.TRAIN.MOMENTUM)
    else:
        raise ValueError(f'Unknown optimizer {cfg.TRAIN.POLICY}')

    def schedule(steps):
        def factor(epoch):
            warmup = min(1.0, (epoch + 1) / max(1, cfg.TRAIN.WARMUP_EPOCHS))
            return warmup * cfg.TRAIN.GAMMA ** sum(epoch >= m for m in steps)
        return factor

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, [schedule(s) for s in schedules])
    return optimizer, scheduler


def build_train_loader(cfg):
    name = cfg.DATASET.TRAIN_DATASET
    dataset = utils.data_loaders.DATASET_LOADER_MAPPING[name](cfg).get_dataset(
        utils.data_loaders.DatasetType.TRAIN, cfg.CONST.N_VIEWS_RENDERING,
        utils.data_transforms.build_transforms(cfg, train=True))
    workers = cfg.CONST.NUM_WORKER
    options = {}
    if workers > 0:
        options['prefetch_factor'] = cfg.TRAIN.PREFETCH_FACTOR
        # Persistent workers hold a copy of the dataset and would miss view-count updates.
        options['persistent_workers'] = not cfg.TRAIN.UPDATE_N_VIEWS_RENDERING
    return torch.utils.data.DataLoader(
        dataset, batch_size=cfg.CONST.BATCH_SIZE, num_workers=workers, pin_memory=True,
        shuffle=True, drop_last=True, worker_init_fn=utils.checkpoint.seed_worker, **options)


def build_val_loader(cfg):
    dataset = utils.data_loaders.DATASET_LOADER_MAPPING[cfg.DATASET.TEST_DATASET](cfg).get_dataset(
        utils.data_loaders.DatasetType.VAL, cfg.CONST.N_VIEWS_RENDERING,
        utils.data_transforms.build_transforms(cfg, train=False))
    return torch.utils.data.DataLoader(dataset, batch_size=cfg.TEST.BATCH_SIZE,
                                       num_workers=cfg.CONST.NUM_WORKER, pin_memory=True, shuffle=False)


def train_step(cfg, models, optimizer, scaler, images, ground_truth, epoch_idx, device,
               first=True, last=True, group_size=1):
    """Forward/backward for one micro-batch; the optimizer steps when last=True.

    group_size is the number of micro-batches accumulated into this optimizer step.
    """
    bce_loss = torch.nn.functional.binary_cross_entropy_with_logits
    if first:
        optimizer.zero_grad(set_to_none=True)
    dtype = amp_dtype(cfg, device)
    with autocast(device_type=device.type, dtype=dtype, enabled=dtype is not None):
        coarse, final, refined = forward_volumes(cfg, images=images, epoch_idx=epoch_idx, **models)
    # Losses in float32.
    coarse_loss = bce_loss(coarse.float(), ground_truth)
    final_loss = bce_loss(final.float(), ground_truth) if refined else coarse_loss
    total_loss = coarse_loss + final_loss if refined else coarse_loss
    scaler.scale(total_loss / group_size).backward()
    if last:
        scaler.unscale_(optimizer)
        for model in models.values():
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.TRAIN.GRAD_CLIP)
        scaler.step(optimizer)   # skipped by the scaler if a gradient is inf/NaN
        scaler.update()
    return coarse_loss.item(), final_loss.item()


def train_net(cfg, epoch_callback=None):
    """Train, validating each epoch. Returns the best validation IoU at cfg.TEST.EVAL_THRESH.

    The test split is never read here.
    """
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.allow_tf32 = cfg.TRAIN.TF32
    torch.backends.cuda.matmul.allow_tf32 = cfg.TRAIN.TF32
    utils.checkpoint.seed_everything(cfg.CONST.RNG_SEED)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    checkpoint = None
    if cfg.TRAIN.RESUME_TRAIN:
        logging.info(f'Recovering from {cfg.CONST.WEIGHTS} ...')
        checkpoint = utils.checkpoint.read(cfg.CONST.WEIGHTS)
        cfg = utils.checkpoint.apply_arch(cfg, checkpoint)

    train_data_loader = build_train_loader(cfg)
    val_data_loader = build_val_loader(cfg)
    models = build_models(cfg)
    for name, model in models.items():
        logging.info(f'Parameters in {name}: {utils.helpers.count_parameters(model)}.')
    if checkpoint is not None:
        utils.checkpoint.load_models(checkpoint, models)
    models = {k: m.to(device) for k, m in models.items()}
    if torch.cuda.device_count() > 1:
        models = {k: torch.nn.DataParallel(m) for k, m in models.items()}
    if cfg.TRAIN.COMPILE:
        for model in models.values():
            utils.checkpoint.unwrap(model).compile()   # keeps state_dict keys unchanged

    optimizer, scheduler = build_optimizer(cfg, models)
    dtype = amp_dtype(cfg, device)
    scaler = GradScaler(device.type, enabled=dtype == torch.float16)   # bf16 needs no scaling
    logging.info(f'Precision: {dtype or torch.float32}, effective batch '
                 f'{cfg.CONST.BATCH_SIZE} x {cfg.TRAIN.ACCUM_STEPS}')

    init_epoch, best_iou, best_epoch, max_train_views = 0, -1.0, -1, 0
    if checkpoint is not None:
        init_epoch = checkpoint['epoch_idx'] + 1   # epoch_idx is the last COMPLETED epoch
        max_train_views = checkpoint.get('max_train_views', 0)
        if 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            # Empty when saved without fp16; loading it would raise.
            if checkpoint['scaler_state_dict'] and scaler.is_enabled():
                scaler.load_state_dict(checkpoint['scaler_state_dict'])
            utils.checkpoint.set_rng_state(checkpoint['rng_state'])
            best_iou, best_epoch = checkpoint['best_iou'], checkpoint['best_epoch']
        else:
            logging.warning('Legacy checkpoint: weights only. Optimizer starts fresh and best IoU '
                            'is reset (it was recorded with a different selection rule).')

    output_dir = os.path.join(cfg.DIR.OUT_PATH, dt.now().strftime('%Y%m%d-%H%M%S-%f'))
    cfg.DIR.LOGS = os.path.join(output_dir, 'logs')
    cfg.DIR.CHECKPOINTS = os.path.join(output_dir, 'checkpoints')
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, 'config.json'), 'w', encoding='utf-8') as file:
        json.dump(cfg, file, indent=2)
    train_writer = SummaryWriter(os.path.join(cfg.DIR.LOGS, 'train'))
    val_writer = SummaryWriter(os.path.join(cfg.DIR.LOGS, 'val'))

    for epoch_idx in range(init_epoch, cfg.TRAIN.NUM_EPOCHS):
        start = time()
        coarse_losses, final_losses = AverageMeter(), AverageMeter()
        for model in models.values():
            model.train()   # validation switches to eval, so set this every epoch

        n_views = train_data_loader.dataset.n_views_rendering
        if cfg.TRAIN.UPDATE_N_VIEWS_RENDERING:
            n_views = random.randint(1, cfg.CONST.N_VIEWS_RENDERING)
            train_data_loader.dataset.set_n_views_rendering(n_views)
        max_train_views = max(max_train_views, n_views)

        n_batches = len(train_data_loader)
        for batch_idx, (_, _, images, ground_truth) in enumerate(train_data_loader):
            images = utils.helpers.var_or_cuda(images)         # no clamping of normalised images
            ground_truth = utils.helpers.var_or_cuda(ground_truth)
            accum = cfg.TRAIN.ACCUM_STEPS
            start_of_group = batch_idx - batch_idx % accum
            group_size = min(accum, n_batches - start_of_group)   # last group may be short
            coarse_loss, final_loss = train_step(
                cfg, models, optimizer, scaler, images, ground_truth, epoch_idx, device,
                first=batch_idx == start_of_group,
                last=batch_idx == start_of_group + group_size - 1, group_size=group_size)
            if not math.isfinite(final_loss):
                logging.warning('Non-finite loss at epoch %d batch %d.', epoch_idx + 1, batch_idx + 1)
            coarse_losses.update(coarse_loss)
            final_losses.update(final_loss)
            n_itr = epoch_idx * n_batches + batch_idx
            train_writer.add_scalar('EncoderDecoder/BatchLoss', coarse_loss, n_itr)
            train_writer.add_scalar('Refiner/BatchLoss', final_loss, n_itr)
            logging.info(f'[Epoch {epoch_idx + 1}/{cfg.TRAIN.NUM_EPOCHS}][Batch {batch_idx + 1}/{n_batches}] '
                         f'EDLoss = {coarse_loss:.4f} RLoss = {final_loss:.4f}')
        scheduler.step()

        train_writer.add_scalar('EncoderDecoder/EpochLoss', coarse_losses.avg, epoch_idx + 1)
        train_writer.add_scalar('Refiner/EpochLoss', final_losses.avg, epoch_idx + 1)
        if device.type == 'cuda':
            logging.info(f'Peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB')
        logging.info(f'[Epoch {epoch_idx + 1}] {time() - start:.0f}s EDLoss = {coarse_losses.avg:.4f} '
                     f'RLoss = {final_losses.avg:.4f}')

        # Validation split only, same 0-based epoch_idx as training.
        summary = test_net(cfg, epoch_idx, output_dir, val_data_loader, val_writer,
                           split='val', surface=cfg.TEST.SURFACE_DURING_VAL, **models)
        iou = summary['overall']['iou']

        is_best = iou > best_iou
        if is_best:
            best_iou, best_epoch = iou, epoch_idx
        state = dict(epoch_idx=epoch_idx, best_iou=best_iou, best_epoch=best_epoch,
                     max_train_views=max_train_views, selection=f'val_iou@{cfg.TEST.EVAL_THRESH:g}',
                     optimizer_state_dict=optimizer.state_dict(),
                     scheduler_state_dict=scheduler.state_dict(),
                     scaler_state_dict=scaler.state_dict(), rng_state=utils.checkpoint.rng_state())
        names = ['checkpoint-last.pth']
        if is_best:
            names.append('checkpoint-best.pth')
        if (epoch_idx + 1) % cfg.TRAIN.SAVE_FREQ == 0:
            names.append(f'checkpoint-epoch-{epoch_idx + 1:03d}.pth')
        for name in names:
            extra = state
            if name.startswith('checkpoint-epoch-'):   # evaluation snapshot, not for resume
                extra = {k: v for k, v in state.items()
                         if k not in ('optimizer_state_dict', 'scheduler_state_dict',
                                      'scaler_state_dict', 'rng_state')}
            utils.checkpoint.save(os.path.join(cfg.DIR.CHECKPOINTS, name), cfg, models, **extra)

        if epoch_callback is not None:
            epoch_callback(epoch_idx, iou)

    train_writer.close()
    val_writer.close()
    return best_iou
