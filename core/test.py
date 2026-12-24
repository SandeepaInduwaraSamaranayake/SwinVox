# -*- coding: utf-8 -*-
#
# Developed by Haozhe Xie <cshzxie@gmail.com>
# Modified  by Sandeepa Samaranayake <sandeepasamaranayake@outlook.com>
"""Evaluation. Loss, IoU, voxel F1 and surface F-Score for one dataset split."""

import json
import logging
import os

import torch
import torch.utils.data

import utils.checkpoint
import utils.data_loaders
import utils.data_transforms
import utils.helpers

from core.forward import forward_volumes
from models.encoder import Encoder
from models.decoder import Decoder
from models.refiner import Refiner
from models.merger import Merger
from utils.evaluator import Evaluator


def test_net(cfg, epoch_idx=-1, output_dir=None, test_data_loader=None, test_writer=None,
             encoder=None, decoder=None, refiner=None, merger=None, split='test', surface=None):
    """Return the Evaluator summary. Without models, loads cfg.CONST.WEIGHTS."""
    use_merger = not cfg.TEST.MEAN_FUSION   # test-time ablation: average the views
    merger_untrained = False
    loaded = encoder is None or decoder is None
    if loaded:
        logging.info(f'Loading weights from {cfg.CONST.WEIGHTS} ...')
        checkpoint = utils.checkpoint.read(cfg.CONST.WEIGHTS)
        cfg = utils.checkpoint.apply_arch(cfg, checkpoint)
        cfg.NETWORK.PRETRAINED = False  # every weight comes from the checkpoint
        epoch_idx = checkpoint['epoch_idx']
        if checkpoint.get('max_train_views') == 1 and cfg.CONST.N_VIEWS_RENDERING > 1:
            logging.warning('Merger was never trained (single-view checkpoint): averaging views.')
            use_merger, merger_untrained = False, True
        encoder, decoder = Encoder(cfg), Decoder(cfg)
        refiner, merger = Refiner(cfg), Merger(cfg)
        utils.checkpoint.load_models(checkpoint, dict(encoder=encoder, decoder=decoder,
                                                      refiner=refiner, merger=merger))
        attention = encoder.cross_view_attention
        if merger_untrained and attention is not None:
            attention.independent_views = True  # ignored by 'spatial', which is identity untrained
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        encoder, decoder, refiner, merger = (m.to(device) for m in (encoder, decoder, refiner, merger))

    if test_data_loader is None:
        name = cfg.DATASET.TEST_DATASET
        dataset_type = utils.data_loaders.DatasetType[split.upper()]
        dataset = utils.data_loaders.DATASET_LOADER_MAPPING[name](cfg).get_dataset(
            dataset_type, cfg.CONST.N_VIEWS_RENDERING,
            utils.data_transforms.build_transforms(cfg, train=False))
        test_data_loader = torch.utils.data.DataLoader(
            dataset, batch_size=cfg.TEST.BATCH_SIZE, num_workers=cfg.CONST.NUM_WORKER, pin_memory=True, shuffle=False)

    with open(cfg.DATASETS[cfg.DATASET.TEST_DATASET.upper()].TAXONOMY_FILE_PATH, encoding='utf-8') as file:
        taxonomies = {t['taxonomy_id'] if 'taxonomy_id' in t else t['taxonomy_name']: t
                      for t in json.load(file)}

    evaluator = Evaluator(eval_thresh=cfg.TEST.EVAL_THRESH, sweep=cfg.TEST.VOXEL_THRESH,
                          surface=cfg.TEST.SURFACE if surface is None else surface,
                          taus=cfg.TEST.FSCORE_TAUS, n_points=cfg.TEST.N_SURFACE_POINTS,
                          seed=cfg.CONST.RNG_SEED, ceiling=cfg.TEST.FSCORE_CEILING)
    bce_loss = torch.nn.BCEWithLogitsLoss()
    losses = {'coarse': 0.0, 'final': 0.0}

    for model in (encoder, decoder, refiner, merger):
        model.eval()

    n_samples = 0
    for batch_idx, (taxonomy_ids, sample_names, images, ground_truth) in enumerate(test_data_loader):
        with torch.no_grad():
            images = utils.helpers.var_or_cuda(images)
            ground_truth = utils.helpers.var_or_cuda(ground_truth)
            # Full precision, so reported metrics do not depend on the training precision.
            coarse, final, _ = forward_volumes(cfg, encoder, decoder, refiner, merger,
                                               images, epoch_idx, use_merger)
            size = len(sample_names)
            losses['coarse'] += bce_loss(coarse, ground_truth).item() * size
            losses['final'] += bce_loss(final, ground_truth).item() * size
            probability = torch.sigmoid(final)
        n_samples += size

        probabilities, truths = probability.cpu().numpy(), ground_truth.cpu().numpy()
        for i in range(size):
            taxonomy_id = taxonomy_ids[i] if isinstance(taxonomy_ids[i], str) else taxonomy_ids[i].item()
            row = evaluator.add(taxonomy_id, sample_names[i], probabilities[i], truths[i])
            logging.debug(f'{taxonomy_id}/{sample_names[i]} {row}')

        if output_dir and test_writer and batch_idx == 0:
            img_dir = os.path.join(output_dir, 'images')
            for i in range(min(3, size)):
                gv = utils.helpers.get_volume_views(probabilities[i:i + 1], img_dir, 'GV', i, epoch_idx)
                test_writer.add_image(f'Model{i:02d}/Reconstructed', gv, epoch_idx)
                gt = utils.helpers.get_volume_views(truths[i:i + 1], img_dir, 'GT', i, epoch_idx)
                test_writer.add_image(f'Model{i:02d}/GroundTruth', gt, epoch_idx)

    summary = evaluator.summary()
    summary['split'] = split
    summary['n_views'] = cfg.CONST.N_VIEWS_RENDERING
    summary['loss'] = {k: v / n_samples for k, v in losses.items()}
    print_summary(cfg, summary, taxonomies)

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        path = os.path.join(output_dir, f'metrics_{split}_epoch{epoch_idx + 1:03d}.json')
        with open(path, 'w', encoding='utf-8') as file:
            json.dump(summary, file, indent=2)

    if test_writer is not None:
        test_writer.add_scalar('EncoderDecoder/EpochLoss', summary['loss']['coarse'], epoch_idx + 1)
        test_writer.add_scalar('Refiner/EpochLoss', summary['loss']['final'], epoch_idx + 1)
        for key, value in summary['overall'].items():
            test_writer.add_scalar(f'Metrics/{key}', value, epoch_idx + 1)

    return summary


def print_summary(cfg, summary, taxonomies):
    columns = ['iou', 'voxel_f1'] + [f'fscore@{t:g}' for t in cfg.TEST.FSCORE_TAUS] + ['chamfer']
    columns = [c for c in columns if c in summary['overall']]
    baseline_key = f'{cfg.CONST.N_VIEWS_RENDERING}-view'
    print(f'\n===== {summary["split"].upper()} RESULTS at fixed t={summary["eval_thresh"]:g} =====')
    print('\t'.join(['Category', '#', '3D-R2N2 IoU'] + columns))
    for taxonomy_id, row in summary['categories'].items():
        info = taxonomies.get(taxonomy_id, {})
        baseline = info.get('baseline', {}).get(baseline_key)
        print('\t'.join([str(info.get('taxonomy_name', taxonomy_id)), str(row['n_samples']),
                         f'{baseline:.4f}' if baseline is not None else 'N/a']
                        + [f'{row[c]:.4f}' for c in columns]))
    for label in ('overall', 'category_mean'):
        print('\t'.join([label, '', ''] + [f'{summary[label][c]:.4f}' for c in columns]))
    sweep = {k.split('@')[1]: round(v, 4) for k, v in summary['overall'].items() if k.startswith('sweep_')}
    print(f'IoU sweep (diagnostic only, do not select on test): {sweep}\n')
test_net.__test__ = False
