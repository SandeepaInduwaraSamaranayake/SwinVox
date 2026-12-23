# -*- coding: utf-8 -*-
#
# Developed by Sandeepa Samaranayake <sandeepasamaranayake@outlook.com>

"""Voxel and surface reconstruction metrics (NumPy/SciPy only).

Surface F-Score follows Tatarchenko et al., CVPR 2019 (arXiv:1905.03678), as applied
to voxel outputs by Pix2Vox++ (arXiv:2006.12250):
  marching cubes -> area-uniform sampling of 8192 points per surface ->
  precision/recall of nearest-neighbour distances below d -> harmonic mean.
d is a fraction of the SIDE LENGTH of the reconstructed volume (not the bounding-box
diagonal or object size). All coordinates below are divided by that side length, so
F-Score@1% means d = 0.01 (0.32 voxel on a 32^3 grid).

Consequence: with a finite number of points, two independent samplings of the SAME
large surface score below 1 at 1%. `ceiling=True` reports that upper bound.
"""
import zlib

import numpy as np
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes


def voxel_metrics(pred, gt):
    """Voxel IoU and voxel-wise F1 of two boolean grids. F1 = 2*IoU/(1+IoU)."""
    pred, gt = np.asarray(pred, bool), np.asarray(gt, bool)
    tp = int(np.logical_and(pred, gt).sum())
    total = int(pred.sum()) + int(gt.sum())
    if total == 0:
        return {'iou': 1.0, 'voxel_f1': 1.0}
    return {'iou': tp / (total - tp), 'voxel_f1': 2 * tp / total}


def sample_surface(occupancy, n_points, rng):
    """Area-uniform points on the marching-cubes surface, in units of the grid side."""
    occupancy = np.asarray(occupancy, bool)
    if occupancy.ndim != 3 or len(set(occupancy.shape)) != 1:
        raise ValueError(f'Expected a cubic 3D grid, got {occupancy.shape}')
    if not occupancy.any():
        return np.empty((0, 3))
    # Pad so that surfaces touching the grid border are closed.
    padded = np.pad(occupancy, 1).astype(np.float32)
    verts, faces, _, _ = marching_cubes(padded, level=0.5)
    tri = verts[faces]
    areas = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    idx = rng.choice(len(faces), size=n_points, p=areas / areas.sum())
    r1 = np.sqrt(rng.random(n_points))[:, None]
    r2 = rng.random(n_points)[:, None]
    a, b, c = tri[idx, 0], tri[idx, 1], tri[idx, 2]
    points = (1 - r1) * a + r1 * (1 - r2) * b + r1 * r2 * c
    # Remove the padding offset; voxel i has its centre at (i + 0.5) / N.
    return (points - 0.5) / occupancy.shape[0]


def point_fscore(pred_points, gt_points, taus):
    """Precision, recall, F-Score at each tau, plus Chamfer distance, for two point sets."""
    out = {}
    if len(pred_points) == 0:
        for tau in taus:
            out.update({f'precision@{tau:g}': 0.0, f'recall@{tau:g}': 0.0, f'fscore@{tau:g}': 0.0})
        out['chamfer'] = float('nan')  # undefined; counted separately
        return out
    d_pred = cKDTree(gt_points).query(pred_points)[0]
    d_gt = cKDTree(pred_points).query(gt_points)[0]
    for tau in taus:
        p, r = float(np.mean(d_pred < tau)), float(np.mean(d_gt < tau))
        out[f'precision@{tau:g}'] = p
        out[f'recall@{tau:g}'] = r
        out[f'fscore@{tau:g}'] = 2 * p * r / (p + r) if p + r > 0 else 0.0
    out['chamfer'] = float(d_pred.mean() + d_gt.mean()) / 2  # symmetric L1
    return out


def sample_seed(key, base_seed=0):
    """Stable per-sample seed, independent of evaluation order."""
    return [int(base_seed), zlib.crc32(str(key).encode('utf-8'))]


def surface_metrics(pred, gt, taus=(0.01, 0.02), n_points=8192, seed=0, ceiling=False):
    """Surface metrics for two boolean grids. Returns None if the ground truth is empty.

    Grids may differ in resolution: each is normalised by its own side length.
    Prediction and ground truth use independent random streams.
    """
    seq = np.random.SeedSequence(seed).spawn(3)
    rng_pred, rng_gt, rng_ref = (np.random.default_rng(s) for s in seq)
    gt_points = sample_surface(gt, n_points, rng_gt)
    if len(gt_points) == 0:
        return None
    out = point_fscore(sample_surface(pred, n_points, rng_pred), gt_points, taus)
    out['empty_prediction'] = float(not np.any(pred))
    if ceiling:
        ref = point_fscore(sample_surface(gt, n_points, rng_ref), gt_points, taus)
        for tau in taus:
            out[f'ceiling@{tau:g}'] = ref[f'fscore@{tau:g}']
    return out
