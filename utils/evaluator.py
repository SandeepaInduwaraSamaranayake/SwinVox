# -*- coding: utf-8 -*-
#
# Developed by Sandeepa Samaranayake <sandeepasamaranayake@outlook.com> 

"""Per-sample metric collection and aggregation (framework independent).

Headline numbers use ONE threshold fixed in advance (cfg.TEST.EVAL_THRESH). The sweep
over cfg.TEST.VOXEL_THRESH is a diagnostic and must not be used to pick a test result.
"""
import numpy as np

from utils import metrics


class Evaluator:
    def __init__(self, eval_thresh=0.3, sweep=(0.2, 0.3, 0.4, 0.5), surface=True,
                 taus=(0.01, 0.02), n_points=8192, seed=0, ceiling=False):
        self.eval_thresh = eval_thresh
        self.sweep = tuple(sweep)
        self.surface = surface
        self.taus = tuple(taus)
        self.n_points = n_points
        self.seed = seed
        self.ceiling = ceiling
        self.records = []  # (taxonomy_id, sample_name, {metric: value})

    def add(self, taxonomy_id, sample_name, probability, ground_truth):
        probability = np.asarray(probability)
        gt = np.asarray(ground_truth) > 0.5
        pred = probability >= self.eval_thresh
        row = metrics.voxel_metrics(pred, gt)
        for th in self.sweep:
            row[f'sweep_iou@{th:g}'] = metrics.voxel_metrics(probability >= th, gt)['iou']
        if self.surface:
            result = metrics.surface_metrics(
                pred, gt, self.taus, self.n_points,
                metrics.sample_seed(f'{taxonomy_id}/{sample_name}', self.seed), self.ceiling)
            if result is None:
                row['invalid_ground_truth'] = 1.0
            else:
                row.update(result)
        self.records.append((taxonomy_id, sample_name, row))
        return row

    @staticmethod
    def _mean(rows):
        keys = sorted({k for r in rows for k in r})
        out = {'n_samples': len(rows)}
        for key in keys:
            values = np.array([r[key] for r in rows if key in r], float)
            if key in ('empty_prediction', 'invalid_ground_truth'):
                out[key + '_count'] = int(values.sum())
            else:
                finite = values[np.isfinite(values)]
                out[key] = float(finite.mean()) if len(finite) else float('nan')
        return out

    def summary(self):
        """{'overall': sample mean, 'category_mean': mean over categories, 'categories': {...}}"""
        if not self.records:
            raise ValueError('No samples were evaluated.')
        categories = {}
        for taxonomy_id, _, row in self.records:
            categories.setdefault(taxonomy_id, []).append(row)
        per_category = {k: self._mean(v) for k, v in categories.items()}
        keys = [k for k in self._mean([r for _, _, r in self.records])
                if k != 'n_samples' and not k.endswith('_count')]
        category_mean = {k: float(np.mean([c[k] for c in per_category.values() if k in c]))
                         for k in keys}
        return {'eval_thresh': self.eval_thresh,
                'overall': self._mean([r for _, _, r in self.records]),
                'category_mean': category_mean,
                'categories': per_category}
