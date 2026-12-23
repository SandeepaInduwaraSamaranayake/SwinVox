# -*- coding: utf-8 -*-
#
# Developed by Sandeepa Samaranayake <sandeepasamaranayake@outlook.com>

import unittest

import numpy as np
from scipy.spatial.distance import cdist

from utils import metrics
from utils.evaluator import Evaluator


def box(n, lo, hi):
    """Cube occupying the fraction [lo, hi) of the grid on every axis."""
    g = np.zeros((n, n, n), bool)
    a, b = int(round(lo * n)), int(round(hi * n))
    g[a:b, a:b, a:b] = True
    return g


class SurfaceMetricTests(unittest.TestCase):
    def test_identical_small_shape_is_near_one(self):
        r = metrics.surface_metrics(box(32, .35, .65), box(32, .35, .65))
        self.assertGreater(r['fscore@0.01'], 0.97)
        self.assertGreater(r['fscore@0.02'], 0.999)

    def test_identical_large_shape_matches_sampling_theory(self):
        # Independent reference: for n uniform points on area A, the chance that a
        # surface point has a neighbour within d is about 1 - exp(-n*pi*d^2/A).
        side, n, d = 0.75, 8192, 0.01
        expected = 1 - np.exp(-n * np.pi * d ** 2 / (6 * side ** 2))
        r = metrics.surface_metrics(box(32, .125, .875), box(32, .125, .875))
        self.assertAlmostEqual(r['fscore@0.01'], expected, delta=0.03)

    def test_disjoint_shapes_score_zero(self):
        r = metrics.surface_metrics(box(32, .0, .25), box(32, .6, .9))
        self.assertEqual(r['fscore@0.01'], 0.0)
        self.assertEqual(metrics.voxel_metrics(box(32, .0, .25), box(32, .6, .9))['iou'], 0.0)

    def test_partial_overlap(self):
        gt = np.zeros((32, 32, 32), bool)
        gt[8:24, 8:24, 8:24] = True
        pred = gt.copy()
        pred[16:24] = False                       # half of the object is missing
        r = metrics.surface_metrics(pred, gt)
        self.assertGreater(r['precision@0.02'], r['recall@0.02'])
        self.assertTrue(0.2 < r['fscore@0.02'] < 0.9)
        self.assertAlmostEqual(metrics.voxel_metrics(pred, gt)['iou'], 0.5)
        self.assertAlmostEqual(metrics.voxel_metrics(pred, gt)['voxel_f1'], 2 / 3)

    def test_empty_cases(self):
        full, empty = box(32, .25, .75), np.zeros((32, 32, 32), bool)
        r = metrics.surface_metrics(empty, full)
        self.assertEqual((r['fscore@0.01'], r['empty_prediction']), (0.0, 1.0))
        self.assertTrue(np.isnan(r['chamfer']))
        self.assertIsNone(metrics.surface_metrics(full, empty))
        self.assertIsNone(metrics.surface_metrics(empty, empty))

    def test_surface_touching_border(self):
        g = np.ones((32, 32, 32), bool)
        p = metrics.sample_surface(g, 1000, np.random.default_rng(0))
        self.assertEqual(p.shape, (1000, 3))
        self.assertTrue(p.min() >= -1e-6 and p.max() <= 1 + 1e-6)

    def test_resolution_consistency(self):
        a = metrics.surface_metrics(box(32, .25, .75), box(64, .25, .75))
        self.assertGreater(a['fscore@0.02'], 0.9)
        self.assertLess(a['chamfer'], 0.01)

    def test_seed_reproducibility(self):
        a, b = box(32, .2, .7), box(32, .25, .75)
        self.assertEqual(metrics.surface_metrics(a, b, seed=3), metrics.surface_metrics(a, b, seed=3))
        self.assertNotEqual(metrics.surface_metrics(a, b, seed=3), metrics.surface_metrics(a, b, seed=4))

    def test_threshold_monotonic(self):
        taus = (0.005, 0.01, 0.02, 0.05, 0.1)
        r = metrics.surface_metrics(box(32, .25, .75), box(32, .3, .8), taus=taus)
        values = [r[f'fscore@{t:g}'] for t in taus]
        self.assertEqual(values, sorted(values))

    def test_matches_brute_force(self):
        rng = np.random.default_rng(1)
        a, b = rng.random((300, 3)), rng.random((400, 3))
        d = cdist(a, b)
        p, r = (d.min(1) < 0.1).mean(), (d.min(0) < 0.1).mean()
        out = metrics.point_fscore(a, b, (0.1,))
        self.assertAlmostEqual(out['fscore@0.1'], 2 * p * r / (p + r))
        self.assertAlmostEqual(out['chamfer'], (d.min(1).mean() + d.min(0).mean()) / 2)

    def test_known_offset_planes(self):
        a = np.random.default_rng(0).random((20000, 3))
        a[:, 2] = 0
        b = a + np.array([0, 0, 0.015])
        out = metrics.point_fscore(a, b, (0.01, 0.02))
        self.assertEqual(out['fscore@0.01'], 0.0)
        self.assertEqual(out['fscore@0.02'], 1.0)


class EvaluatorTests(unittest.TestCase):
    def test_fixed_threshold_and_aggregation(self):
        gt = box(32, .25, .75)
        ev = Evaluator(eval_thresh=0.3, sweep=(0.3, 0.5))
        ev.add('a', 's1', gt * 0.4, gt)          # found at 0.3, empty at 0.5
        ev.add('b', 's2', gt * 0.0, gt)
        ev.add('b', 's3', gt * 0.0, gt)
        s = ev.summary()
        self.assertAlmostEqual(s['overall']['iou'], 1 / 3)
        self.assertAlmostEqual(s['category_mean']['iou'], 0.5)
        self.assertEqual(s['overall']['empty_prediction_count'], 2)
        self.assertEqual(s['overall']['sweep_iou@0.5'], 0.0)

    def test_order_independent(self):
        gt, pred = box(32, .25, .75), box(32, .3, .8) * 1.0
        a, b = Evaluator(), Evaluator()
        x = a.add('a', 's1', pred, gt)
        b.add('a', 's0', pred, gt)
        self.assertEqual(x, b.add('a', 's1', pred, gt))


if __name__ == '__main__':
    unittest.main()
