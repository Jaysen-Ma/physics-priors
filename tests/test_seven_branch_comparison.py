"""Checks for the manuscript's seven-branch fold and scoring conventions."""

import copy
import csv
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from physics_priors.analysis import seven_branch_comparison as compare
from physics_priors.priors.history_katz import history_events, numeric_prefix


class SevenBranchTests(unittest.TestCase):
    def test_grid_reports_equal_branch_weight_and_omits_pooled_baseline(self):
        gains = np.zeros((1, 2, 2, 3))
        gains[0, 1, 1] = np.log([2.0, 0.5, 1.3])
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'grid.csv'
            compare.write_numeric_ablation(path, gains, (1, 2), (0.0, 0.1), ('h1',), ('A', 'B'))
            with path.open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 1)
            row = rows[0]
            self.assertEqual((row['history_length'], row['training_weight'], row['mixture_share']),
                             ('1', '2', '0.1'))
            self.assertAlmostEqual(float(row['overall_equal_branch']), 1.0)
            self.assertAlmostEqual(float(row['overall']), 1.3)
            self.assertEqual(row['branches_above_one'], '1')
            table = Path(directory) / 'grid.tex'
            compare.write_numeric_ablation_tables(table, path)
            self.assertIn('0.1 & 1.0000 (1)', table.read_text())

    def test_grid_peak_uses_a_single_history_score(self):
        ratios = np.array([[[1., 1.4], [1., 1.1]], [[1., 1.], [1., 1.2]]])
        self.assertEqual(compare.numeric_grid_peak(ratios, (4, 6), (0., 0.7000000000000001),
                                                   ('h1', 'h2')), {
            'weight': 4, 'share': 0.7, 'history': 'h1', 'overall_ratio': 1.4,
        })

    def test_numeric_leaves_at_history_length_one(self):
        cases = (
            ('u+u', ['+', 'x0', 'x0'], 'x', 'x'),
            ('u+v', ['+', 'x0', 'x1'], 'x', 'y'),
            ('u+2', ['+', 'x0', 'x1'], 'x', 'a'),
            ('2+u', ['+', 'x0', 'x1'], 'a', 'x'),
            ('2+3', ['+', 'x0', 'x1'], 'a', 'a'),
            ('pi+u', ['+', 'x0', 'x1'], 'a', 'x'),
        )
        for formula, frozen, left, right in cases:
            with self.subTest(formula=formula):
                prefix = numeric_prefix(formula, frozen)
                self.assertEqual(list(history_events(prefix, 1, False)), [
                    ('left', ('None',), '+'),
                    ('left', ('+',), left),
                    ('right', (left,), right),
                ])

    def test_frozen_folds_exclude_held_out_groups(self):
        reference = compare.read_json(compare.RESULTS / 'expanded_fluid_cv.json')
        plan = compare.load_frozen_plan(reference)
        self.assertEqual(len(plan['rows']), 1090)
        self.assertEqual(sum(len(row['tags']) for row in plan['rows']), 1273)
        bad_plan = copy.deepcopy(plan)
        fold = bad_plan['folds'][0]
        fold['train'][bad_plan['training']].append(fold['purged'][0])
        with self.assertRaisesRegex(ValueError, 'Fold 1 differs'):
            compare.validate_folds(bad_plan)

    def test_overall_ratio_weights_each_formula_once(self):
        keys = [('g1', 0, 'A'), ('g1', 0, 'B'), ('g2', 0, 'A')]
        pooled = [-5.0, -5.0, -5.0]
        weighted = np.array(pooled) + np.log([4.0, 1.0, 1.0])
        fits = {'h3': (keys, np.array([pooled, weighted]), {})}
        logs, counts = compare.aggregate(fits, ['A', 'B'], (1, 8), np.array([1.0]))
        self.assertEqual(counts, {'A': 2, 'B': 1, 'Overall': 2})
        np.testing.assert_allclose(
            np.exp(logs[0, 1, 0]), [2.0, 1.0, math.sqrt(2.0)], rtol=0, atol=1e-12
        )
