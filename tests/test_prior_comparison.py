"""Checks on the tree encoder and the equation-weighted probability ratios."""
import math
import unittest

import numpy as np

from physics_priors.analysis.prior_scores import aggregate
from physics_priors.priors.history_katz import history_events, numeric_prefix


class PriorComparisonTests(unittest.TestCase):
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
                self.assertEqual(list(history_events(prefix, 1)), [
                    ('left', ('None',), '+'),
                    ('left', ('+',), left),
                    ('right', (left,), right),
                ])

    def test_overall_ratio_weights_each_formula_once(self):
        keys = [('g1', 0, 'A'), ('g1', 0, 'B'), ('g2', 0, 'A')]
        pooled = [-5.0, -5.0, -5.0]
        weighted = np.array(pooled) + np.log([4.0, 1.0, 1.0])
        fits = {'h3': (keys, np.array([pooled, weighted]))}
        logs, counts = aggregate(fits, ['A', 'B'], (1, 8), np.array([1.0]))
        self.assertEqual(counts, {'A': 2, 'B': 1, 'Overall': 2})
        np.testing.assert_allclose(
            np.exp(logs[0, 1, 0]), [2.0, 1.0, math.sqrt(2.0)], rtol=0, atol=1e-12
        )
