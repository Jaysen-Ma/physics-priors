"""Focused checks for exponential fitting and bootstrap resampling."""
import unittest

import numpy as np

from physics_priors.analysis.exponential_bootstrap import paired_convention_gap
from physics_priors.exponential_fit import (
    BOOTSTRAP_SEED,
    STATUS_DEGENERATE,
    STATUS_OK,
    bootstrap_type_matrix,
    fit_exponential,
)


def _exponential_counts(beta: float, n_ranks: int, total: float) -> np.ndarray:
    rank = np.arange(1, n_ranks + 1, dtype=float)
    p = np.exp(-beta * rank)
    p /= p.sum()
    return total * p


class ExponentialFitTests(unittest.TestCase):
    def test_recovers_known_exponential_frequencies(self):
        counts = _exponential_counts(0.33, 12, 1e6)
        fit = fit_exponential(counts)
        self.assertEqual(fit.status, STATUS_OK)
        self.assertAlmostEqual(fit.beta, 0.33, places=5)

    def test_order_of_input_counts_does_not_matter(self):
        counts = np.array([1, 4, 9, 2, 7], dtype=float)
        self.assertAlmostEqual(
            fit_exponential(counts).beta,
            fit_exponential(counts[::-1]).beta,
            places=10,
        )


class BootstrapRuleTests(unittest.TestCase):
    def test_paired_conventions_give_exactly_zero_change_for_identical_inputs(self):
        feynman = np.array([[12, 5, 2], [4, 9, 2], [17, 2, 3]])
        inflation = np.array([[8, 4, 4], [21, 3, 5], [5, 6, 10]])
        result = paired_convention_gap({
            "feynman": (feynman, feynman),
            "inflation": (inflation, inflation),
        }, n_boot=20)
        self.assertEqual(result["gap_change"], 0.0)
        self.assertEqual(result["gap_change_ci95"], [0.0, 0.0])

    def test_resample_reranks_the_operator_counts(self):
        matrix = np.array([[2, 3, 10], [50, 0, 0]], dtype=float)

        class OnlyFirst:
            def integers(self, low, high, size):
                return np.zeros(size, dtype=int)

        full, betas, statuses = bootstrap_type_matrix(matrix, n_boot=1, rng=OnlyFirst())
        expected = fit_exponential(2 * matrix[0])
        self.assertAlmostEqual(betas[0], expected.beta, places=7)
        self.assertEqual(statuses[0], expected.status)
        self.assertNotAlmostEqual(betas[0], full.beta)

    def test_reproducible_with_the_recorded_seed(self):
        matrix = np.array([[4, 1, 0], [3, 2, 1], [8, 0, 0], [1, 1, 1]], dtype=float)
        first = bootstrap_type_matrix(matrix, n_boot=20, seed=BOOTSTRAP_SEED)
        second = bootstrap_type_matrix(matrix, n_boot=20, seed=BOOTSTRAP_SEED)
        np.testing.assert_array_equal(first[1], second[1])
        self.assertEqual(list(first[2]), list(second[2]))

    def test_failed_draw_is_kept_as_missing(self):
        # A resample cannot invent a second rank.
        matrix = np.array([[1.0, 0.0]], dtype=float)
        fit, betas, statuses = bootstrap_type_matrix(matrix, n_boot=5)
        self.assertEqual(fit.status, STATUS_DEGENERATE)
        self.assertTrue(np.isnan(betas).all())
        self.assertTrue(np.all(statuses == STATUS_DEGENERATE))


class UntrimmedRegressionTests(unittest.TestCase):
    def test_default_retains_all_positive_ranks(self):
        fit = fit_exponential([339,153,123,107,103,72,70,49,29,9,9,7,2,1])
        self.assertEqual(fit.n_ranks, 14)
        self.assertAlmostEqual(fit.beta, 0.382469242, places=6)

    def test_default_is_stable_to_breaking_the_nine_count_tie(self):
        a = fit_exponential([339,153,123,107,103,72,70,49,29,9,9,7,2,1])
        b = fit_exponential([339,153,123,107,103,72,70,49,29,10,8,7,2,1])
        self.assertLess(abs(a.beta-b.beta), .01)

    def test_dictionary_uses_counts_not_operator_names(self):
        a = fit_exponential({'x':50,'plus':20,'sin':5})
        b = fit_exponential([50,20,5])
        self.assertEqual(a.beta,b.beta)


if __name__ == "__main__":
    unittest.main()
