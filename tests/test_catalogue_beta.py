import unittest

import numpy as np

from physics_priors import metalaw as M


class CatalogueBetaTests(unittest.TestCase):
    def test_log_least_squares_recovers_exact_frequencies(self):
        r = np.arange(1, 21)
        p = np.exp(-0.33 * r)
        p /= p.sum()
        beta, sigma = M.fit_beta_logls(p)
        self.assertAlmostEqual(beta, 0.33, places=5)
        self.assertLess(sigma, 1e-6)

    def test_log_least_squares_two_ranks(self):
        self.assertAlmostEqual(M.fit_beta_logls([2, 1])[0], np.log(2), places=6)

    def test_bootstrap_deterministic_and_bracketing(self):
        from physics_priors.catalog import record_as_entry, scatter_records
        e = [record_as_entry(r) for r in scatter_records("feynman")]
        a = M.beta_with_errors(e, reps=300)
        b = M.beta_with_errors(e, reps=300)
        self.assertEqual(a, b)
        self.assertLess(a["boot_p16"], a["beta"])
        self.assertLess(a["beta"], a["boot_p84"])
        self.assertGreater(a["boot_sigma"], 0)


if __name__ == "__main__":
    unittest.main()
