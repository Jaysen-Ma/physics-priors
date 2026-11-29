"""Checks for the two evaluation designs reported together in the paper."""
import csv
import math
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from physics_priors.analysis import prior_design_comparison as comparison
from physics_priors.analysis import random_sixfold as baseline
from physics_priors.paths import ROOT


class PriorDesignTests(unittest.TestCase):
    def test_random_folds_cover_all_labels_with_unfiltered_training(self):
        with TemporaryDirectory() as directory:
            plan = baseline.prepare(Path(directory))
        labels = {r["id"]: r["tags"] for r in plan["rows"]}
        tested = []
        counts = []
        for fold in plan["folds"]:
            held = fold["test"]
            tested.extend(held)
            counts.append(Counter(b for ident in held for b in labels[ident]))
            train = fold["train"]["random"]
            self.assertCountEqual(train, set(labels) - set(held))
        self.assertCountEqual(tested, labels.keys())
        for branch in plan["branches"]:
            sizes = [c[branch] for c in counts]
            self.assertLessEqual(max(sizes) - min(sizes), 1)

    def test_paired_tables_reproduce_all_cells_from_archived_scores(self):
        with TemporaryDirectory() as directory:
            out = Path(directory)
            summary = comparison.reproduce(ROOT, out)
            with (out / "comparison_grid.csv").open() as new, (
                ROOT / "results/prior_scoring/design_comparison/comparison_grid.csv"
            ).open() as saved:
                rows, reference = list(csv.DictReader(new)), list(csv.DictReader(saved))
            tables = (out / "prior_grid_tables.tex").read_text()
        self.assertEqual(len(rows), 1260)
        self.assertEqual(summary["settings"], len(rows))
        self.assertEqual(tables, (ROOT / "writeup/generated/prior_grid_tables.tex").read_text())
        for actual, expected in zip(rows, reference, strict=True):
            for key in ("history", "weight", "share", "cv_branches", "discovery_branches"):
                self.assertEqual(actual[key], expected[key])
            for key in ("cv_ratio", "discovery_ratio"):
                self.assertTrue(math.isclose(float(actual[key]), float(expected[key]), rel_tol=1e-12))
