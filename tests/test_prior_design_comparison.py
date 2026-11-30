"""Checks for the two evaluation designs reported together in the paper."""
import csv
import gzip
import math
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from physics_priors.analysis import prior_design_comparison as comparison
from physics_priors.analysis import prior_refit as baseline
from physics_priors.analysis.prior_scores import holdout_roles
from physics_priors.paths import ROOT


class PriorDesignTests(unittest.TestCase):
    def test_random_folds_cover_all_labels_with_unfiltered_training(self):
        with TemporaryDirectory() as directory:
            plan = baseline.prepare(Path(directory), "sixfold")
        labels = {r["id"]: r["tags"] for r in plan["rows"]}
        tested = []
        counts = []
        for fold in plan["folds"]:
            held = fold["test"]
            tested.extend(held)
            counts.append(Counter(b for ident in held for b in labels[ident]))
            train = fold["train"]
            self.assertCountEqual(train, set(labels) - set(held))
        self.assertCountEqual(tested, labels.keys())
        for branch in plan["branches"]:
            sizes = [c[branch] for c in counts]
            self.assertLessEqual(max(sizes) - min(sizes), 1)

    def test_holdout_refit_uses_only_reviewed_train_and_test_ids(self):
        with TemporaryDirectory() as directory:
            plan = baseline.prepare(Path(directory), "holdout")
        self.assertEqual(len(plan["folds"]), 1)
        fold = plan["folds"][0]
        self.assertEqual((len(fold["train"]), len(fold["test"])), (510, 182))
        self.assertTrue(set(fold["train"]).isdisjoint(fold["test"]))
        published = baseline.read_json(ROOT / "data/catalog/prior_split.json")
        self.assertCountEqual(fold["test"], published["test"])
        self.assertCountEqual(fold["train"], published["train"])

    def test_holdout_rejects_a_train_test_swap_with_unchanged_counts(self):
        split = baseline.read_json(ROOT / "data/catalog/prior_split.json")
        reference = baseline.read_json(ROOT / "results/prior_scoring/fixed_holdout/summary.json")
        ids = [*split["train"], *split["test"], *split["excluded"]]
        split["train"][0], split["test"][0] = split["test"][0], split["train"][0]
        with self.assertRaisesRegex(ValueError, "role assignments"):
            holdout_roles(split, ids, reference["fit"])

    def test_katz_refit_matches_archived_tree_scores(self):
        scores_path = ROOT / "results/prior_scoring/random_sixfold/scores.csv.gz"
        with gzip.open(scores_path, "rt", newline="") as stream:
            reference = next(csv.DictReader(stream))
        with TemporaryDirectory() as directory:
            plan = baseline.prepare(Path(directory), "sixfold")
        fold = plan["folds"][int(reference["fold"])]
        plan["folds"] = [{"train": fold["train"], "test": [reference["id"]]}]
        plan["branches"] = [reference["branch"]]
        keys, scores, _ = baseline.score_history(int(reference["history"]), plan, (1, 2))
        self.assertEqual(keys, [(reference["id"], 0, reference["branch"])])
        self.assertAlmostEqual(scores[0, 0], float(reference["pooled_logp"]), places=12)
        self.assertAlmostEqual(scores[1, 0], float(reference["weighted_logp_2"]), places=12)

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
        published = baseline.read_json(ROOT / "results/prior_scoring/design_comparison/summary.json")
        for design in ("cv", "discovery"):
            self.assertEqual(summary[design], published[design])
        best = summary["best_shared"]
        self.assertEqual((best["history"], best["weight"], best["share"]), (10, 5, 0.7))
        self.assertEqual((round(best["cv_ratio"], 2), round(best["discovery_ratio"], 2)), (2.63, 1.50))
        self.assertEqual(tables, (ROOT / "writeup/generated/prior_grid_tables.tex").read_text())
        for actual, expected in zip(rows, reference, strict=True):
            for key in ("history", "weight", "share", "cv_branches", "discovery_branches"):
                self.assertEqual(actual[key], expected[key])
            for key in ("cv_ratio", "discovery_ratio"):
                self.assertTrue(math.isclose(float(actual[key]), float(expected[key]), rel_tol=1e-12))
