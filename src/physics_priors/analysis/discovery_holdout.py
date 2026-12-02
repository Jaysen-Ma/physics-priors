"""Reproduce branch-level results from the retrospective holdout score archive."""
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean, median

import numpy as np

from physics_priors.paths import ROOT, require_checkout
from physics_priors.analysis.prior_scores import (
    HISTORIES, WEIGHTS, aggregate, digest, holdout_roles, load_formula_roster, read_fits, read_json,
)


def calculate(root):
    split = json.loads((root / "data/catalog/prior_split.json").read_bytes())
    receipt = read_json(root / "results/prior_scoring/random_sixfold/receipt.json")
    catalogue = load_formula_roster(root, receipt["reproduction_roster_sha256"])
    branches = catalogue["branches"]
    directory = root / "results/prior_scoring/fixed_holdout"
    reference = json.loads((directory / "summary.json").read_bytes())
    fit = reference["fit"]
    train, test = holdout_roles(split, (r["id"] for r in catalogue["rows"]), fit)
    if digest(directory / "scores.csv.gz") != fit["scores_sha256"]:
        raise ValueError("The retrospective scores differ from the archived fit.")
    expected = {(r["id"], 0, b) for r in catalogue["rows"] if r["id"] in test for b in r["tags"]}
    histories, weights = HISTORIES, WEIGHTS
    shares = np.arange(11) / 10
    fits = read_fits(directory / "scores.csv.gz", histories, weights, expected, folded=False)
    averages, counts = aggregate(fits, branches, weights, shares)
    grid = {}
    for hi, history in enumerate(histories):
        for wi, weight in enumerate(weights[1:], start=1):
            for ai, share in enumerate(shares[1:], start=1):
                means = averages[hi, wi, ai]
                grid[history, weight, share] = (
                    math.exp(means[-1]), int(np.sum(means[:-1] > 0)), *np.exp(means[:-1])
                )

    setting = reference["primary_setting"]
    history, weight, share = setting["history"], setting["training_weight"], setting["mixture_share"]
    keys, scores = fits[history]
    weighted = scores[weights.index(weight)]
    gains = np.logaddexp(math.log1p(-share), math.log(share) + weighted - scores[0])
    by_equation = defaultdict(list)
    higher = Counter()
    for (ident, _, branch), gain in zip(keys, gains, strict=True):
        by_equation[ident].append(gain)
        higher[branch] += int(gain > 0)
    ratios = {ident: math.exp(fmean(part)) for ident, part in by_equation.items()}
    primary = averages[histories.index(history), weights.index(weight), list(shares).index(share)]
    overall = math.exp(fmean(map(math.log, ratios.values())))
    if not math.isclose(overall, math.exp(primary[-1]), rel_tol=1e-13):
        raise ValueError("Independent aggregation by equation disagrees with the grid.")
    active = averages[:, 1:, 1:]
    summary = dict(fit=fit, primary_setting=setting, primary_ratio=overall, equations_above_one=sum(v > 1 for v in ratios.values()),
                median_ratio=median(ratios.values()), test=len(ratios), training=len(train),
                grid_settings=int(active[..., -1].size), grid_above_one=int(np.sum(active[..., -1] > 0)),
                grid_all_branches_above_one=int(np.sum(np.all(active[..., :-1] > 0, axis=-1))),
                branches={b: dict(ratio=math.exp(primary[j]), targets=counts[b], above_one=higher[b])
                          for j, b in enumerate(branches)})


    return grid, branches, summary


def reproduce(root, output):
    grid, branches, summary = calculate(root)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "grid.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["history", "weight", "share", "overall_equal_equation", "branches_above_one", *branches])
        for setting, result in grid.items():
            writer.writerow([*setting, *result])
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(".scratch/discovery-holdout-tables"))
    args = parser.parse_args()
    require_checkout()
    results = reproduce(ROOT, args.output)
    print(json.dumps(results, indent=2))
