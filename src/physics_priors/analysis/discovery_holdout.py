"""Reproduce the fixed-holdout tables from saved per-equation Katz scores."""
import argparse
import csv
import gzip
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean, median

import numpy as np

from physics_priors.paths import ROOT, require_checkout
from physics_priors.analysis.seven_branch_comparison import aggregate


def appendix_table(history, cells):
    lines = [
        r"\begin{table}[!htbp]\centering\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{@{}r*{9}{r}@{}}\toprule",
        r"& \multicolumn{9}{c}{Training weight $w$} \\",
        r"\cmidrule(l){2-10}",
        r"Mixture share $\alpha$ & 2 & 3 & 4 & 5 & 6 & 7 & 8 & 9 & 10 \\",
        r"\midrule",
    ]
    for share in range(1, 11):
        row = [cells[weight, share] for weight in range(2, 11)]
        values = [f"{ratio:.4f} ({wins})" for ratio, wins in row]
        lines.append(" & ".join([f"{share / 10:.1f}", *values]) + r" \\")
    lines.extend([r"\bottomrule\end{tabular}",
                  rf"\caption{{Equation-weighted probability ratios and branch counts for history length {history}.}}",
                  rf"\label{{tab:katz-grid-h{history}}}", r"\end{table}", ""])
    return "\n".join(lines)


def reproduce(root, output):
    split = json.loads((root / "data/catalog/prior_split.json").read_bytes())
    catalogue = json.loads((root / "data/priors/seven_branch_folds.json").read_bytes())
    branches = catalogue["branches"]
    test = set(split["test"])
    train = set(split["train"])
    excluded = set(split["excluded"])
    universe = {r["id"] for r in catalogue["rows"]}
    sizes = len(train), len(test), len(excluded)
    if sizes != (510, 182, 398) or (train | test | excluded) != universe or len(universe) != 1090:
        raise ValueError("The fixed split must partition the 1,090 study equations.")
    directory = root / "results/prior_scoring/fixed_holdout"
    reference = json.loads((directory / "summary.json").read_bytes())
    role_ids = json.dumps([sorted(train), sorted(test)], separators=(",", ":")).encode()
    fit = {
        "fit_protocol_sha256": split["protocol_sha256"],
        "scores_sha256": hashlib.sha256((directory / "scores.csv.gz").read_bytes()).hexdigest(),
        "role_ids_sha256": hashlib.sha256(role_ids).hexdigest(),
    }
    if fit != reference["fit"]:
        raise ValueError("The saved scores and role assignments must match the same fitted study.")
    expected = {(r["id"], b) for r in catalogue["rows"] if r["id"] in test for b in r["tags"]}
    by_history = defaultdict(list)
    with gzip.open(directory / "scores.csv.gz", "rt", newline="") as f:
        for row in csv.DictReader(f):
            by_history[int(row["history"])].append(row)
    histories = list(range(1, 15))
    if sorted(by_history) != histories:
        raise ValueError("Expected scores for all fourteen history lengths.")
    weights = list(range(1, 11))
    shares = np.arange(11) / 10
    columns = ["pooled_logp", *[f"weighted_logp_{w}" for w in weights[1:]]]
    fits = {}
    for h in histories:
        records = by_history[h]
        keys = [(r["id"], 0, r["branch"]) for r in records]
        scores = np.array([[float(r[col]) for r in records] for col in columns])
        if len(keys) != len(expected) or {(i, b) for i, _, b in keys} != expected or not np.isfinite(scores).all():
            raise ValueError(f"Invalid score or test-label assignment at history {h}.")
        fits[h] = (keys, scores, None)
    averages, counts = aggregate(fits, branches, weights, shares)
    output.mkdir(parents=True, exist_ok=True)
    tables = []
    with (output / "grid.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["history", "weight", "share", "overall_equal_equation", "branches_above_one", *branches])
        for hi, h in enumerate(histories):
            cells = {}
            for wi, w in enumerate(weights[1:], start=1):
                for ai, alpha in enumerate(shares[1:], start=1):
                    means = averages[hi, wi, ai]
                    overall = math.exp(means[-1])
                    positive = int(np.sum(means[:-1] > 0))
                    cells[w, ai] = (overall, positive)
                    writer.writerow([h, w, alpha, overall, positive, *np.exp(means[:-1])])
            tables.append(appendix_table(h, cells))
    (output / "prior_grid_tables.tex").write_text("\n".join(tables))

    setting = reference["primary_setting"]
    history, weight, share = setting["history"], setting["training_weight"], setting["mixture_share"]
    keys, scores, _ = fits[history]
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
    return dict(fit=fit, primary_setting=setting, primary_ratio=overall, equations_above_one=sum(v > 1 for v in ratios.values()),
                median_ratio=median(ratios.values()), test=len(ratios), training=len(train),
                grid_settings=int(active[..., -1].size), grid_above_one=int(np.sum(active[..., -1] > 0)),
                grid_all_branches_above_one=int(np.sum(np.all(active[..., :-1] > 0, axis=-1))),
                branches={b: dict(ratio=math.exp(primary[j]), targets=counts[b], above_one=higher[b])
                          for j, b in enumerate(branches)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(".scratch/discovery-holdout-tables"))
    args = parser.parse_args()
    require_checkout()
    results = reproduce(ROOT, args.output)
    (args.output / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))
