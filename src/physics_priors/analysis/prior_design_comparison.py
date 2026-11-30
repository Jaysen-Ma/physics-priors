"""Compare random six-fold evaluation and the retrospective holdout on their full Katz grids."""
import argparse
import csv
import gzip
import json
import math
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from physics_priors.analysis import discovery_holdout
from physics_priors.analysis.random_sixfold import HISTORIES, N_FOLDS, WEIGHTS
from physics_priors.analysis.seven_branch_comparison import aggregate, digest, read_json
from physics_priors.paths import ROOT, require_checkout


SHARES = tuple(i / 10 for i in range(1, 11))


def random_grid(root):
    directory = root / "results/prior_scoring/random_sixfold"
    protocol_path = directory / "protocol.json"
    scores_path = directory / "scores.csv.gz"
    receipt = read_json(directory / "receipt.json")
    if digest(protocol_path) != receipt["protocol_sha256"] or digest(scores_path) != receipt["scores_sha256"]:
        raise ValueError("Random six-fold scores do not match the saved fit receipt.")
    protocol = read_json(protocol_path)
    roster_path = root / "data/priors/seven_branch_folds.json"
    split_path = root / "data/priors/random_sixfold.json"
    if digest(roster_path) != protocol["roster_sha256"] or digest(split_path) != protocol["split_sha256"]:
        raise ValueError("The roster or random folds differ from those used to fit the models.")
    if digest(root / "results/prior_scoring/fixed_holdout/scores.csv.gz") != protocol["discovery_scores_sha256"]:
        raise ValueError("The discovery score archive differs from the comparison protocol.")
    roster = read_json(roster_path)
    branches = roster["branches"]
    tags = {r["id"]: r["tags"] for r in roster["rows"]}
    folds = read_json(split_path)["test_folds"]
    held_ids = [ident for block in folds for ident in block]
    if len(folds) != N_FOLDS or len(held_ids) != len(tags) or set(held_ids) != set(tags):
        raise ValueError("The saved test folds must contain every equation exactly once.")
    expected = {(ident, k, b) for k, block in enumerate(folds) for ident in block for b in tags[ident]}
    by_history = defaultdict(list)
    with gzip.open(scores_path, "rt", newline="") as stream:
        for row in csv.DictReader(stream):
            by_history[int(row["history"])].append(row)
    if set(by_history) != set(HISTORIES):
        raise ValueError("Incomplete set of scored context lengths.")
    fits = {}
    columns = ["pooled_logp", *[f"weighted_logp_{w}" for w in WEIGHTS[1:]]]
    for h in HISTORIES:
        rows = by_history[h]
        keys = [(r["id"], int(r["fold"]), r["branch"]) for r in rows]
        scores = np.array([[float(r[c]) for r in rows] for c in columns])
        if len(keys) != len(expected) or set(keys) != expected or not np.isfinite(scores).all() or np.any(scores > 0):
            raise ValueError(f"Invalid probability or held-out equation at context length {h}.")
        fits[h] = keys, scores, None
    means, _ = aggregate(fits, branches, WEIGHTS, np.array(SHARES))
    grid = {}
    for hi, h in enumerate(HISTORIES):
        for wi, w in enumerate(WEIGHTS[1:], start=1):
            for ai, share in enumerate(SHARES):
                values = means[hi, wi, ai]
                grid[h, w, share] = math.exp(values[-1]), int(np.sum(values[:-1] > 0))
    return grid


def appendix_table(history, grid):
    lines = [
        r"\begin{table}[!htbp]\centering\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{@{}rl*{9}{r}@{}}\toprule",
        r" & & \multicolumn{9}{c}{Training weight $w$} \\",
        r"\cmidrule(l){3-11}",
        r"$\alpha$ & Design & 2 & 3 & 4 & 5 & 6 & 7 & 8 & 9 & 10 \\",
        r"\midrule",
    ]
    for share in SHARES:
        for design, label in (("cv", "CV"), ("discovery", "Holdout")):
            cells = []
            for w in WEIGHTS[1:]:
                row = grid[history, w, share]
                cells.append(f"{row[f'{design}_ratio']:.2f} ({row[f'{design}_branches']})")
            lines.append(" & ".join([f"{share:.1f}" if design == "cv" else "", label, *cells]) + r" \\")
    lines.extend([r"\bottomrule\end{tabular}",
                  rf"\caption{{Context length {history}. Random six-fold cross-validation (CV) and the retrospective discovery holdout. Each entry gives the overall probability ratio and, in parentheses, the number of improving branches out of seven.}}",
                  rf"\label{{tab:katz-grid-h{history}}}", r"\end{table}", ""])
    return "\n".join(lines)


def reproduce(root, output):
    random = random_grid(root)
    with tempfile.TemporaryDirectory() as temp:
        fixed_summary = discovery_holdout.reproduce(root, Path(temp))
        with (Path(temp) / "grid.csv").open(newline="") as stream:
            fixed = {(int(r["history"]), int(r["weight"]), float(r["share"])):
                     (float(r["overall_equal_equation"]), int(r["branches_above_one"]))
                     for r in csv.DictReader(stream)}
    if fixed.keys() != random.keys():
        raise ValueError("The designs must report the same grid of settings.")
    grid = {}
    for key, (ratio, count) in random.items():
        h, w, share = key
        discovery_ratio, discovery_count = fixed[key]
        grid[key] = dict(history=h, weight=w, share=share, cv_ratio=ratio, cv_branches=count,
                         discovery_ratio=discovery_ratio, discovery_branches=discovery_count)
    output.mkdir(exist_ok=True, parents=True)
    with (output / "comparison_grid.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=next(iter(grid.values())).keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(grid.values())
    tables = [appendix_table(h, grid) for h in HISTORIES]
    (output / "prior_grid_tables.tex").write_text("\n".join(tables))
    p = fixed_summary["primary_setting"]
    summary = dict(settings=len(grid), primary=grid[p["history"], p["training_weight"], p["mixture_share"]])
    for design in ("cv", "discovery"):
        summary[design] = dict(overall_above_one=sum(r[f"{design}_ratio"] > 1 for r in grid.values()),
                               all_branches_above_one=sum(r[f"{design}_branches"] == 7 for r in grid.values()))
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(".scratch/prior-design-comparison"))
    args = parser.parse_args()
    require_checkout()
    print(json.dumps(reproduce(ROOT, args.output), indent=2))


if __name__ == "__main__":
    main()
