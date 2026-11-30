"""Compare random six-fold evaluation and the retrospective holdout on their full Katz grids."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from physics_priors.analysis import discovery_holdout
from physics_priors.analysis.prior_scores import HISTORIES, N_FOLDS, WEIGHTS, aggregate, digest, read_fits, read_json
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
    fits = read_fits(scores_path, HISTORIES, WEIGHTS, expected, folded=True)
    means, _ = aggregate(fits, branches, WEIGHTS, np.array(SHARES))
    grid = {}
    for hi, h in enumerate(HISTORIES):
        for wi, w in enumerate(WEIGHTS[1:], start=1):
            for ai, share in enumerate(SHARES):
                values = means[hi, wi, ai]
                grid[h, w, share] = math.exp(values[-1]), int(np.sum(values[:-1] > 0)), *np.exp(values[:-1])
    return grid, branches


def appendix_table(history, grid):
    lines = [
        r"\begin{table}[!htbp]\centering\small",
        rf"\caption{{Context length {history}. Random six-fold cross-validation (CV) and the retrospective discovery holdout. Each entry gives the overall probability ratio and, in parentheses, the number of improving branches out of seven.}}",
        rf"\label{{tab:katz-grid-h{history}}}",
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
    lines.extend([r"\bottomrule\end{tabular}", r"\end{table}", ""])
    return "\n".join(lines)


def reproduce(root, output, *, figure_dir=None):
    random, branches = random_grid(root)
    fixed, fixed_branches, _ = discovery_holdout.calculate(root)
    if fixed.keys() != random.keys() or branches != fixed_branches:
        raise ValueError("The designs must report the same grid and branch order.")
    grid = {}
    for key, values in random.items():
        h, w, share = key
        ratio, count = values[:2]
        discovery_ratio, discovery_count = fixed[key][:2]
        grid[key] = dict(history=h, weight=w, share=share, cv_ratio=ratio, cv_branches=count,
                         discovery_ratio=discovery_ratio, discovery_branches=discovery_count)
    output.mkdir(exist_ok=True, parents=True)
    with (output / "comparison_grid.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=next(iter(grid.values())).keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(grid.values())
    tables = [appendix_table(h, grid) for h in HISTORIES]
    (output / "prior_grid_tables.tex").write_text("\n".join(tables))
    best = max(grid.values(), key=lambda row: math.sqrt(row["cv_ratio"] * row["discovery_ratio"]))
    summary = dict(settings=len(grid), best_shared=best)
    for design in ("cv", "discovery"):
        summary[design] = dict(overall_above_one=sum(r[f"{design}_ratio"] > 1 for r in grid.values()),
                               all_branches_above_one=sum(r[f"{design}_branches"] == 7 for r in grid.values()))
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if figure_dir is not None:
        from physics_priors.analysis.prior_comparison_plot import plot_comparison

        key = best["history"], best["weight"], best["share"]
        plot_comparison(figure_dir, branches, random[key][2:], fixed[key][2:], summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(".scratch/prior-design-comparison"))
    parser.add_argument("--figure-dir", type=Path, help="Also write the prior-comparison figure as PDF and PNG here.")
    args = parser.parse_args()
    require_checkout()
    print(json.dumps(reproduce(ROOT, args.output, figure_dir=args.figure_dir), indent=2))


if __name__ == "__main__":
    main()
