"""Draw the paper's comparison of branch-dependent and pooled priors."""

from matplotlib.figure import Figure
from matplotlib.ticker import NullLocator


def plot_comparison(directory, branches, cv_ratios, holdout_ratios, summary):
    # Match the branch order in the decay-rate figure.
    labels = {
        "Astrophysics": "Astrophysics and cosmology",
        "QM": "Quantum mechanics",
        "Waves+optics": "Waves and optics",
        "EM": "Electromagnetism",
        "Fluid+continuum": "Fluid and continuum mechanics",
        "Mechanics": "Mechanics",
        "Thermo": "Thermodynamics and kinetic theory",
    }
    cv = dict(zip(branches, cv_ratios, strict=True))
    holdout = dict(zip(branches, holdout_ratios, strict=True))
    if set(labels) != set(cv):
        raise ValueError("The figure needs the seven branches in the manuscript.")
    best = summary["best_shared"]
    rows = [(name, cv[branch], holdout[branch]) for branch, name in labels.items()]
    rows.append(("Overall", best["cv_ratio"], best["discovery_ratio"]))

    blue, rust = "#265777", "#a54b26"
    fig = Figure(figsize=(8.5, 3.55), facecolor="white")
    ratios, grid = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.12, 1]})
    fig.subplots_adjust(left=.29, right=.97, bottom=.24, top=.82, wspace=.30)
    for axis in (ratios, grid):
        axis.set_axisbelow(True)
        axis.spines[:].set_visible(False)
        axis.tick_params(axis="both", length=0, labelsize=10)
        axis.grid(axis="x", color="#e1e5e8", linewidth=.7)

    ratios.set_title("A   At the best shared setting", loc="left", fontsize=12, weight="bold", pad=10)
    ratios.set_xscale("log")
    ratios.set_xticks([1, 1.5, 2, 3, 4], labels=["1×", "1.5×", "2×", "3×", "4×"])
    ratios.xaxis.set_minor_locator(NullLocator())
    ratios.set_xlim(.92, 4.25)
    ratios.axvline(1, color="#656b72", linewidth=1.1, linestyle="--")
    ratios.set_xlabel("Branch-dependent / pooled probability", fontsize=10, labelpad=6)
    ratios.axhline(6.6, color="#c6cdd2", linewidth=.7)
    positions = [0, 1, 2, 3, 4, 5, 6, 7.4]
    for y, (_, cross_validation, retrospective) in zip(positions, rows, strict=True):
        ratios.plot([cross_validation, retrospective], [y, y], color="#b3bec5", linewidth=1.4)
    cv_points = ratios.scatter([row[1] for row in rows], positions, s=41, color=blue, zorder=3)
    holdout_points = ratios.scatter([row[2] for row in rows], positions, s=37, color=rust, marker="D", zorder=3)
    ratios.set_yticks(positions, labels=[row[0] for row in rows])
    ratios.get_yticklabels()[-1].set_weight("bold")
    ratios.set_ylim(8, -.6)
    for value, color, offset, alignment in [(best["cv_ratio"], blue, 6, "left"),
                                            (best["discovery_ratio"], rust, -6, "right")]:
        ratios.annotate(f"{value:.2f}×", (value, positions[-1]), xytext=(offset, 0),
                        textcoords="offset points", ha=alignment, va="center", fontsize=9, color=color)

    grid.set_title(f"B   Across all {summary['settings']:,} settings", loc="left", fontsize=12, weight="bold", pad=10)
    grid.set_xlim(0, 117)
    grid.set_xticks([0, 25, 50, 75, 100], labels=["0", "25", "50", "75", "100%"])
    grid.set_yticks([])
    grid.set_ylim(0, 4)
    for y, metric, label in [(3.0, "overall_above_one", "Overall ratio above 1×"),
                             (1.0, "all_branches_above_one", "Ratio above 1× in all seven branches")]:
        grid.text(0, y + .58, label, va="center", fontsize=10)
        for height, design, color in [(y, "cv", blue), (y - .45, "discovery", rust)]:
            percent = 100 * summary[design][metric] / summary["settings"]
            grid.barh(height, percent, height=.28, color=color)
            grid.text(percent + 1.7, height, f"{percent:.1f}".removesuffix(".0") + "%",
                      va="center", fontsize=10, color=color)
    grid.set_xlabel("Share of tested settings", fontsize=10, labelpad=6)
    fig.legend([cv_points, holdout_points], ["Random six-fold cross-validation", "Retrospective discovery holdout"],
               loc="lower center", bbox_to_anchor=(.55, .004), ncol=2, frameon=False,
               fontsize=10, handletextpad=.15, columnspacing=1.7)

    directory.mkdir(parents=True, exist_ok=True)
    fig.savefig(directory / "prior_comparison.pdf", bbox_inches="tight", pad_inches=.09)
    fig.savefig(directory / "prior_comparison.png", dpi=200, bbox_inches="tight", pad_inches=.09)
