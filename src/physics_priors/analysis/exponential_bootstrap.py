#!/usr/bin/env python3
"""Exponential fitting with nonparametric bootstrap inference.

Primary fit: unweighted least squares of log frequency against a normalised
exponential, retaining every positive-count operator rank.
Uncertainty: 10,000 equation-level bootstrap replicates using the project seed.

Run from the repository root:

    .venv/bin/physics-priors-fit

Redraw the branch figure, including comparison collections, from saved results:

    .venv/bin/physics-priors-fit --branch-plot-only

Refit the merged fluid-mechanics collection and redraw the branch figure:

    .venv/bin/physics-priors-fit --fluid-branch-only
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
import time
import subprocess
from shutil import which
import platform
import scipy
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from physics_priors import RANDOM_SEED  # noqa: E402
from physics_priors import metalaw as M  # noqa: E402
from physics_priors.catalog import (  # noqa: E402
    entry_from_formula, load_feynman, load_feynman_lectures, load_wiki,
    record_as_entry, rewrite_units, scatter_records,
)
from physics_priors.catalog_tools import feynman as FY  # noqa: E402
from physics_priors.paths import PACKAGE_DIR, ROOT, code_hashes, require_checkout  # noqa: E402
from physics_priors.exponential_fit import (  # noqa: E402
    BOUNDS,
    PRIMARY_THRESHOLD,
    QUANTILE_METHOD,
    bootstrap_type_matrix,
    fit_from_type_counts,
    summarise_bootstrap,
)

OUT = ROOT / "results" / "exponential_fit"
FIG = ROOT / "writeup" / "figures"
GEN = ROOT / "writeup" / "generated"
FLUID_ROSTER = ROOT / "data" / "fluid_branch.csv"
ORDER = FY.ORDER
CORPORA = (
    ("feynman", "Feynman benchmark"),
    ("feynman_all", "Feynman benchmark + Lectures"),
    ("wiki", "Wikipedia"),
    ("inflation", "Encyclopaedia Inflationaris"),
    ("leemis", "Leemis"),
    ("fr", "f(R)"),
)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def matrix_from_entries(entries) -> np.ndarray:
    per = [M.rank_counts([entry]) for entry in entries]
    keys = sorted({key for counts in per for key in counts})
    if not keys:
        return np.zeros((len(entries), 0))
    return np.array([[counts.get(key, 0) for key in keys] for counts in per], dtype=float)


def fit_group(matrix, n_boot, rng):
    fit, betas, statuses = bootstrap_type_matrix(matrix, n_boot=n_boot, rng=rng)
    summary = summarise_bootstrap(fit, betas, statuses)
    summary["n_equations"] = int(matrix.shape[0])
    return summary


def paired_convention_gap(unit_matrices, n_boot):
    """Reproduce the paired change in the Feynman–inflation decay-rate gap."""
    # These spawn keys reproduce the original Appendix C.2 calculation.
    spawn_keys = {"feynman": 0, "inflation": 3}
    changes = {}
    for collection, key in spawn_keys.items():
        before, after = unit_matrices[collection]
        if before.shape[0] != after.shape[0]:
            raise ValueError(f"Paired convention fits need the same equations for {collection}.")
        stream = np.random.SeedSequence(RANDOM_SEED, spawn_key=(key,))
        before_fit, before_draws, _ = bootstrap_type_matrix(
            before, n_boot=n_boot, rng=np.random.default_rng(stream),
        )
        after_fit, after_draws, _ = bootstrap_type_matrix(
            after, n_boot=n_boot, rng=np.random.default_rng(stream),
        )
        delta = after_draws - before_draws
        if before_fit.beta is None or after_fit.beta is None or not np.isfinite(delta).all():
            raise ValueError(f"Paired convention fit failed for {collection}.")
        changes[collection] = before_fit.beta, after_fit.beta, delta

    feynman_before, feynman_after, feynman_delta = changes["feynman"]
    inflation_before, inflation_after, inflation_delta = changes["inflation"]
    gap_before = feynman_before - inflation_before
    gap_after = feynman_after - inflation_after
    return {
        "gap_as_written": gap_before,
        "gap_after_substitutions": gap_after,
        "gap_change": gap_after - gap_before,
        "gap_change_ci95": np.quantile(
            feynman_delta - inflation_delta, [0.025, 0.975], method=QUANTILE_METHOD,
        ).tolist(),
        "n_boot": n_boot,
        "seed_spawn_keys": spawn_keys,
    }


def fit_fluid_branch() -> dict:
    """Fit the reviewed fluid collection with the manuscript's counting convention."""
    feynman = {r.id: r for r in load_feynman() + load_feynman_lectures()}
    wikipedia = {r.id: r for r in load_wiki()}
    records_by_source = {"Feynman": feynman, "Wikipedia": wikipedia}
    with FLUID_ROSTER.open(encoding="utf-8", newline="") as stream:
        roster = list(csv.DictReader(stream))
    if len(roster) != len({row["id"] for row in roster}):
        raise ValueError("Fluid branch roster contains a repeated formula ID")

    entries = []
    for row in roster:
        ident, source = row["id"], row["source"]
        if source in records_by_source:
            entries.append(record_as_entry(records_by_source[source][ident]))
            continue
        if source != "Sourced fluid additions":
            raise ValueError(f"Unknown fluid formula source: {source}")
        variables = set(row["variable_names"].split())
        constants = set(row["constant_names"].split())
        formula = row["formula"]
        names = {key[5:] for key in M.count_operators(formula) if key.startswith("name:")}
        if names != variables | constants or variables & constants:
            raise ValueError(f"Incomplete variable and constant classification for {ident}")
        counts = M.count_operators(formula, variables)
        instances = sum(counts.values())
        entries.append(M.EIEntry(
            name=ident, formula=formula, n_variables=counts.pop(M.NULLARY_VARIABLE, 0),
            n_numbers=counts.pop(M.NULLARY_NUMBER, 0), n_constants=counts.pop(M.NULLARY_CONSTANT, 0),
            complexity_declared=instances, operator_counts=counts, repaired=False,
        ))
    summary = fit_group(
        matrix_from_entries(entries), 10000, np.random.default_rng(RANDOM_SEED),
    )
    return {**summary, "seed": RANDOM_SEED,
            "source_counts": dict(Counter(row["source"] for row in roster)),
            "roster_sha256": sha256(FLUID_ROSTER)}


def json_ready(value):
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return None if not np.isfinite(number) else number
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if value is None:
        return None
    return value


def save_fig(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def write_tex(payload: dict) -> None:
    """Write the collection counts and fitted values used in the manuscript."""
    corpora = payload["corpora"]["none"]
    leemis = corpora["leemis"]
    macros = {
        "nFeynBench": corpora["feynman"]["n_equations"],
        "nFeynAll": corpora["feynman_all"]["n_equations"],
        "nWiki": corpora["wiki"]["n_equations"],
        "betaEI": f"{corpora['inflation']['beta']:.3f}",
        "nEI": corpora["inflation"]["n_equations"],
        "betaLeemis": f"{leemis['beta']:.3f}",
        "nLeemis": leemis["n_equations"],
        "loLeemis": f"{leemis['ci95'][0]:.3f}",
        "hiLeemis": f"{leemis['ci95'][1]:.3f}",
        "nfR": corpora["fr"]["n_equations"],
        "nLectAdded": payload["n_lectures_added"],
    }
    lines = ["% Generated by physics-priors-fit. Do not edit."]
    lines.extend(rf"\newcommand{{\{name}}}{{{value}}}" for name, value in macros.items())
    GEN.mkdir(parents=True, exist_ok=True)
    (GEN / "numbers.tex").write_text("\n".join(lines) + "\n")


def interval_marker(ax, x, y, interval, color, marker="o"):
    lo, hi = interval
    if lo is None or hi is None or x is None:
        return
    ax.plot([lo, hi], [y, y], color=color, lw=1.6, solid_capstyle="butt")
    ax.plot([lo, hi], [y, y], "|", color=color, ms=8)
    ax.plot(x, y, marker, color=color, ms=5)


def plot_branches() -> None:
    """Redraw the manuscript comparison using the saved branch and collection estimates."""
    refs = json.loads((OUT / "branch_plot_reference.json").read_text())
    fluid = json.loads((OUT / "fluid_branch.json").read_text())
    corpora = json.loads((OUT / "summary.json").read_text())["corpora"]["none"]
    if fluid["roster_sha256"] != sha256(FLUID_ROSTER):
        raise ValueError("Fluid roster changed. Refit with --fluid-branch-only before redrawing the branch figure.")
    groups = (
        ("Seven physics branches", "#2a546f", "o", [
            *refs["branches"], {"label": "Fluid and continuum mechanics", **fluid},
        ]),
        ("Single-concept collections", "#a15034", "s", [
            *refs["single_branch_collections"], {"label": "Univariate distributions", **corpora["leemis"]},
        ]),
        ("Mixed-branch collections", "#555e68", "D", refs["mixed_branch_collections"]),
    )
    fig, ax = plt.subplots(figsize=(7.8, 5.7))
    fig.subplots_adjust(left=0.395, right=0.79, bottom=0.095, top=0.96)
    positions, labels = [], []
    y = 0
    for title, color, marker, rows in groups:
        ax.text(0, y, title, transform=ax.get_yaxis_transform(),
                va="center", fontsize=10, weight="bold", color=color)
        y -= 1
        for summary in sorted(rows, key=lambda row: row["beta"]):
            lo, hi = summary["ci95"]
            interval_marker(ax, summary["beta"], y, (lo, hi), color, marker)
            ax.text(1.045, y, f"{summary['beta']:.3f}  [{lo:.3f}, {hi:.3f}]",
                    transform=ax.get_yaxis_transform(), va="center", fontsize=8.6,
                    color="#28323b", clip_on=False)
            positions.append(y)
            labels.append(f"{summary['label']} ({summary['n_equations']:,})")
            y -= 1
        y -= 0.5
    ax.set_yticks(positions, labels)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color("#aeb9c2")
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e1e7eb", linewidth=0.7)
    ax.set_xlim(0.24, 0.50)
    ax.set_ylim(y + 0.85, 0.6)
    ax.set_xticks([0.25, 0.30, 0.35, 0.40, 0.45, 0.50])
    ax.set_xlabel(r"Fitted decay rate $\hat{\beta}$")
    save_fig(fig, "beta_by_branch")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--boot", type=int, default=10000)
    parser.add_argument("--branch-plot-only", action="store_true",
                        help="Redraw the branch and collection figure from saved results without refitting")
    parser.add_argument("--fluid-branch-only", action="store_true",
                        help="Refit only the merged fluid branch and redraw the manuscript comparison figure")
    args = parser.parse_args()
    require_checkout()
    if args.boot < 2:
        parser.error("--boot must be at least 2")
    global OUT
    if args.branch_plot_only or args.fluid_branch_only:
        if args.boot != 10000:
            parser.error("Figure update options use the primary 10,000-replicate analysis; omit --boot")
        if args.fluid_branch_only:
            (OUT / "fluid_branch.json").write_text(json.dumps(fit_fluid_branch(), indent=2) + "\n")
        plot_branches()
        print("Updated requested decay-rate figures.")
        return 0
    if args.boot != 10000:
        OUT = OUT / "diagnostics" / f"boot_{args.boot}"
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    rows, dedupe, added = FY.feynman_corpus()
    records = [record for record, _branch, _meta in rows]
    full_matrix = matrix_from_entries([record_as_entry(record) for record in records])
    groups = FY.groups_of(rows, branches=ORDER)
    labelled = np.unique(np.concatenate(list(groups.values())))
    n_boot = args.boot
    seed_seq = np.random.SeedSequence(RANDOM_SEED)
    spawn_index = 0

    def generator():
        nonlocal spawn_index
        child = seed_seq.spawn(1)[0]
        spawn_index += 1
        return np.random.default_rng(child), spawn_index

    def one(name, matrix):
        rng, index = generator()
        print(f"fit {name} n={matrix.shape[0]}", flush=True)
        summary = fit_group(matrix, n_boot, rng)
        summary["spawn_index"] = index
        return summary

    corpora = {"none": {}}
    for key, _label in CORPORA:
        if key == "feynman_all":
            matrix = full_matrix
        else:
            matrix = matrix_from_entries([record_as_entry(record) for record in scatter_records(key)])
        corpora["none"][key] = one(key, matrix)

    rng, index = generator()
    probabilities = np.full(labelled.size, 1 / labelled.size)
    positions = {key: np.searchsorted(labelled, indices) for key, indices in groups.items()}
    matrices = {key: full_matrix[indices] for key, indices in groups.items()}
    betas = {key: np.full(n_boot, np.nan) for key in groups}
    statuses = {key: [] for key in groups}
    for replicate in range(n_boot):
        # One multiplicity per expression, shared by every branch carrying it.
        weights = rng.multinomial(labelled.size, probabilities)
        for key, matrix in matrices.items():
            fit = fit_from_type_counts(weights[positions[key]] @ matrix, PRIMARY_THRESHOLD)
            betas[key][replicate] = np.nan if fit.beta is None else fit.beta
            statuses[key].append(fit.status)

    branches = {"none": {}}
    for key, matrix in matrices.items():
        original = fit_from_type_counts(matrix.sum(axis=0), PRIMARY_THRESHOLD)
        summary = summarise_bootstrap(original, betas[key], statuses[key])
        summary.update(n_equations=len(matrix), spawn_index=index)
        branches["none"][key] = summary

    # The constant-convention fits use the original streams numbered 13–15.
    skipped = 5
    seed_seq.spawn(skipped)
    spawn_index += skipped

    units = {}
    unit_matrices = {}
    for key in ("feynman", "wiki"):
        records_c = scatter_records(key)
        rewritten = [rewrite_units(record, "c1_hbar1") for record in records_c]
        simplified = matrix_from_entries([
            entry_from_formula(record, formula) for record, formula in zip(records_c, rewritten, strict=True)
        ])
        if key == "feynman":
            unit_matrices[key] = (matrix_from_entries([record_as_entry(record) for record in records_c]), simplified)
        units[key] = {
            "as_written": corpora["none"][key],
            "c1_hbar1": one(f"units__{key}__c1", simplified),
            "n_changed": int(sum(formula != record.formula for record, formula in zip(records_c, rewritten))),
        }
    inflation_records = scatter_records("inflation")
    rewritten = [M.set_names_to_one(record.formula, ("M",)) for record in inflation_records]
    simplified = matrix_from_entries([
        entry_from_formula(record, formula) for record, formula in zip(inflation_records, rewritten, strict=True)
    ])
    unit_matrices["inflation"] = (
        matrix_from_entries([record_as_entry(record) for record in inflation_records]), simplified,
    )
    units["inflation"] = {
        "as_written": corpora["none"]["inflation"],
        "M1": one("units__inflation__M1", simplified),
        "n_changed": int(sum(formula != record.formula for record, formula in zip(inflation_records, rewritten))),
    }

    print("fit paired change in the Feynman–inflation gap", flush=True)
    gap = paired_convention_gap(unit_matrices, n_boot)

    rank_curves = {}
    for key in ORDER:
        fit = fit_from_type_counts(full_matrix[groups[key]].sum(axis=0), PRIMARY_THRESHOLD)
        counts = fit.counts
        freq = counts / counts.sum()
        retained = np.zeros(counts.size, dtype=bool)
        retained[np.asarray(fit.retained_ranks) - 1] = True
        if fit.beta is None:
            model = None
        else:
            logp = -fit.beta * np.arange(1, counts.size + 1)
            logp -= np.logaddexp.reduce(logp)
            model = np.exp(logp).tolist()
        rank_curves[key] = {
            "rank": list(range(1, counts.size + 1)),
            "frequency": freq.tolist(),
            "retained": retained.tolist(),
            "model": model,
            "beta": fit.beta,
        }

    code_path = PACKAGE_DIR / "exponential_fit.py"
    code_files = [
        "__init__.py",
        "exponential_fit.py",
        "metalaw.py",
        "catalog.py",
        "paths.py",
        "analysis/exponential_bootstrap.py",
        "catalog_tools/feynman.py",
        "catalog_tools/build_feynman_lectures_catalog.py",
    ]
    data_files = [
        "data/catalog/feynman.json",
        str(FY.LABELS.relative_to(ROOT)),
        "data/catalog/feynman_lectures_v1.json",
        "data/catalog/feynman_lectures_v2.json",
        "data/catalog/feynman_lectures_v3.json",
        "data/catalog/wiki.json",
        "data/catalog/inflation.json",
        "data/catalog/leemis.json",
        "data/catalog/fr.json",
    ]
    git_head = None
    if (ROOT / ".git").exists() and which("git"):
        revision = subprocess.run(["git", "rev-parse", "--verify", "HEAD"], cwd=ROOT,
                                  text=True, capture_output=True, check=False)
        if revision.returncode == 0:
            git_head = revision.stdout.strip()
    payload = {
        "method": "exponential fitting with nonparametric bootstrap inference",
        "seed": RANDOM_SEED,
        "seed_sequence": "numpy.random.SeedSequence spawn order recorded as spawn_index",
        "n_boot": n_boot,
        "primary_threshold": PRIMARY_THRESHOLD,
        "thresholds": {"none": PRIMARY_THRESHOLD},
        "bounds": list(BOUNDS),
        "bound_tol": 1e-4,
        "quantile_method": QUANTILE_METHOD,
        "resampling_unit": "equation",
        "overlap": {
            "feynman_benchmark_inside_feynman_all": True,
            "branch_resampling": "Each formula has one bootstrap multiplicity across all of its branches.",
        },
        "provenance": {
            "fit_module_sha256": sha256(code_path),
            "code_sha256": code_hashes(code_files),
            "git_head": git_head,
            "versions": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
            "data_sha256": {name: sha256(ROOT / name) for name in data_files},
            "dedupe": dedupe,
            "lectures_added": added,
        },
        "n_feynman": len(rows),
        "n_lectures_added": int(sum(1 for _r, _b, meta in rows if meta["source"] != "benchmark")),
        "n_labelled": int(len(labelled)),
        "corpora": corpora,
        "branches": branches,
        "units": units,
        "constant_convention_gap": gap,
        "rank_curves": rank_curves,
        "runtime_s": time.time() - t0,
    }
    safe = json_ready(payload)
    (OUT / "summary.json").write_text(json.dumps(safe, indent=1) + "\n")
    if n_boot == 10000:
        (OUT / "fluid_branch.json").write_text(json.dumps(fit_fluid_branch(), indent=2) + "\n")
        write_tex(safe)
        plot_branches()
    print(f"done in {time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
