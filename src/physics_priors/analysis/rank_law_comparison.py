"""Fit and plot both rank laws for the physics collections and the univariate distributions."""

from functools import cache
from hashlib import sha256
import json
import math
from textwrap import fill

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import LogLocator, MaxNLocator, NullLocator
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp

from physics_priors.catalog import CATALOG_DIR, record_as_entry, scatter_records
from physics_priors.metalaw import rank_counts
from physics_priors.exponential_fit import BOUNDS, fit_exponential
from physics_priors.paths import ROOT, require_checkout


RESULTS = ROOT / 'results/exponential_fit'
FIGURES = ROOT / 'writeup/figures'
COUNTS_PATH = RESULTS / 'decay_rank_counts.json'
REFERENCE_PATH = RESULTS / 'branch_plot_reference.json'
MAX_OFFSET = 10**6


def log_probabilities(rank_offsets, slope, curvature):
    """Return the ranked log probabilities, including the exponential limit."""
    offsets = (np.log1p(curvature * rank_offsets) / curvature
               if curvature > 0 else rank_offsets)
    log_weights = -slope * offsets
    return log_weights - logsumexp(log_weights)


def fit_models(counts):
    counts = np.asarray(counts, dtype=float)
    if (counts.ndim != 1 or len(counts) < 3 or not np.isfinite(counts).all()
            or np.any(counts <= 0) or np.any(np.diff(counts) > 0)):
        raise ValueError('Expected at least three positive counts in descending rank order.')
    offsets = np.arange(len(counts), dtype=float)
    log_observed = np.log(counts / counts.sum())

    def loss(slope, curvature):
        residuals = log_observed - log_probabilities(offsets, slope, curvature)
        return float(np.mean(residuals ** 2))

    exponential = fit_exponential(counts)
    if exponential.beta is None:
        raise ValueError('The exponential fit did not converge.')
    beta = exponential.beta
    exp_loss = loss(beta, 0.0)

    @cache
    def profile(curvature):
        result = minimize_scalar(lambda slope: loss(slope, curvature), bounds=BOUNDS,
                                 method='bounded', options={'xatol': 1e-12})
        if not result.success:
            raise ValueError(f'Could not fit slope at curvature {curvature:g}.')
        return result.fun, result.x

    # Profile all admissible curvatures, including the finite offset bound.
    grid = np.linspace(1 / (1 + MAX_OFFSET), 1, 101)
    profile_losses = [profile(c)[0] for c in grid]
    brackets = [(grid[0], grid[1]), (grid[-2], grid[-1])]
    brackets.extend((grid[i - 1], grid[i + 1]) for i in range(1, len(grid) - 1)
                    if profile_losses[i] <= min(profile_losses[i - 1], profile_losses[i + 1]))
    candidates = [grid[0], grid[-1]]
    for bracket in brackets:
        result = minimize_scalar(lambda curvature: profile(curvature)[0], bounds=bracket,
                                 method='bounded', options={'xatol': 1e-12})
        if not result.success:
            raise ValueError(f'Could not refine the Zipf–Mandelbrot profile in {bracket}.')
        candidates.append(result.x)
    curvature = min(candidates, key=lambda c: profile(c)[0])
    zm_loss, slope = profile(curvature)
    bound_reached = curvature == grid[0]

    return {
        'exponential': {'beta': beta, 'log_rmse': math.sqrt(exp_loss)},
        'zipf_mandelbrot': {
            'alpha': float(slope / curvature),
            'offset': MAX_OFFSET if bound_reached else float(1 / curvature - 1),
            'offset_bound_reached': bool(bound_reached),
            'curvature': float(curvature), 'first_rank_slope': float(slope),
            'log_rmse': math.sqrt(zm_loss),
        },
    }


def reference_collection_fits():
    source = COUNTS_PATH.read_bytes()
    roster = json.loads(source)
    reference_bytes = REFERENCE_PATH.read_bytes()
    if sha256(reference_bytes).hexdigest() != roster['reference_sha256']:
        raise ValueError('The reference estimates changed. Review the frozen rank counts.')
    reference = json.loads(reference_bytes)
    fluid = json.loads((RESULTS / 'fluid_branch.json').read_text())
    if fluid['roster_sha256'] != roster['fluid_roster_sha256']:
        raise ValueError('The rank counts refer to a different fluid roster.')
    reference['branches'].append({'label': 'Fluid and continuum mechanics', **fluid})

    groups = {}
    for name, rows in roster['collections'].items():
        estimates = {row['label']: row for row in reference[name]}
        if {row['label'] for row in rows} != estimates.keys() or len(rows) != len(estimates):
            raise ValueError(f'The rank counts do not cover reference group {name}.')
        fits = []
        for row in rows:
            expected = estimates[row['label']]
            model_fits = fit_models(row['counts'])
            if (row['n_equations'] != expected['n_equations'] or not math.isclose(
                    model_fits['exponential']['beta'], expected['beta'], rel_tol=1e-8, abs_tol=1e-10)):
                raise ValueError(f"Rank counts do not reproduce the reference fit for {row['label']}.")
            fits.append({**row, **model_fits})
        groups[name] = sorted(fits, key=lambda r: r['exponential']['beta'])
    return {'rank_counts_sha256': sha256(source).hexdigest(),
            'zipf_mandelbrot_max_offset': MAX_OFFSET, 'collections': groups}


def univariate_distribution_fit():
    records = scatter_records('leemis')
    counts = sorted(rank_counts([record_as_entry(record) for record in records]).values(),
                    reverse=True)
    return {'label': 'Univariate distributions', 'n_equations': len(records), 'counts': counts,
            'catalogue_sha256': sha256((CATALOG_DIR / 'leemis.json').read_bytes()).hexdigest(),
            **fit_models(counts)}


def plot_fits(groups, mathematical, output):
    branches = groups['branches']
    rows = [branches[:4], branches[4:],
            groups['single_branch_collections'], [*groups['mixed_branch_collections'], mathematical]]
    fig = plt.figure(figsize=(7.6, 9.4))
    # Each panel spans two grid columns, so rows with three panels can be centred.
    layout = fig.add_gridspec(len(rows), 8, left=0.105, right=0.985, bottom=0.075, top=0.925,
                             wspace=0.35, hspace=0.60)
    first_axis = None
    for i, collections in enumerate(rows):
        left = 4 - len(collections)
        for column, collection in enumerate(collections):
            start = left + 2 * column
            ax = fig.add_subplot(layout[i, start:start + 2], sharey=first_axis)
            plot_collection(ax, collection)
            ax.tick_params(axis='y', labelleft=(column == 0))
            if first_axis is None:
                first_axis = ax
    handles, labels = first_axis.get_legend_handles_labels()
    order = [2, 0, 1]
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc='upper center',
               bbox_to_anchor=(0.5, 0.995), ncols=3, frameon=False, fontsize=10.5)
    fig.supxlabel('Operator rank', y=0.02, fontsize=11)
    fig.supylabel('Operator count', x=0.018, fontsize=11)
    fig.savefig(output, metadata={'CreationDate': None, 'ModDate': None})
    plt.close(fig)


def plot_collection(ax, row):
    counts = np.array(row['counts'])
    offsets = np.arange(len(counts))
    zm = row['zipf_mandelbrot']
    exp = np.exp(log_probabilities(offsets, row['exponential']['beta'], 0.0)) * counts.sum()
    fitted = np.exp(log_probabilities(offsets, zm['first_rank_slope'], zm['curvature'])) * counts.sum()
    ax.plot(offsets + 1, exp, color='#245b90', lw=1.6, label='Exponential')
    ax.plot(offsets + 1, fitted, color='#d06b29', lw=1.4, ls='--', label='Zipf–Mandelbrot')
    ax.scatter(offsets + 1, counts, s=11, color='#242424', zorder=3, label='Observed counts')
    label = row['label'].replace('one of 16 variants', 'reduced')
    ax.set_title(fill(label, 22), fontsize=10.4)
    ax.set_yscale('log')
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=6))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xlim(0.4, len(counts) + 0.6)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    ax.grid(axis='y', color='#e5e5e5', linewidth=0.65)
    ax.spines[['top', 'right']].set_visible(False)
    ax.tick_params(labelsize=9)


def main():
    require_checkout()
    result = reference_collection_fits()
    groups = result['collections']
    mathematical = univariate_distribution_fit()
    result['mathematical_comparison'] = mathematical
    plot_fits(groups, mathematical, FIGURES / 'rank_laws_comparison.pdf')
    (RESULTS / 'rank_law_comparison.json').write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f"Fit both rank laws to {sum(map(len, groups.values()))} physics series and the univariate distributions.")


if __name__ == '__main__':
    main()
