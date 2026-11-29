# Reproduce the analyses

Run these commands from the repository root with Python 3.12 on Linux.

## Set up the environment

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install --no-deps -e .
.venv/bin/python -m pip check
```

The installed commands use the catalogues in this checkout. Formula records and saved results stay in the repository.
The [data guide](../data/README.md) describes the catalogue files, record format and correction log.

## View the formula catalogue locally

```bash
.venv/bin/physics-priors-catalog --serve --port 8766
```

Then open [the local formula catalogue](http://127.0.0.1:8766/).

## Build the catalogs

The checked-in catalogs are the inputs for the analyses below. To rebuild them, prepare the released CSV fixtures using the [development guide](development.md) and run the builders in this order.

```bash
.venv/bin/physics-priors-catalog --seed
.venv/bin/python scripts/catalog/build_feynman_lectures_catalog.py --inputs /path/to/lecture-extraction
.venv/bin/python scripts/catalog/build_fr_catalog.py
.venv/bin/python scripts/catalog/build_leemis_catalog.py
.venv/bin/physics-priors-catalog --refresh-expression-beta
```

The Lectures builder needs the archived `rows_I.json`, `rows_II.json`, and `rows_III.json` extractions. It looks in `.scratch/feynman_v1/` when `--inputs` is omitted. The three extraction files are local, and the existing catalogs are sufficient to reproduce the analyses from a fresh checkout.

The astrophysics catalogue builds from the [checked-in formula table and sources](../data/astrophysics/README.md).

```bash
.venv/bin/python -m physics_priors.catalog_tools.build_astrophysics_catalog
```

The fluid additions catalogue builds from the [fluid roster](../data/fluid_branch.csv).

```bash
.venv/bin/python -m physics_priors.catalog_tools.build_fluid_catalog
.venv/bin/python -m physics_priors.catalog_tools.build_fluid_catalog --check
```

## Fit and plot the decay rates

The full analysis regenerates saved results and write-up figures. Use a separate checkout if you want to keep the saved files for comparison.

```bash
.venv/bin/physics-priors-fit
```

This fits the exponential decay rates by log least squares and uses 10,000 whole-equation bootstrap replicates for the individual intervals. The summary's `units` block includes the results and intervals for the constant-convention checks. It compares the original formulas with the operator counts after setting `c = ħ = 1` in the Feynman benchmark and Wikipedia and `M = 1` in Encyclopaedia Inflationaris.

To redraw plots from the saved summary or run the separate interval-calibration check, use these commands.

```bash
.venv/bin/physics-priors-fit --corpus-plot-only --branch-plot-only
.venv/bin/physics-priors-calibrate
```

The saved decay-rate figures and data under `results/exponential_fit/` use the Codex labels. Within each bootstrap replicate, a formula receives one resampling count shared across all of its branches.

The manuscript's main branch figure includes a merged fluid sample of 90 expressions. The [fluid roster](../data/fluid_branch.csv) gives the catalogue IDs for the Feynman and Wikipedia expressions, plus the transcriptions, sources, and variable and constant classifications for the 25 additions. Refit this branch alone with `physics-priors-fit --fluid-branch-only`. The command updates the [fluid decay-rate estimate](../results/exponential_fit/fluid_branch.json) and redraws the figure using the [saved comparison estimates](../results/exponential_fit/branch_plot_reference.json).

To fit both rank laws for Appendix B, run the comparison on the [operator counts behind the main decay-rate figure](../results/exponential_fit/figure2_rank_counts.json).

```bash
.venv/bin/python -m physics_priors.analysis.rank_law_comparison
```

This regenerates the [fit parameters and log errors](../results/exponential_fit/rank_law_comparison.json) and the combined appendix figure. The Zipf–Mandelbrot fit caps the rank shift at 10⁶ to report finite parameters for curves near the exponential limit.

## Reproduce the SBI intervals

Use a separate Python 3.12 environment for the simulation-based inference comparison in Section 3.2.1.

```bash
python3.12 -m venv .venv-sbi
.venv-sbi/bin/python -m pip install 'torch==2.14.0' --index-url https://download.pytorch.org/whl/cpu
.venv-sbi/bin/python -m pip install -r requirements-sbi.txt -e .
.venv-sbi/bin/python -m pip check
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv-sbi/bin/physics-priors-sbi-intervals --workers 4
```

The command uses 100 Feynman benchmark expressions, the 41 released Wikipedia expressions, and 70 inflationary potentials. It fixes the number of operator occurrences in each simulation to the corresponding observed total, generates 10,000 rank curves per collection, and learns a posterior over `beta` from the rank-curve summaries. The summaries use ten features from three curve fits and the number of nonzero ranks, as in the authors' released code. The default prior is uniform on `[0.1, 1]`. The 95% credible intervals are the 2.5th and 97.5th posterior percentiles. [Published SBI procedure](https://arxiv.org/html/2408.11065#S4.SS1) · [Reference implementation](https://github.com/andrei-const/physics-formulae-patterns/blob/2aa199b5a1d210dacd122f97c3e8086d3e54f752/ili_zipf.py)

Each run writes a summary and a posterior density grid for each collection to `results/sbi/run/`. Use `--collection` to select one or more collections and `--output` to choose a new directory. Changing `--beta-min` or `--beta-max` changes the prior and regenerates the training simulations. The resulting posterior intervals describe uncertainty under the simulator and the chosen prior.

## Compare the random six folds with the retrospective discovery holdout

Both evaluations use the same roster of 1,090 equations, the same branch labels and the same Katz scorer. In random six-fold cross-validation, each equation appears in one test fold across all its labels. Each fit uses every equation in the other five folds. In the retrospective holdout, a review of physical dependencies leaves 510 training equations and 182 test equations. The public catalogue’s training, test and exclusion tags refer to this second design. [Formula roster](../data/priors/seven_branch_folds.json) · [Random folds](../data/priors/random_sixfold.json) · [Discovery assignments and exclusion reasons](../data/catalog/prior_split.json)

To regenerate the paired grid and the fourteen tables in Appendix D from the saved whole-tree log probabilities, run

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m physics_priors.analysis.prior_design_comparison
```

The command verifies the archived scores and assignments and writes `comparison_grid.csv`, `summary.json` and `prior_grid_tables.tex` under `.scratch/prior-design-comparison/`. At each of 90 weight–share combinations per context length, the CSV gives the equation-weighted ratio and number of improving branches for each design. The tables round ratios to two decimal places. For an equation with multiple labels, its contribution to the overall result is the mean of its label-specific log ratios. [Full-precision grid](../results/prior_scoring/design_comparison/comparison_grid.csv) · [Appendix tables](../writeup/generated/prior_grid_tables.tex)

To refit the random baseline from the frozen split, run

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m physics_priors.analysis.random_sixfold fit --workers 4
```

The default output is `.scratch/random-sixfold/`. Rerunning the command verifies completed context-length checkpoints and resumes outstanding fits. The final `scores.csv.gz` contains one row per held-out equation, label and context length. The receipt records the score archive and protocol hashes. [Random six-fold scores](../results/prior_scoring/random_sixfold/scores.csv.gz) · [Fit protocol and software versions](../results/prior_scoring/random_sixfold/protocol.json) · [Fixed-holdout scores](../results/prior_scoring/fixed_holdout/scores.csv.gz)

To inspect the fixed holdout separately, run `OPENBLAS_NUM_THREADS=1 .venv/bin/python -m physics_priors.analysis.discovery_holdout`. This writes the seven individual branch ratios for each setting in `.scratch/discovery-holdout-tables/grid.csv`.

### Earlier six-fold comparison

The six-fold grid was used for model development. The archived fold assignments are in the [formula roster](../data/priors/seven_branch_folds.json). Run `physics-priors-compare-seven-branches --numeric-leaves --ablation --workers 4` to reproduce the [earlier six-fold grid](../results/prior_scoring/expanded_fluid_numeric_grid.csv).

## Reproduce the earlier Feynman-only comparison

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/physics-priors-compare
```

The [frozen expression-level labels for this analysis](../data/priors/feynman_multilabel_labels.json) cover all 1,016 benchmark and lecture expressions. The main comparison uses all applicable Codex labels for a fixed evaluation subset of 943 expressions. As a sensitivity check, the scorer also repeats the comparison using only the primary Codex label for each formula in that subset. The [frozen fold plan](../data/priors/feynman_multilabel_folds.json) gives six outer folds and three inner folds for each outer training set. Related formulas and all labels of each formula stay together. Before each fit, the scorer removes training expressions with the same model encoding as an expression in the corresponding evaluation set.

The pooled prior uses each training formula once. Each branch adjustment uses the subset carrying its label, with a fixed 25% geometric mixture. The scorer averages the log probability ratios across applicable branches within each formula. It then averages those formula-level log ratios and exponentiates the overall mean. It also reports the alternative that averages the branch probabilities before taking the log.

The command writes `scores.csv` and `summary.json` to `results/prior_scoring/run/` by default. The CSV contains one row per held-out formula and applicable label in each scheme. Use `--output` to choose a new output directory. The [saved summary](../results/prior_scoring/summary.json) reports 1.34 for the main multilabel comparison and 1.41 for the probability mixture.

The comparison uses the Katz back-off and Good–Turing implementation from [Bartlett and Desmond's Katz repository, pinned revision](https://github.com/DeaglanBartlett/katz/tree/71544a6feafb3162713fcd67a95c24d6616eeb85). The required modules and their [MIT license](../src/physics_priors/priors/_katz/LICENSE) are included with the package. The summaries record known upstream numerical warnings encountered while building the tables. The scorer checks the resulting tables for finite probabilities, valid support and normalization.
