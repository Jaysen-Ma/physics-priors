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

## Build the catalogues

The checked-in catalogues are the inputs for the analyses below. To rebuild them, prepare the released CSV fixtures using the [development guide](development.md) and run the builders in this order.

```bash
.venv/bin/physics-priors-catalog --seed
.venv/bin/python -m physics_priors.catalog_tools.build_feynman_lectures_catalog --inputs /path/to/lecture-extraction
.venv/bin/python -m physics_priors.catalog_tools.build_fr_catalog
.venv/bin/python -m physics_priors.catalog_tools.build_leemis_catalog
```

The Lectures builder needs the archived `rows_I.json`, `rows_II.json`, and `rows_III.json` extractions. It looks in `.scratch/feynman_v1/` when `--inputs` is omitted. The three extraction files are local, and the existing catalogues are sufficient to reproduce the analyses from a fresh checkout.

The astrophysics catalogue builds from the [checked-in formula table and sources](../data/astrophysics/README.md).

```bash
.venv/bin/python -m physics_priors.catalog_tools.build_astrophysics_catalog
```

The fluid additions catalogue builds from the [fluid roster](../data/fluid_branch.csv).

```bash
.venv/bin/python -m physics_priors.catalog_tools.build_fluid_catalog
.venv/bin/python -m physics_priors.catalog_tools.build_fluid_catalog --check
```

After rebuilding the source catalogues, refresh the browser’s per-expression statistics.

```bash
.venv/bin/physics-priors-catalog --refresh-expression-beta
```

## Fit and plot the decay rates

The decay-rate command refits the catalogue and Feynman branch summaries, the constant-convention checks and the merged fluid sample. It writes those summaries and the manuscript's generated decay-rate values, then redraws Figure 1 using the saved reference estimates described below. The `constant_convention_gap` section of [the fit summary](../results/exponential_fit/summary.json) reports the paired bootstrap interval from Appendix C.2. Each Feynman resample and each inflation resample is reused before and after substituting constants. Use a separate checkout to compare with the published files.

```bash
.venv/bin/physics-priors-fit
```

This fits the exponential decay rates by log least squares and uses 10,000 whole-equation bootstrap replicates for the individual intervals. The summary's `units` block includes the results and intervals for the constant-convention checks. It compares the original formulas with the operator counts after setting `c = ħ = 1` in the Feynman benchmark and Wikipedia and `M = 1` in Encyclopaedia Inflationaris.

To redraw the paper’s branch and collection figure from the saved estimates, run

```bash
.venv/bin/physics-priors-fit --branch-plot-only
```

Figure 1 combines the [saved reference estimates](../results/exponential_fit/branch_plot_reference.json), including astrophysics and cosmology and the reduced $f(R)$ collection, with the [merged fluid estimate](../results/exponential_fit/fluid_branch.json) and the [univariate distribution fit](../results/exponential_fit/summary.json). Within each replicate of the Feynman branch bootstrap, a formula receives one resampling count shared across all of its branches.

The [90-expression fluid roster](../data/fluid_branch.csv) gives the catalogue IDs for the Feynman and Wikipedia expressions, plus the transcriptions, sources, and variable and constant classifications for the 25 additions. Refit this branch alone and redraw Figure 1 with `physics-priors-fit --fluid-branch-only`.

To fit both rank laws for Appendix B, run the comparison on the [operator counts behind the main decay-rate figure](../results/exponential_fit/decay_rank_counts.json) and the [catalogued univariate distributions](../data/catalog/leemis.json).

```bash
.venv/bin/python -m physics_priors.analysis.rank_law_comparison
```

This regenerates the [fit parameters and log errors](../results/exponential_fit/rank_law_comparison.json) and the combined appendix figure. The Zipf–Mandelbrot fit caps the rank shift at 10⁶ to report finite parameters for curves near the exponential limit.

## Reproduce the SBI intervals

The main analyses and CI use `requirements.txt`, which pins NumPy 2.5.2. The simulation-based inference comparison in Appendix C.1 uses NumPy 2.5.3 and CPU PyTorch. Install the package’s `sbi` extra in a separate Python 3.12 environment to reproduce that comparison.

```bash
python3.12 -m venv .venv-sbi
.venv-sbi/bin/python -m pip install 'torch==2.14.0' --index-url https://download.pytorch.org/whl/cpu
.venv-sbi/bin/python -m pip install -e '.[sbi]'
.venv-sbi/bin/python -m pip check
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv-sbi/bin/physics-priors-sbi-intervals --workers 4
```

The command uses 100 Feynman benchmark expressions, the 41 released Wikipedia expressions, and 70 inflationary potentials. It fixes the number of operator occurrences in each simulation to the corresponding observed total, generates 10,000 rank curves per collection, and learns a posterior over `beta` from the rank-curve summaries. The summaries use ten features from three curve fits and the number of nonzero ranks, as in the authors' released code. The default prior is uniform on `[0.1, 1]`. The 95% credible intervals are the 2.5th and 97.5th posterior percentiles. [Published SBI procedure](https://arxiv.org/html/2408.11065#S4.SS1) · [Reference implementation](https://github.com/andrei-const/physics-formulae-patterns/blob/2aa199b5a1d210dacd122f97c3e8086d3e54f752/ili_zipf.py)

Each run writes a summary and a posterior density grid for each collection to `results/sbi/run/`. Use `--collection` to select one or more collections and `--output` to choose a new directory. Changing `--beta-min` or `--beta-max` changes the prior and regenerates the training simulations. The resulting posterior intervals describe uncertainty under the simulator and the chosen prior. The [matched-data summary](../results/exponential_fit/sbi_matched_comparison.json) records the catalogue checksums, ranked counts and fitted intervals reported in the manuscript.

## Compare the random six folds with the retrospective discovery holdout

Both evaluations use the same roster of 1,090 equations, the same branch labels and the same Katz scorer. In random six-fold cross-validation, each equation appears in one test fold across all its labels. Each fit uses every equation in the other five folds. In the retrospective holdout, a review of physical dependencies leaves 510 training equations and 182 test equations. The public catalogue’s training, test and exclusion tags refer to this second design. [Formula roster](../data/priors/formula_roster.json) · [Random folds](../data/priors/random_sixfold.json) · [Discovery assignments and exclusion reasons](../data/catalog/prior_split.json)

To regenerate the paired grid, the fourteen tables in Appendix E and the prior-comparison figure from the saved whole-tree log probabilities, run

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/physics-priors-compare --figure-dir writeup/figures
```

The command verifies the archived scores and assignments and writes `comparison_grid.csv`, `summary.json` and `prior_grid_tables.tex` under `.scratch/prior-design-comparison/`. The figure is written as both PDF and PNG to the directory selected with `--figure-dir`. At each of 90 weight–share combinations per context length, the CSV gives the equation-weighted ratio and number of improving branches for each design. The summary identifies the shared setting that maximises the geometric mean of the two overall ratios. The tables round ratios to two decimal places. For an equation with multiple labels, its contribution to the overall result is the mean of its label-specific log ratios. [Full-precision grid](../results/prior_scoring/design_comparison/comparison_grid.csv) · [Appendix tables](../writeup/generated/prior_grid_tables.tex)

To refit either design from its published training and test assignments, run

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/physics-priors-refit sixfold --workers 4
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/physics-priors-refit holdout --workers 4
```

The holdout fit trains on the 510 reviewed training IDs and scores the 182 targets under each applicable branch. The six-fold fit uses the other five folds for each test fold. Both commands read the checked-in formula roster, verify its tree encodings and write to a design-specific directory under `.scratch/refits/`. Each context length has a checkpoint. Running the same command again verifies the checkpoints and resumes the fit. Before publishing `scores.csv.gz` in that directory, the command checks every pooled and weighted log probability against the archived score with an absolute tolerance of `1e-12`. The receipt records the largest difference. [Six-fold scores](../results/prior_scoring/random_sixfold/scores.csv.gz) · [Six-fold fit protocol](../results/prior_scoring/random_sixfold/protocol.json) · [Holdout scores](../results/prior_scoring/fixed_holdout/scores.csv.gz)

To inspect the fixed holdout separately, run `OPENBLAS_NUM_THREADS=1 .venv/bin/python -m physics_priors.analysis.discovery_holdout`. This writes the seven individual branch ratios for each setting in `.scratch/discovery-holdout-tables/grid.csv`.

The formula roster contains the IDs, sources, branch labels, formulas and tree encodings used in both evaluations. The source audit corrected six transcripts in this roster. The torque correction changes one encoded tree. Both designs were refit with the original assignments, scorer and settings. The [source-audit refit record](../results/prior_scoring/source_audit_refit.json) connects the updated scores to the corrected inputs and the previous fit. The six test folds are in `data/priors/random_sixfold.json`, and the retrospective assignments are in `data/catalog/prior_split.json`.

The comparison uses the Katz back-off and Good–Turing implementation from [Bartlett and Desmond's Katz repository, pinned revision](https://github.com/DeaglanBartlett/katz/tree/71544a6feafb3162713fcd67a95c24d6616eeb85). The required modules and their [MIT license](../src/physics_priors/priors/_katz/LICENSE) are included with the package.

## Build the manuscript

From the repository root, run

```bash
latexmk -cd -pdf -interaction=nonstopmode -halt-on-error writeup/main.tex
```

This rebuilds [the manuscript PDF](../writeup/main.pdf) with pdfLaTeX and BibTeX. The ICLR 2027 layout and bibliography files are included in [writeup/template](../writeup/template/). A minimal TeX Live installation also needs the template dependencies `eso-pic`, `fancyhdr`, `natbib` and the Times, Helvetica and Courier fonts. [Official ICLR template](https://iclr.cc/Conferences/2027/AuthorGuidelines)
