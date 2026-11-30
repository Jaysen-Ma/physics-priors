<div align="center">
<h1>Branch-Dependent Priors for Symbolic Regression in Physics</h1>

<a href="writeup/main.pdf"><img src="https://img.shields.io/badge/Paper-Version%201-red" alt="Version 1 paper (PDF)"></a>
<a href="https://jaysen-ma.github.io/physics-priors/data/catalog/index.html"><img src="https://img.shields.io/badge/Formula-catalogue-blue" alt="Formula catalogue"></a>

</div>

## Overview

Bayesian symbolic regression uses a prior to express which equation forms are plausible before considering the data, and such a prior can be learned from a curated collection of scientific equations. [Guimerà et al. (2020)](https://doi.org/10.1126/sciadv.aav6971) · [Bartlett et al. (2023)](https://doi.org/10.1145/3583133.3596327)

In physics, ranked operator frequencies have been found to decline more slowly in a collection of inflationary potentials than in broader physics collections. This raises the question of whether physics equations have different statistical signatures across domains, which might explain the difference in decay rates. [Constantin et al. (2026)](https://doi.org/10.1098/rsta.2025.0091)

We revisit the gap using direct log least squares, a computationally simpler approach than training a simulation-based estimator. The gap persists after changes to constant conventions. To analyse a larger collection of expressions, we expand the Feynman collection to 1,016 expressions. We also build a corpus of 37 expressions for proposed $f(R)$ modified-gravity models and include 76 formulas from Wikipedia’s list of scientific equations named after people and 70 potentials from *Encyclopaedia Inflationaris*.

We created a public formula catalogue for searching expressions, tracing their sources, inspecting expression trees and operator counts, and exploring plots of decay rate against complexity. [Formula catalogue](https://jaysen-ma.github.io/physics-priors/data/catalog/index.html)

We estimate exponential decay rates and nominal 95% bootstrap intervals for the collections and branches. The $f(R)$ collection has a fitted rate close to that of the inflationary potentials, and the cause of the gap remains open. The Feynman estimates suggest that the decay rate varies across branches of physics.

![Fitted exponential decay rates for seven physics branches and the single-concept and mixed-branch collections, with individual bootstrap intervals](writeup/figures/beta_by_branch.png)

*The bars show nominal 95% bootstrap intervals for individual fits. The seven branches include astrophysics and cosmology and the combined fluid and continuum mechanics collection.*

Variation in operator use motivates asking whether adapting a symbolic regression prior to a specific branch gives more probability to the functional forms of equations from that branch. We use Codex to assign labels from each Feynman expression and its source context. Of the 1,016 expressions, 967 have a label in at least one of the six Feynman branches and 179 have multiple labels. [Branch labels](data/catalog/feynman_branches.json)

We compare a pooled Katz prior with a branch-dependent prior trained on the same equations. At the setting that maximises the geometric mean of the two evaluation ratios, the branch-dependent prior assigns **2.63 times** as much probability to the held-out forms in random six-fold cross-validation and **1.50 times** as much on the retrospective holdout of 182 equations, on a geometric-average basis across equations. All seven branches improve at this setting. Across the 1,260 combinations of context length, training weight and mixture share, the overall ratio exceeds one in **100%** of settings in cross-validation and **94.8%** on the holdout. [Full comparison across context lengths, training weights and mixture shares](results/prior_scoring/design_comparison/comparison_grid.csv)

![Branch-dependent versus pooled prior probability by branch in both evaluations, and the percentage of grid settings that favour branch adaptation](writeup/figures/prior_comparison.png)

*The left panel compares the two evaluations at the best shared setting. The right panel shows how often the gain persists across the full grid.* [Vector figure](writeup/figures/prior_comparison.pdf)

## Explore and reproduce

The reproduction guide covers rebuilding the catalogues, generating the decay-rate figures and repeating the prior comparison. The development guide covers tests and continuous integration. [Reproduction guide](docs/reproduction.md) · [Development guide](docs/development.md) · [TeX source](writeup/main.tex)

## Acknowledgements

- **The Feynman Lectures on Physics**, Vol. I–III, R. P. Feynman, R. B. Leighton and M. Sands, New Millennium Edition, © California Institute of Technology, [feynmanlectures.caltech.edu](https://www.feynmanlectures.caltech.edu/). Extracted expressions record their source equation, volume, chapter and section.
- **AI Feynman benchmark**: S.-M. Udrescu and M. Tegmark, *AI Feynman: a physics-inspired method for symbolic regression*, Science Advances 6, eaay2631 (2020), as distributed with [arXiv:2408.11065](https://arxiv.org/abs/2408.11065).
- **Wikipedia**, [List of scientific equations named after people](https://en.wikipedia.org/wiki/List_of_scientific_equations_named_after_people) (CC BY-SA 4.0); each expression links to its article.
- **Encyclopaedia Inflationaris**: J. Martin, C. Ringeval and V. Vennin, Phys. Dark Univ. 5–6, 75 (2014), [arXiv:1303.3787](https://arxiv.org/abs/1303.3787).
- **Leemis**: L. M. Leemis and J. T. McQueston, *Univariate distribution relationships*, The American Statistician 62, 45 (2008); [chart](https://www.math.wm.edu/~leemis/chart/UDR/UDR.html).
- **f(R)**: T. P. Sotiriou and V. Faraoni, *f(R) theories of gravity*, Rev. Mod. Phys. 82, 451 (2010), [arXiv:0805.1726](https://arxiv.org/abs/0805.1726), and papers cited per expression in the catalogue.
