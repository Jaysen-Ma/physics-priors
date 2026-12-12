# Equation data

This folder holds the formula catalogue and the data used by the analyses. Each corpus file records the formulas and their sources. The analysis selects records from these files according to its own inclusion rules.

## Files

| File | Contents |
|---|---|
| [catalog/feynman.json](catalog/feynman.json) | The 100 released AI Feynman benchmark entries, plus catalog-only variants. |
| [catalog/feynman_lectures_v1.json](catalog/feynman_lectures_v1.json), [v2](catalog/feynman_lectures_v2.json), [v3](catalog/feynman_lectures_v3.json) | Expressions extracted from the three volumes of *The Feynman Lectures on Physics*. Lecture records carry chapter and equation references where available. |
| [catalog/inflation.json](catalog/inflation.json) | Inflaton potentials from *Encyclopaedia Inflationaris*. |
| [catalog/fr.json](catalog/fr.json) | Published modified-gravity functions. The 16 Pérez-Romero–Nesseris variants of the same template share a family ID. |
| [catalog/astrophysics.json](catalog/astrophysics.json) | Source-linked astrophysics and cosmology formulas. See the [catalogue guide](astrophysics/README.md). |
| [fluid_branch.csv](fluid_branch.csv) | The 90-formula fluid and continuum mechanics analysis sample. It references 47 Feynman and 18 Wikipedia records by ID and gives formulas, sources, and assumptions for 25 additions. |
| [catalog/fluid_additions.json](catalog/fluid_additions.json) | The 25 sourced formulas with trees and operator counts. Select **Fluid additions** in the catalogue to browse them or **Fluid and continuum mechanics** to browse the branch across collections. |
| [catalog/wiki.json](catalog/wiki.json) | The released Wikipedia equations and later additions, including 12 quantum-mechanics relations displayed for reference. |
| [catalog/leemis.json](catalog/leemis.json) | Probability densities and mass functions from Leemis and McQueston. Some excluded entries have an empty formula and a note. |
| [catalog/index.html](catalog/index.html) | The browser interface for the formula catalogue. |
| [catalog/expression-beta.json](catalog/expression-beta.json) | Derived decay-rate and complexity values for the catalogue plots. |
| [wiki_branches.json](wiki_branches.json) | Curated branch labels applied when rebuilding the Wikipedia catalogue. |
| [catalog/feynman_branches.json](catalog/feynman_branches.json) | Applicable branch labels for all 1,016 retained Feynman expressions. |
| [priors/formula_roster.json](priors/formula_roster.json) | Frozen formula IDs, expressions, labels and trees for the 1,090-equation prior comparison. |
| [priors/random_sixfold.json](priors/random_sixfold.json) | The six test folds for random cross-validation. |
| [catalog/prior_split.json](catalog/prior_split.json) | Training and test IDs, formula-specific reasons for training exclusions, and the SHA-256 fingerprint of the fitted study protocol. |
| [feynman_lectures_fixes.csv](feynman_lectures_fixes.csv) | Manual corrections applied when the three lecture catalogs are built. |
| [feynman_source_locations.csv](feynman_source_locations.csv) | Caltech paragraph and table anchors, keyed by catalogue ID, plus source locators where the benchmark identifier differs from the lecture reference. |

## Record format

Each corpus JSON file contains collection metadata, `n_records`, and a `records` array. The total includes stored records that some analyses exclude.

| Fields | Meaning |
|---|---|
| `id`, `original_id` | The stable catalog identifier and the identifier supplied by the source or extraction. |
| `formula`, `output` | The working expression in Python-style notation, such as `x**2` for a square. When supplied separately, `output` names the quantity the expression describes. Some records store a full relation in `formula`. |
| `original_formula`, `source_url`, `source_locator`, `notes` | Provenance for checking a record. For released benchmarks, `original_formula` preserves the released string. Replaced lecture records keep their earlier extraction in `fix.previous_formula`. |
| `tree`, `latex`, `complexity`, `n_variables`, `n_numbers`, `n_constants` | Derived values for display and checking. The counts are occurrences in the tree. A repeated variable can contribute several occurrences. |
| `branch`, `family`, `family_role`, `representative` | Optional subject and relationship metadata. A family can contain equivalent forms or related variants. An analysis can use these labels to keep related formulas together. |
| `in_released`, `consideration`, `benchmark_overlap` | Selection metadata. `in_released` records membership in the upstream release where applicable. `consideration: "out"` retains a catalog record but excludes it from the corresponding corpus analysis. `benchmark_overlap` helps avoid double-counting a lecture expression and its benchmark counterpart. |

The **Use in the analyses** field identifies catalogue-only records, including the 12 Wikipedia quantum-mechanics relations and lecture formulas omitted from the expanded Feynman collection. These formulas can still appear under their physics branches.

## Expression-level branch labels

The Feynman catalogue uses `catalog/feynman_branches.json`, joined to the selected benchmark and lecture formulas by `id`. Chapter, section and equation references in the formula records document the source. Each expression has one `branches` array containing all its applicable subjects. Array order carries no meaning. An empty array and an `outside` category identify expressions outside the six subjects. Where available, `classification_notes` describe the physical basis for the assignment.

GPT-6.2 Sol originally assigned one label using the formula, the quantity it describes and its source context. A subsequent review allowed additional memberships. The catalogue consolidates those decisions into a single unranked set per expression and retains the original memberships. The separate `benchmark_variants` list supplies labels for three alternative benchmark formulas displayed in the catalogue.

The branch codes are the analysis identifiers for mechanics (`Mechanics`), electromagnetism (`EM`), waves and optics (`Waves+optics`), thermodynamics and kinetic theory (`Thermo`), quantum mechanics (`QM`), and fluid and continuum mechanics (`Fluid+continuum`).

Astrophysics and cosmology is the seventh branch in the combined catalogue.

## Retrospective discovery study

Select a formula in the catalogue to see its role under **Retrospective discovery study** in the right-hand metadata panel. **Train** marks the 510 equations used by both priors. **Test** marks the 182 held-out equations. **Excluded** marks the 359 formulas with a documented dependency on a test law or an equivalent statement of it. **Withheld** marks the 39 formulas left out of training because the evidence was inconclusive. The details for each exclusion link to the relevant test equations and explain the decision. Formulas outside the 1,090 considered for this study carry no split tag.

Search for `train` or `test` to find the corresponding formulas in the current view. Search for `excluded` to find both kinds of training exclusion, or `withheld` to see only unresolved cases. Each formula has the same assignment under all of its branch labels.

## Lecture corrections

The correction CSV uses one row per lecture record. The columns are `id`, `volume`, `action`, `error_type`, `new_formula`, `add_constants`, and `reason`.

| Action | What the builder does |
|---|---|
| `replace` | Uses `new_formula` and rebuilds the tree and counts. |
| `constants` | Treats the names in `add_constants` as constants. Separate multiple names with semicolons. |
| `reject` | Omits the extraction from the generated catalog. |
| `exclude` | Keeps the record with `consideration: "out"` and records the reason. |

The builder applies these corrections to archived extraction inputs from `.scratch/feynman_v1/` by default or the directory passed to `--inputs` and writes the three lecture JSON files. Those extraction inputs are local. A fresh checkout can use the checked-in catalogs directly. Corrections to the separate AI Feynman benchmark, such as the missing square in `III.9.52`, are recorded in the benchmark's catalog code. [Lecture builder](../src/physics_priors/catalog_tools/build_feynman_lectures_catalog.py), [benchmark catalog code](../src/physics_priors/catalog.py)

The catalog checks verify that formulas parse and their stored trees and counts agree with recomputation. The catalogue displays each record’s source and locator. Links open a specific equation, section or PDF page where the source provides a suitable target. A locator can also describe a benchmark variant or a formula derived from the cited material. See the [reproduction guide](../docs/reproduction.md) for the analysis workflow.

The source review also corrected the grouping or parameters of five inflationary potentials and the decimal logarithm in the Wikipedia Henderson–Hasselbalch equation. The two distribution corrections restore the printed numerator of the IDB density and use a consistent Weibull scale parameter in the prefactor and exponent. [Inflation and Wikipedia builders](../src/physics_priors/catalog.py) · [Distribution transcriptions](../src/physics_priors/leemis_appendix.py)
