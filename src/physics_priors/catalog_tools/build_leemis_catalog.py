#!/usr/bin/env python3
"""Build ``data/catalog/leemis.json`` from ``leemis_appendix.py``.

Run: .venv/bin/python -m physics_priors.catalog_tools.build_leemis_catalog
"""
from __future__ import annotations

import json
import sys
from dataclasses import asdict

from physics_priors import metalaw as M
from physics_priors.catalog import CATALOG_DIR, FormulaRecord, attach_counts, apply_constants
from physics_priors.leemis_appendix import LAWS, LeemisLaw
from physics_priors.paths import require_checkout

SOURCE_PDF = (
    "https://www.stat.rice.edu/~dobelman/courses/texts/"
    "leemis.distributions.2008amstat.pdf"
)
CHART_URL = "https://www.math.wm.edu/~leemis/chart/UDR/UDR.html"
CITATION = (
    "Leemis, L. M., & McQueston, J. T. (2008). Univariate distribution "
    "relationships. The American Statistician, 62(1), 45–53."
)

# The appendix occupies PDF pages 5–8 (journal pp. 49–52).
_APPENDIX_PAGE = {
    "benford": 5,
    "bernoulli": 5,
    "beta_binomial": 5,
    "beta_pascal": 5,
    "binomial": 5,
    "discrete_uniform": 5,
    "discrete_weibull": 5,
    "gamma_poisson": 5,
    "geometric": 5,
    "hypergeometric": 5,
    "logarithm": 6,
    "negative_hypergeometric": 6,
    "pascal": 6,
    "poisson": 6,
    "polya": 6,
    "power_series": 6,
    "rectangular": 6,
    "zeta_discrete": 6,
    "zipf": 6,
    "arcsin": 6,
    "arctangent": 6,
    "beta": 6,
    "cauchy": 6,
    "chi": 6,
    "chi_square": 6,
    "doubly_noncentral_f": 6,
    "doubly_noncentral_t": 6,
    "erlang": 6,
    "error": 6,
    "exponential": 6,
    "exponential_power": 6,
    "extreme_value": 6,
    "f": 6,
    "gamma": 6,
    "gamma_normal": 7,
    "generalized_gamma": 7,
    "generalized_pareto": 7,
    "gompertz": 7,
    "hyperbolic_secant": 7,
    "hyperexponential": 7,
    "hypoexponential": 7,
    "idb": 7,
    "inverse_gaussian": 7,
    "inverted_beta": 7,
    "inverted_gamma": 7,
    "kolmogorov_smirnov": 7,
    "laplace": 7,
    "log_gamma": 7,
    "log_logistic": 7,
    "lognormal": 7,
    "logistic": 7,
    "logistic_exponential": 7,
    "lomax": 7,
    "makeham": 7,
    "minimax": 7,
    "muth": 7,
    "noncentral_beta": 7,
    "noncentral_chi_square": 7,
    "noncentral_f": 7,
    "noncentral_t": 7,
    "normal": 8,
    "pareto": 8,
    "power": 8,
    "rayleigh": 8,
    "standard_cauchy": 8,
    "standard_normal": 8,
    "standard_power": 8,
    "standard_triangular": 8,
    "standard_uniform": 8,
    "student_t": 8,
    "triangular": 8,
    "tsp": 8,
    "uniform": 8,
    "von_mises": 8,
    "wald": 8,
    "weibull": 8,
}

# Random variable plus free parameters are nullary variables. pi and e stay
# constants (apply_constants also forces those two).
RV = "x"
UNIVERSAL = frozenset({"pi", "e"})


def param_names(formula: str) -> list[str]:
    """Symbolic leaves other than the random variable and pi, e."""
    if not formula:
        return []
    names = {
        (key[5:-4] if key.endswith("_sym") else key[5:])
        for key in M.count_operators(formula)
        if key.startswith("name:")
    }
    names -= {RV, *UNIVERSAL}
    return sorted(names)


def validate_parse(formula: str) -> None:
    M.count_operators(formula, variables={RV})


def law_to_record(law: LeemisLaw) -> FormulaRecord:
    rid = f"leemis.{law.slug}"
    formula = law.formula.strip()
    if law.parseable and formula:
        validate_parse(formula)
    elif law.parseable and not formula:
        raise ValueError(f"{law.slug}: parseable but empty formula")

    params = [name for name in param_names(formula) if name not in UNIVERSAL]
    rec = FormulaRecord(
        corpus="leemis",
        original_id=rid,
        id=rid,
        formula=formula,
        original_formula=formula,
        output="f",
        n_variables=0,
        n_numbers=0,
        n_constants=0,
        complexity=0,
        status="extension",
        family=None,
        family_role=None,
        representative=law.consideration == "in",
        in_released=law.consideration == "in",
        source_kind="pdf",
        source_url=f"{SOURCE_PDF}#page={_APPENDIX_PAGE[law.slug]}",
        source_locator=f"Appendix A · {law.name} ({law.kind})",
        notes="; ".join(
            p
            for p in (
                law.notes,
                f"support: {law.support}",
                f"aliases: {', '.join(law.aliases)}" if law.aliases else "",
            )
            if p
        ),
        name=law.name,
        variable_names=[RV, *params],
        constant_names=[],
        operator_counts=None,
        consideration=law.consideration,
    )
    if formula:
        rec = apply_constants(rec)
        rec = attach_counts(rec)
    return rec


def record_to_json(rec: FormulaRecord) -> dict:
    if not rec.formula.strip():
        d = asdict(rec)
        d.pop("operator_counts", None)
        d["tree"] = None
        d["latex"] = ""
        return d
    return rec.to_json()


def main() -> int:
    require_checkout()
    errors: list[str] = []
    records: list[FormulaRecord] = []
    for law in LAWS:
        try:
            records.append(law_to_record(law))
        except Exception as exc:  # noqa: BLE001 — collect all failures
            errors.append(f"{law.slug}: {exc}")

    n_in = sum(1 for r in records if r.consideration == "in" and r.formula)
    out = CATALOG_DIR / "leemis.json"
    payload = {
        "corpus": "leemis",
        "citation": CITATION,
        "source_kind": "pdf",
        "source_url": SOURCE_PDF,
        "board_url": CHART_URL,
        "board_label": "Leemis UDR chart",
        "n_records": len(records),
        "n_parseable": n_in,
        "n_out": sum(1 for r in records if r.consideration == "out"),
        "policies": ["released"],
        "records": [record_to_json(r) for r in records],
    }
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out} ({len(records)} laws, {n_in} in consideration)")
    if errors:
        print("errors:", file=sys.stderr)
        for line in errors:
            print(f"  {line}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
