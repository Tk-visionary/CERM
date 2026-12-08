"""Generate/check the documented top-level API inventory from live Python objects.

Descriptions are curated here. Unknown symbols or members require an explicit
description, not just automatic signature regeneration. Inherited sklearn
metadata-routing helpers are version-dependent and described separately.
"""
from __future__ import annotations

import argparse
import inspect
from pathlib import Path
import sys
import textwrap

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import cerm  # noqa: E402

SYMBOLS = {
    "load_portable": "Load a versioned data-only structured inference model.",
    "__version__": "Installed package version.",
    "show_versions": "Report Python and dependency versions.",
    "CERMRegressor": "Default structured regression, generalized loss and multi-output estimator.",
    "CERMClassifier": "Default structured binary, multiclass and multilabel classifier.",
    "CERMStructuredRegressor": "Compatibility name for the structured regression API.",
    "CERMAdaptiveClassifier": "Compatibility name for the structured classification API.",
}

METHODS = {
    "export": "Write a versioned data-only inference file atomically.",
    "fit": "Fit representation and coefficients; optional weights and regression known terms.",
    "predict": "Return task predictions; regression accepts new known terms.",
    "predict_proba": "Return class probabilities or per-label positive probabilities.",
    "decision_function": "Return raw multiclass scores or binary/multilabel log odds.",
    "calibrate_distribution": "Fit shared scalar/vector residual strata and optional weighted split-conformal scores.",
    "predict_residual_cdf": "Return signed residual CDF on the fitted or specified grid.",
    "predict_survival": "Return signed residual survival, not censored survival.",
    "predict_distribution": "Return marginal response-scale predictive CDFs.",
    "predict_quantiles": "Return empirical conditional response quantiles.",
    "predict_interval": "Return marginal or simultaneous prediction bounds, with optional query density ratios.",
    "get_params": "Return cloneable constructor configuration.",
    "set_params": "Update constructor configuration; refit before prediction.",
    "score": "Evaluate task score; see the API reference.",
    "get_metadata_routing": "Return sklearn metadata-routing configuration.",
}
OVERRIDES = {}
STANDARD = {"get_params", "set_params", "score", "get_metadata_routing"}


def fail(message):
    raise ValueError(message)


def signature(obj):
    # Annotations are deliberately not snapshotted: their repr varies across
    # Python versions. Parameter order, names, kinds and default repr are checked.
    sig = inspect.signature(obj)
    params = [p.replace(annotation=inspect.Parameter.empty)
              for p in sig.parameters.values() if p.name not in ("self", "cls")]
    return str(sig.replace(parameters=params, return_annotation=inspect.Signature.empty))


def members(cls):
    for name in dir(cls):
        if name.startswith("_") or (name.startswith("set_") and name.endswith("_request")):
            continue
        owner = next((base for base in cls.__mro__ if name in vars(base)), None)
        if owner is None:
            continue
        if not owner.__module__.startswith("cerm") and name not in STANDARD:
            continue
        raw = inspect.getattr_static(cls, name)
        if isinstance(raw, property):
            yield name, None, "property"
        elif callable(getattr(cls, name, None)):
            kind = ("classmethod" if isinstance(raw, classmethod) else
                    "staticmethod" if isinstance(raw, staticmethod) else "method")
            yield name, signature(getattr(cls, name)), kind


def render():
    actual = set(cerm.__all__)
    if actual != set(SYMBOLS) or len(actual) != len(cerm.__all__):
        fail(f"export descriptions mismatch: missing={sorted(actual-set(SYMBOLS))}, stale={sorted(set(SYMBOLS)-actual)}")
    lines = [
        "# Public API contract inventory", "",
        "This inventory covers the primary names exported from `cerm.__all__`, all",
        "CERM-defined public callable methods and properties on exported classes,",
        "and the common inherited sklearn estimator methods. Signatures omit",
        "type annotations; constructors of exported non-exception classes are",
        "also recorded. Historical explicit imports are described in the [legacy guide](legacy.md).",
        "Member kinds, parameter order, names, kinds and defaults are checked.",
        "Fitted instance attributes, return shapes and statistical",
        "conditions are described in the [API reference](api_reference.md),",
        "[task support](tasks.md), and [architecture](architecture.md).",
        "The inventory does not promise support for arbitrary combinations.",
        "",
        "The inherited sklearn `set_fit_request`, `set_score_request` and",
        "`set_predict_request` helpers are available where generated by the",
        "installed sklearn version and configured metadata routing. Their",
        "version-dependent signatures are not frozen here. Other inherited",
        "Python/exception machinery is outside CERM's contract.",
        "",
        "Run `python scripts/check_api_contract.py` to check the committed",
        "inventory, or `python scripts/check_api_contract.py --write` after",
        "an intentional API change. Descriptions are curated, not inferred",
        "from names; regeneration requires review. This is structural",
        "documentation validation, not automated proof of prose semantics.", "",
    ]
    count = 0
    used = set()
    for name in cerm.__all__:
        obj = getattr(cerm, name)
        lines += [f"## `{name}`", "", SYMBOLS[name], ""]
        if inspect.isclass(obj) and not issubclass(obj, BaseException):
            constructor = name + signature(obj)
            if len(constructor) > 110:
                lines += ["Constructor:", "", "```text",
                          *textwrap.wrap(constructor, width=100, subsequent_indent="    ",
                                         break_long_words=False, break_on_hyphens=False),
                          "```", ""]
            else:
                lines += [f"Constructor: `{constructor}`", ""]
            found = list(members(obj))
            if found:
                lines += ["| Member | Kind | Contract |", "|---|---|---|"]
            for method, sig, kind in found:
                desc = OVERRIDES.get((name, method), METHODS.get(method))
                if not desc:
                    fail(f"missing description: {name}.{method}")
                used.add((name, method))
                member = method + (sig or "")
                lines.append(f"| `{member.replace('|', '&#124;')}` | {kind} | {desc} |")
                count += 1
            if found:
                lines.append("")
        elif inspect.isfunction(obj):
            lines += [f"Signature: `{name}{signature(obj)}`", ""]
    if set(OVERRIDES)-used:
        fail(f"stale member overrides: {sorted(set(OVERRIDES)-used)}")
    return "\n".join(lines), count


def check(write=False):
    path = ROOT / "docs" / "public_api_contract.md"
    document, count = render()
    if write:
        path.write_text(document, encoding="utf-8")
    elif not path.is_file() or path.read_text(encoding="utf-8") != document:
        fail("public API contract differs from live exports/signatures; review and regenerate")
    print(f"public API contract: {len(SYMBOLS)} exported names, {count} methods/properties")
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    try:
        check(parser.parse_args().write)
    except ValueError as exc:
        raise SystemExit(f"public API contract check failed: {exc}") from exc
