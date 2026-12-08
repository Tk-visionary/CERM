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
    "__version__": "Installed package version string.",
    "show_versions": "Report Python and dependency versions for bug reports.",
    "CERMClassifier": "Binary/multiclass classifier; see task-specific restrictions.",
    "CERMRegressor": "Default fused residual V2 single-output regressor.",
    "CERMStructuredRegressor": "Alpha structured regression with Stage182 squared-error and reference generalized/multi-output heads.",
    "CERMAdaptiveClassifier": "Alpha structured binary, multiclass and multilabel classification.",
    "CERMAdaptiveRegressor": "Alpha adaptive perturbation regression for finite dense numeric inputs.",
    "CERMFusedRegressor": "Explicit compatibility name for fused residual V2.",
    "CERMRidgeRegressor": "Historical finite-state Ridge regression family.",
    "CERMGeneralizedRegressor": "Loss-specific regression on a finite-state representation; joblib only.",
    "CERMMultiLabelClassifier": "Multilabel indicator classifier; independent or shared heads.",
    "CERMMultiOutputRegressor": "Continuous multi-output regression; independent, shared or experimental shared-subspace.",
    "CERMSearchCV": "Classifier-only CV search with optional heuristic cache prefilter.",
    "ResolvedCERMParams": "Concrete resolved classifier settings and active reductions.",
    "get_tunable_params": "Return recommended estimator-specific predictive HPO controls.",
    "get_search_params": "Return exposed search-family controls.",
    "get_resource_params": "Return exposed resource and execution controls.",
    "get_convenience_params": "Return compatibility-oriented human-readable controls.",
    "SearchDiagnostics": "Candidate, proxy, full-CV and timing diagnostics.",
    "CERMConfig": "Classifier configuration record, including typed adapter settings.",
    "TypedAdapterConfig": "Configuration record for typed categorical/missing/embedding adaptation.",
    "SemanticProgram": "Binary classifier semantic reference program.",
    "RegressionSemanticProgram": "Historical Ridge semantic predictor.",
    "CompiledRegressionProgram": "Platform-specific historical Ridge native predictor.",
    "PortableRegressionAdapter": "Portable historical regression input transformation.",
    "PortableRegressionProgram": "Historical Ridge JSON/NPZ inference program.",
    "PortableFusedRegressionProgram": "Fused V2 portable mean and residual-survival inference.",
    "CompiledFusedRegressionProgram": "Fused V2 local native mean predictor; no compiled-package save/load.",
    "ProgramBundle": "Semantic classification bundle for multiple output heads.",
    "CompiledProgramBundle": "Compiled multi-head classification bundle.",
    "ConstantBinaryProgram": "Constant-probability binary head, including constant multilabel outputs.",
    "OptimizedProgram": "Optimized binary prediction graph and adapter.",
    "CompiledProgram": "Native binary classifier program and adapter.",
    "FitDiagnostics": "Fitted classifier structure, resource, calibration and timing record.",
    "CERMModelSummary": "Compact estimator inspection record.",
    "CERMModelInspection": "Summary and feature, interaction and structure tables.",
    "model_summary": "Return a compact inspection summary for a fitted estimator.",
    "inspect_model": "Return summary plus available structure tables.",
    "feature_table": "Describe selected adapted features, not feature importance.",
    "interaction_table": "Describe selected pair, fine-pair and block terms when available.",
    "structure_table": "Combine selected main and interaction terms when available.",
    "CalibrationResult": "Calibration acceptance, parameters and validation diagnostics.",
    "NewtonHistogramCache": "Reusable finite-state gradient/Hessian histograms for ranking.",
    "FitResourcePlan": "Structural resource estimates, not measured peak RSS.",
    "CERMValidationError": "Base CERM validation error (ValueError).",
    "CERMDataSchemaError": "CERM input-schema validation error.",
    "CERMParameterError": "CERM parameter validation error.",
    "CERMAliasConflictError": "Specialized alias conflict error; some fit paths raise ValueError instead.",
    "CERMResourceWarning": "Warning for exceeded configured resource estimates.",
    "CERMResourceLimitError": "RuntimeError for rejected resource plans.",
    "verify_export": "Check supported manifest structure and artifact integrity, not publisher trust.",
    "PortableTypedAdapter": "Portable classifier input transformation for supported schemas.",
    "SharedFiniteStateProgram": "Shared classification representation and output-head semantic program.",
    "CompiledSharedFiniteStateProgram": "Native shared classification predictor with package persistence.",
}

METHODS = {
    "fit": "Learn fitted state from X and y; weights/options are task-specific.",
    "predict": "Predict labels or continuous outputs according to the fitted task.",
    "predict_proba": "Return class or per-label probabilities according to the task.",
    "decision_function": "Return logits/scores for classification or mean predictions for regression.",
    "predict_survival": "Return residual survival at fitted thresholds; not censored time-to-event survival.",
    "get_params": "Return the cloneable constructor configuration.",
    "set_params": "Update constructor configuration; refit before relying on predictions.",
    "score": "Evaluate the sklearn estimator score (classification accuracy or regression R2).",
    "get_metadata_routing": "Return sklearn metadata routing configuration.",
    "get_feature_names_out": "Return adapted feature names where supported.",
    "get_user_params": "Return compact compatibility parameter view.",
    "explain_params": "Return parameter meanings and effective values.",
    "parameter_summary": "Return a human-readable parameter summary.",
    "resolve_params": "Resolve classifier presets/aliases without fitting.",
    "from_config": "Construct a classifier from a CERMConfig.",
    "to_config": "Return a classifier configuration record.",
    "estimate_fit_resources": "Estimate structural fit work before fitting; not a peak-RSS measurement.",
    "build_newton_cache": "Build finite-state gradient/Hessian statistics for repeated ranking.",
    "clear_training_cache": "Remove retained training cache from the fitted estimator.",
    "save": "Persist the object in its supported format; load only trusted artifacts.",
    "load": "Load the corresponding saved/exported artifact; trust and compatibility still required.",
    "export": "Write the supported versioned program or adapter representation.",
    "optimize": "Return a prediction-program representation for the requested target.",
    "compile": "Build a native predictor through the supported compile path.",
    "compile_native": "Compile a fitted prediction program for the local platform.",
    "autotune": "Benchmark supported lowering choices on calibration rows and return a native predictor.",
    "decision_function_from_prepared": "Compute scores on already adapted/prepared matrix; bypass raw-input adaptation.",
    "positive_probability_from_prepared": "Compute binary positive probability on prepared matrix.",
    "transform": "Apply the fitted portable adapter to raw inputs.",
    "transform_columns": "Apply the portable adapter to column-oriented input.",
    "to_dict": "Convert diagnostic or configuration record to a dictionary.",
    "gain": "Compute regularized Newton gain from histogram statistics.",
    "rank_pairs": "Rank pairs using cached statistics and regularization.",
    "sweep_pair_rankings": "Reuse the cache over several regularization values.",
    "model_bytes_estimate": "Estimated fitted model bytes; not process RSS.",
    "model_bytes_estimate_": "Estimated fitted model bytes; not process RSS.",
    "nbytes": "Estimated/stored array bytes.",
    "input_columns": "Fitted input-column schema.",
    "selected_kind": "Selected fused branch: mean-only, fused or raw-fused.",
    "artifact_bytes": "Native artifact byte count.",
    "compile_seconds": "Recorded native compilation time.",
    "source_bytes": "Generated native source byte count.",
}

OVERRIDES = {
    ("CERMMultiLabelClassifier", "score"): "Return subset accuracy over complete multilabel predictions.",
    ("CERMMultiOutputRegressor", "score"): "Return sklearn multi-output R2 (uniform output averaging).",
    ("CERMRegressor", "predict_survival"): "Return residual survival; mean-only output has no fitted distribution.",
    ("CERMFusedRegressor", "predict_survival"): "Return residual survival; mean-only output has no fitted distribution.",
    ("CERMSearchCV", "fit"): "Run classifier CV search; proxy may omit the exhaustive winner.",
    ("CERMSearchCV", "score"): "Evaluate the configured scorer with a fitted best estimator.",
    ("CERMSearchCV", "predict"): "Delegate to the refitted best classifier; requires refit.",
    ("CERMSearchCV", "predict_proba"): "Delegate probabilities to the refitted best classifier.",
    ("CERMSearchCV", "decision_function"): "Delegate scores to the refitted best classifier.",
    ("CERMClassifier", "compile"): "Autotune native classifier lowering on supplied calibration data.",
    ("OptimizedProgram", "compile"): "Compile the optimized graph with the requested supported dtype.",
    ("OptimizedProgram", "export"): "Export graph JSON/array files, not an estimator package.",
    ("PortableFusedRegressionProgram", "predict_survival"): "Return residual survival; mean-only has no fitted residual distribution.",
    ("CERMGeneralizedRegressor", "predict"): "Predict loss-specific mean or quantiles; supply new-observation offset/exposure where applicable.",
    ("ConstantBinaryProgram", "optimize"): "Return the constant program without changing its prediction.",
    ("SharedFiniteStateProgram", "optimize"): "Return shared representation without changing fitted head semantics.",
}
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
        "This inventory covers every name exported from `cerm.__all__`, all",
        "CERM-defined public callable methods and properties on exported classes,",
        "and the common inherited sklearn estimator methods. Signatures omit",
        "type annotations; constructors of exported non-exception classes are",
        "also recorded (program constructors can contain internal fitted state;",
        "use estimator methods/loaders rather than manually constructing it).",
        "Member kinds, parameter order, names, kinds and defaults are checked.",
        "Fitted instance attributes, return shapes and statistical",
        "conditions are described in the [API reference](api_reference.md),",
        "[task support](tasks.md), and [mathematical guarantees](guarantees.md).",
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
