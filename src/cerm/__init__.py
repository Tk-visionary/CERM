"""CERM structured tabular models.

The primary estimators use the structured engine. Historical explicit
imports other than the two default estimator names remain available
through lazy compatibility aliases; use cerm.legacy for new legacy code.
"""
from importlib import import_module
from ._version import __version__
from ._show_versions import show_versions
from .portable_model import load_portable

_STRUCTURED_NAMES = frozenset(("CERMRegressor","CERMClassifier",
                               "CERMStructuredRegressor","CERMAdaptiveClassifier"))
__all__ = ['__version__', 'show_versions', 'CERMRegressor', 'CERMClassifier', 'CERMStructuredRegressor', 'CERMAdaptiveClassifier', 'load_portable']

_LEGACY_NAMES = frozenset((
    'CERMAdaptiveRegressor',
    'CERMFusedRegressor',
    'CERMRidgeRegressor',
    'CERMGeneralizedRegressor',
    'CERMMultiLabelClassifier',
    'CERMMultiOutputRegressor',
    'ResolvedCERMParams',
    'get_tunable_params',
    'get_search_params',
    'get_resource_params',
    'get_convenience_params',
    'CERMSearchCV',
    'SearchDiagnostics',
    'CERMConfig',
    'TypedAdapterConfig',
    'SemanticProgram',
    'RegressionSemanticProgram',
    'CompiledRegressionProgram',
    'PortableRegressionAdapter',
    'PortableRegressionProgram',
    'PortableFusedRegressionProgram',
    'CompiledFusedRegressionProgram',
    'ProgramBundle',
    'CompiledProgramBundle',
    'ConstantBinaryProgram',
    'OptimizedProgram',
    'CompiledProgram',
    'FitDiagnostics',
    'CERMModelSummary',
    'CERMModelInspection',
    'model_summary',
    'inspect_model',
    'feature_table',
    'interaction_table',
    'structure_table',
    'CalibrationResult',
    'NewtonHistogramCache',
    'FitResourcePlan',
    'CERMValidationError',
    'CERMDataSchemaError',
    'CERMParameterError',
    'CERMAliasConflictError',
    'CERMResourceWarning',
    'CERMResourceLimitError',
    'verify_export',
    'PortableTypedAdapter',
    'SharedFiniteStateProgram',
    'CompiledSharedFiniteStateProgram',
))


def __getattr__(name):
    if name in _STRUCTURED_NAMES:
        value = getattr(import_module(".structured", __name__), name)
        globals()[name] = value
        return value
    if name in _LEGACY_NAMES:
        value = getattr(import_module(".legacy", __name__), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | _LEGACY_NAMES | _STRUCTURED_NAMES)
