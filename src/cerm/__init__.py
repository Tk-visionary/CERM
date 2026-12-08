"""CERM structured tabular models.

The structured engine is the only training implementation.
Estimator imports are lazy so portable inference need not import sklearn.
"""
from importlib import import_module
from ._version import __version__
from ._show_versions import show_versions
from .portable_model import load_portable

_STRUCTURED_NAMES = frozenset(("CERMRegressor","CERMClassifier",
                               "CERMStructuredRegressor","CERMAdaptiveClassifier"))
__all__ = ['__version__', 'show_versions', 'CERMRegressor', 'CERMClassifier', 'CERMStructuredRegressor', 'CERMAdaptiveClassifier', 'load_portable']

def __getattr__(name):
    if name in _STRUCTURED_NAMES:
        value = getattr(import_module(".structured", __name__), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | _STRUCTURED_NAMES)
