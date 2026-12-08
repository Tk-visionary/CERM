# Legacy migration

The previous CERMRegressor default was fused residual V2; the previous
CERMClassifier was the finite-state classification engine. Stage200
changes the two top-level defaults to the structured engine. For new
projects, use CERMRegressor and CERMClassifier from cerm.

For existing advanced workflows, the historical names and constructor
semantics remain available explicitly:

```python
from cerm.legacy import CERMRegressor as LegacyRegressor
from cerm.legacy import CERMClassifier as LegacyClassifier

legacy_regressor = LegacyRegressor(max_features=6, max_pairs=1)
legacy_classifier = LegacyClassifier(preset="balanced", max_features=6)
```

This is an intentional alpha API migration. Basic fit/predict usage is
unchanged, but historical advanced keyword arguments are not accepted
by the new defaults. Move the import to cerm.legacy for old configuration,
sample weighting semantics, typed/embedding policies, historical
residual survival heads, historical finite-state portable program export, native deployment, or legacy
inspection/search utilities. The historical Python module paths are
retained for old pickle/joblib loading when dependencies are compatible.
Loading untrusted files remains unsafe.

Other historical explicit top-level imports, such as CERMFusedRegressor,
CERMRidgeRegressor, CERMAdaptiveRegressor, CERMGeneralizedRegressor,
CERMMultiOutputRegressor and CERMMultiLabelClassifier, continue resolving
lazily during migration. They are not part of the primary __all__ / star
import surface. They still use their original engines. New generalized
and multi-output workflows should use the two primary classes.

The legacy engine is retained temporarily because
embedding policies, historical native deployment and advanced compatibility
are not fully migrated. New structured portable v1 files provide data-only
Python inference, but are not compatible with the old finite-state format. The new defaults now accept wide dense tables
and support independent held-out scalar/multi-output residual distribution calibration;
these are different algorithms from the historical ones. Routine users no longer import or initialize these modules.

Historical full documentation and examples are preserved in the
immutable [Stage199 repository snapshot](https://github.com/Tk-visionary/CERM/tree/db0b5ca317f3b2d121b8c7f50805c7ef7bbf9397/docs).
The [historical guarantee ledger](guarantees.md) remains available for
the old operations it covers. No new performance guarantee follows
from moving the public names.
