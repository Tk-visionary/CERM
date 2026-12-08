# Limitations and security

CERM is alpha research software. Its fitted predictions and private
state may change across releases; use held-out evaluation.

- Dense tabular input only. Minimum 20 effective training rows.
  Binary optimized training needs two samples per class. Wide tables
  screen all adapted columns but keep at most 48 direct axes and
  four residual projections; purely interaction-only or distributed
  nonlinear signals can be missed. The representation is lossy;
  large dense input still costs memory. Sparse matrices, embedding
  columns and advanced categorical policies are not yet migrated.
- Numeric missing values use training medians. Categorical columns
  retain at most 16 levels each, with other/missing states. These are
  basic reference adapters, not the former supervised typed adapter.
- Nonuniform nonnegative sample weights select a weighted reference
  compiler and actual weighted objective. Zero-weight observations
  are excluded. A full adaptive weighted Stage182/191 engine and
  row-replication equivalence are not claimed.
- Additional loss/vector paths use bounded fixed dictionaries;
  loss-aware adaptive growth and solver acceleration remain research.
- Conditional residual distributions use a simple one-axis empirical
  partition. Calibration must use independent held-out observations,
  not training residuals. Scalar and multi-output squared predictions
  have marginal empirical distributions; no general joint CDF or
  multi-quantile head calibration. Simultaneous regions are rectangles.
  Reference weights do not reweight conformal ranks; importance mode
  requires known covariate density ratios and invariant conditional
  response law. Neither mode guarantees conditional coverage. Very high
  coverage or large query weights can produce infinite bounds; this is
  not censored survival analysis.
- Offset is supported for regression on the identity/log link scale;
  exposure is Poisson-only. Extreme nonrepresentable fit transforms
  are rejected. Prediction retains the existing log-link exponent
  safeguard. Residual calibration uses the response scale and does not
  guarantee coverage under changes in exposure or offset distribution.
- Portable exports,
  native prediction compilation, advanced historical tuning and
  detailed legacy inspection are not supported by the new defaults.
  Use the explicit [legacy namespace](legacy.md) when needed.
- Fitted regression can retain training coordinates and targets.
  Pickle/joblib may execute code when loading untrusted files; never
  load untrusted artifacts. No portable serialization guarantee.

No claim of statistical dominance over GBDT or formal uniform
near-linear training complexity is made. See [benchmarking](benchmarking.md).
