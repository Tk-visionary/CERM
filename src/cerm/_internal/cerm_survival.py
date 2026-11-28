"""Monotone residual survival post-processing for the experimental fused head."""

from __future__ import annotations

import numpy as np


def project_survival(probability: np.ndarray) -> np.ndarray:
    """Equal-weight L2 isotonic projection onto non-increasing row sequences.

    The min/max interval-average formula is equivalent to pool-adjacent-
    violators. The threshold axis is short; vectorizing across rows avoids a
    Python loop over observations. This is projection at fixed thresholds,
    not a monotonicity constraint on the underlying logistic optimization.
    """
    p = np.asarray(probability, dtype=np.float64)
    if p.ndim != 2:
        raise ValueError("survival probability must be a two-dimensional array")
    if p.shape[1] < 2:
        return np.clip(p, 0.0, 1.0)
    n, width = p.shape
    result = np.ones((n, width), dtype=np.float64)
    for start in range(width):
        total = np.zeros(n, dtype=np.float64)
        means = np.empty((n, width - start), dtype=np.float64)
        for stop in range(start, width):
            total += p[:, stop]
            means[:, stop - start] = total / (stop - start + 1)
        suffix_max = np.maximum.accumulate(means[:, ::-1], axis=1)[:, ::-1]
        np.minimum(result[:, start:], suffix_max, out=result[:, start:])
    return np.minimum.accumulate(np.clip(result, 0.0, 1.0), axis=1)


def choose_resolution_caps(encoder, states, labels, sample_weight=None):
    """Choose numeric-feature resolutions with a conservative BIC-style penalty.

    Candidate scores are mean per-threshold mutual information minus the
    state-count penalty. The penalty uses the effective sample size for
    importance weights. Target-dependent selection must occur inside a training
    partition. Nominal/direct states keep their existing representation.
    """
    from .cerm_weighted_representation import aggregate_feature_scores

    levels = tuple(encoder.levels)
    n = len(labels)
    if sample_weight is not None:
        weights = np.asarray(sample_weight, dtype=np.float64)
        weights = weights / np.max(weights)
        n = float(weights.sum() ** 2 / np.dot(weights, weights))
    n = max(float(n), 2.0)
    penalty = np.log(n) / (2.0 * n)
    scores = np.stack([
        aggregate_feature_scores(states[level], labels, "multilabel", sample_weight=sample_weight)
        - penalty * (np.asarray(encoder.cardinalities_[level]) - 1)
        for level in levels
    ])
    caps = np.asarray(levels, dtype=np.int64)[np.argmax(scores, axis=0)]
    caps[np.asarray(encoder.direct_state_mask_, dtype=bool)] = levels[-1]
    for feature, cap in enumerate(caps):
        for level in levels:
            if level > cap:
                encoder.maps_[level][feature] = encoder.maps_[int(cap)][feature].copy()
                encoder.cardinalities_[level][feature] = encoder.cardinalities_[int(cap)][feature]
    return caps
