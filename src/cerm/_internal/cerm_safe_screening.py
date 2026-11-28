"""Analytic upper bounds for the mean multilabel finite-state MI ranking."""

from __future__ import annotations

import heapq

import numpy as np

from .cerm_weighted_representation import (
    _active_weighted_rows,
    _stable_weight_mass,
    weighted_finite_mi_validated,
)


def _entropy(code, weights):
    counts = np.bincount(code, weights=weights)
    p = counts[counts > 0] / counts.sum()
    return float(-np.sum(p * np.log(p)))


def screened_mean_mi_pairs(states, labels, limit, feature_limit, sample_weight=None):
    """Return the historical top-k ranking and screening diagnostics.

    In exact arithmetic, for a binary target Y and feature pair A,B:
      I(Y; A,B) - max(I(Y; A), I(Y; B))
      <= min(H(Y) - max(I(Y; A), I(Y; B)), H(A), H(B)).
    The mean of these bounds bounds the mean gain over active targets. A
    strict roundoff guard avoids pruning near ties. This guard is conservative
    in tested workloads, not a formal interval certificate for every libm.
    """
    states, labels, weights = _active_weighted_rows(states, labels, sample_weight)
    dimension = min(states.shape[1], int(feature_limit))
    limit = int(limit)
    if dimension < 2 or limit <= 0:
        return [], {"evaluated": 0, "screened": 0, "eligible": 0}
    states = np.asarray(states[:, :dimension], dtype=np.int64, order="F")
    labels = np.asarray(labels, dtype=np.int64)
    if labels.ndim != 2 or len(labels) != len(states) or np.any(states < 0):
        raise ValueError("screened MI requires aligned non-negative finite states")
    cards = states.max(axis=0, initial=0) + 1
    targets = [labels[:, j] for j in range(labels.shape[1])
               if np.unique(labels[:, j]).size == 2]
    if any(np.any((y < 0) | (y > 1)) for y in targets):
        raise ValueError("screened MI requires binary targets")
    count = dimension * (dimension - 1) // 2
    if not targets:
        # Historical full tuple tie ordering, without evaluating any histogram.
        pairs = [(i, j) for i in range(dimension) for j in range(i + 1, dimension)]
        return sorted(pairs, reverse=True)[:limit], {
            "evaluated": 0, "screened": count, "eligible": count
        }
    stable_weights = None if weights is None else _stable_weight_mass(weights)
    target_entropy = np.asarray([_entropy(y, stable_weights) for y in targets])
    feature_entropy = np.asarray([_entropy(states[:, j], stable_weights)
                                  for j in range(dimension)])
    marginal = np.asarray([
        [weighted_finite_mi_validated(states[:, j], y, cards[j], 2, weights)
         for j in range(dimension)]
        for y in targets
    ])
    heap = []
    evaluated = 0
    screened = 0
    joint = np.empty(len(states), dtype=np.int64)
    # Fail open near the boundary; do not use the secondary raw-score bound.
    guard = 1e-10 * max(1.0, np.log1p(len(states)) + np.log1p(int(cards.max())))
    for i in range(dimension):
        for j in range(i + 1, dimension):
            bound = float(np.mean(np.maximum(0.0, np.minimum(
                target_entropy - np.maximum(marginal[:, i], marginal[:, j]),
                min(feature_entropy[i], feature_entropy[j])
            ))))
            if len(heap) == limit and bound + guard < heap[0][0]:
                screened += 1
                continue
            np.multiply(states[:, i], int(cards[j]), out=joint)
            joint += states[:, j]
            scores = [
                weighted_finite_mi_validated(joint, y, int(cards[i]) * int(cards[j]), 2, weights)
                for y in targets
            ]
            gains = [score - max(marginal[k, i], marginal[k, j])
                     for k, score in enumerate(scores)]
            key = (float(np.mean(gains)), float(np.mean(scores)), i, j)
            evaluated += 1
            if len(heap) < limit:
                heapq.heappush(heap, key)
            elif key > heap[0]:
                heapq.heapreplace(heap, key)
    return [(i, j) for _, _, i, j in sorted(heap, reverse=True)], {
        "evaluated": evaluated, "screened": screened, "eligible": count
    }
