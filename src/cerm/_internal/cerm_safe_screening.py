"""Analytic upper bounds for the mean multilabel finite-state MI ranking."""

from __future__ import annotations

import heapq
from decimal import Decimal, localcontext, ROUND_FLOOR, ROUND_CEILING
from functools import lru_cache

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


# Fixed-point directed intervals for c*ln(c), used only for integer counts.
# Decimal.ln is correctly rounded; one adjacent Decimal on each side encloses
# the exact logarithm. Multiplication is rounded outwards before integerization.
_INTERVAL_SCALE = 1 << 30


@lru_cache(maxsize=131072)
def _count_log_interval(count):
    count = int(count)
    if count <= 1:
        return 0, 0
    with localcontext() as ctx:
        ctx.prec = 50
        x = Decimal(count)
        log = x.ln()
        lo, hi = log.next_minus(), log.next_plus()
        factor = Decimal(count * _INTERVAL_SCALE)
        ctx.rounding = ROUND_FLOOR
        lower = int((lo * factor).to_integral_value(rounding=ROUND_FLOOR))
        ctx.rounding = ROUND_CEILING
        upper = int((hi * factor).to_integral_value(rounding=ROUND_CEILING))
    return lower, upper


@lru_cache(maxsize=1)
def _entropy_chord_knots():
    """Certified lower values of binary entropy at a rational grid."""
    grid = 32
    total_lower, _ = _count_log_interval(grid)
    knots = []
    for k in range(grid // 2 + 1):
        _, left_upper = _count_log_interval(k)
        _, right_upper = _count_log_interval(grid - k)
        knots.append(max(0, (total_lower - left_upper - right_upper) // grid))
    return grid, np.asarray(knots, dtype=np.int64)


def _chord_conditional_lower(totals, positive):
    """N*H(Y|state) lower bound using binary entropy concavity.

    For each cell, interpolate the adjacent rational-grid lower endpoints.
    The product by cell count cancels the interpolation denominator, leaving
    only exact integer operations. Empty cells contribute zero.
    """
    grid, knots = _entropy_chord_knots()
    mass = totals[:, None]
    numerator = np.minimum(positive, mass - positive) * grid
    index, remainder = np.divmod(numerator, np.maximum(mass, 1))
    right = np.minimum(index + 1, len(knots) - 1)
    return ((mass - remainder) * knots[index] + remainder * knots[right]).sum(
        axis=0, dtype=np.int64
    )


class _CountEntropy:
    """Integer enclosures of N*H(Y|state), scaled by 2**30."""

    def __init__(self, n):
        self.lower = np.full(n + 1, -1, dtype=np.int64)
        self.upper = np.full(n + 1, -1, dtype=np.int64)

    def lookup(self, counts):
        unique = np.unique(counts)
        for c in unique[self.lower[unique] < 0]:
            self.lower[c], self.upper[c] = _count_log_interval(int(c))
        return self.lower[counts], self.upper[counts]

    def conditional(self, totals, positive):
        # positive has (states, thresholds) shape.
        totals = np.asarray(totals, dtype=np.int64)
        positive = np.asarray(positive, dtype=np.int64)
        a, b = self.lookup(totals)
        c, d = self.lookup(positive)
        e, f = self.lookup(totals[:, None] - positive)
        lower = a.sum(dtype=np.int64) - (d + f).sum(axis=0, dtype=np.int64)
        upper = b.sum(dtype=np.int64) - (c + e).sum(axis=0, dtype=np.int64)
        return np.maximum(lower, 0), np.maximum(upper, 0)


def certified_mean_mi_pairs(states, labels, limit, feature_limit, sample_weight=None):
    """Screen ordered threshold targets with integer-count entropy enclosures.

    One ordinal contingency table per pair replaces repeated row scans. Partial
    sums of nonnegative conditional entropy give progressively tighter certified
    upper bounds. Strict pruning cannot remove a real-arithmetic top-k pair.
    If the final membership is ambiguous, use the historical exhaustive path;
    weighted or non-ordinal inputs also fall back. The certificate concerns
    mathematical MI membership, not bitwise identity of floating-point ties.
    """
    from .cerm_weighted_representation import rank_pairs

    states, labels, weights = _active_weighted_rows(states, labels, sample_weight)
    d = min(states.shape[1], int(feature_limit))
    limit = int(limit)
    eligible = d * (d - 1) // 2
    if limit <= 0 or d < 2:
        return [], {"evaluated": 0, "screened": 0, "eligible": 0,
                    "certificate": "trivial"}

    def fallback(reason):
        result = rank_pairs(states, labels, "multilabel", limit, d, "mean", weights)
        return result, {"evaluated": eligible, "screened": 0, "eligible": eligible,
                        "certificate": "none", "fallback": reason}

    if weights is not None:
        return fallback("nonuniform_weights")
    n = len(states)
    if (labels.ndim != 2 or len(labels) != n or not n
            or np.any(states < 0) or np.any((labels != 0) & (labels != 1))
            or np.any(labels[:, 1:] > labels[:, :-1])):
        return fallback("nonordinal_targets")
    labels = labels[:, (labels.min(axis=0) != labels.max(axis=0))]
    t = labels.shape[1]
    if t == 0:
        return fallback("constant_targets")
    # Every fixed-point sum/difference below fits signed int64. The crude
    # log2 upper bound avoids floating-point assumptions in this guard.
    if n > 200000 or 8 * n * max(1, n.bit_length()) * t * _INTERVAL_SCALE >= 2**62:
        return fallback("integer_budget")
    limit = min(limit, eligible)
    states = np.asarray(states[:, :d], dtype=np.int64, order="F")
    cards = states.max(axis=0, initial=0) + 1
    if int(cards.max()) ** 2 * (t + 1) > 2_000_000:
        return fallback("histogram_budget")
    ordinal = labels.sum(axis=1, dtype=np.int64)
    cache = _CountEntropy(n)

    def counts(code, card):
        hist = np.bincount(code * (t + 1) + ordinal,
                           minlength=card * (t + 1)).reshape(card, t + 1)
        total = hist.sum(axis=1, dtype=np.int64)
        # Target j is one iff ordinal > j.
        positive = np.cumsum(hist[:, :0:-1], axis=1, dtype=np.int64)[:, ::-1]
        return total, positive

    marginal = [cache.conditional(*counts(states[:, j], int(cards[j])))
                for j in range(d)]
    # The real gain numerator is sum(min(H(Y|A), H(Y|B)) - H(Y|A,B)).
    # Keep the largest certified lower endpoints as incumbent thresholds.
    heap = []
    evaluated = []
    pruned_upper = -1
    screened = 0
    threshold_evaluations = 0
    chord_screened = 0
    histograms = 0
    for i in range(d):
        for j in range(i + 1, d):
            mlo = np.minimum(marginal[i][0], marginal[j][0])
            mhi = np.minimum(marginal[i][1], marginal[j][1])
            upper = int(mhi.sum(dtype=np.int64))
            if len(heap) == limit and upper < heap[0]:
                pruned_upper = max(pruned_upper, upper)
                screened += 1
                continue
            joint = states[:, i] * int(cards[j]) + states[:, j]
            total, positive = counts(joint, int(cards[i]) * int(cards[j]))
            histograms += 1
            # Concavity gives a much cheaper joint-entropy lower bound at
            # *all* thresholds before any detailed count-log lookups.
            chord = _chord_conditional_lower(total, positive)
            hlo = int(chord.sum(dtype=np.int64))
            hhi = 0
            upper = int(mhi.sum(dtype=np.int64)) - hlo
            if len(heap) == limit and upper < heap[0]:
                pruned_upper = max(pruned_upper, upper)
                screened += 1
                chord_screened += 1
                continue
            # Refine the loosest-looking bounds first, without double-counting.
            order = np.argsort(-(mhi - chord), kind="stable")
            abandoned = False
            for start in range(0, t, 2):
                subset = order[start:start + 2]
                lo, hi = cache.conditional(total, positive[:, subset])
                threshold_evaluations += len(subset)
                hlo += int((np.maximum(lo, chord[subset]) - chord[subset]).sum(dtype=np.int64))
                hhi += int(hi.sum(dtype=np.int64))
                upper = int(mhi.sum(dtype=np.int64)) - hlo
                if len(heap) == limit and upper < heap[0]:
                    pruned_upper = max(pruned_upper, upper)
                    screened += 1
                    abandoned = True
                    break
            if abandoned:
                continue
            lower = int(mlo.sum(dtype=np.int64)) - hhi
            # Secondary raw MI order is the inverse joint conditional entropy.
            evaluated.append((lower, upper, -hhi, -hlo, i, j))
            if len(heap) < limit:
                heapq.heappush(heap, lower)
            elif lower > heap[0]:
                heapq.heapreplace(heap, lower)

    ordered = sorted(evaluated, key=lambda r: (r[0] + r[1], r[2] + r[3], r[4], r[5]),
                     reverse=True)
    selected = ordered[:limit]
    rejected = ordered[limit:]
    highest_rejected = max([pruned_upper] + [r[1] for r in rejected])
    if len(selected) != limit or (limit < eligible and min(r[0] for r in selected) <= highest_rejected):
        return fallback("ambiguous_top_k_boundary")

    # Membership is certified. Preserve historical floating ordering within
    # the selected set when intervals overlap (e.g. mathematical ties).
    marginal_float = [[weighted_finite_mi_validated(
        states[:, j], labels[:, k], int(cards[j]), 2, None)
        for j in range(d)] for k in range(t)]
    keys = []
    for _, _, _, _, i, j in selected:
        joint = states[:, i] * int(cards[j]) + states[:, j]
        scores = [weighted_finite_mi_validated(joint, labels[:, k],
                  int(cards[i]) * int(cards[j]), 2, None) for k in range(t)]
        gains = [score - max(marginal_float[k][i], marginal_float[k][j])
                 for k, score in enumerate(scores)]
        keys.append((float(np.mean(gains)), float(np.mean(scores)), i, j))
    return [(i, j) for _, _, i, j in sorted(keys, reverse=True)], {
        "evaluated": len(evaluated), "screened": screened, "eligible": eligible,
        "threshold_evaluations": threshold_evaluations,
        "threshold_budget": eligible * t,
        "chord_screened": chord_screened,
        "pair_histograms": histograms,
        "certificate": "real_arithmetic_top_k_membership",
    }
