"""Chunked and implicit fused-threshold logistic objective."""

from __future__ import annotations

import numpy as np
from scipy import sparse


class ImplicitColumnDesign:
    """A logical CSR column subset, without materializing the candidate CSR."""

    def __init__(self, base, columns):
        self.base = sparse.csr_matrix(base, dtype=np.float64, copy=False)
        self.columns = np.asarray(columns, dtype=np.int64).reshape(-1)
        if (np.any(self.columns < 0) or np.any(self.columns >= self.base.shape[1])
                or len(np.unique(self.columns)) != len(self.columns)):
            raise ValueError("implicit design columns must be distinct and in range")
        self.shape = (self.base.shape[0], len(self.columns))

    def __matmul__(self, values):
        values = np.asarray(values, dtype=np.float64)
        expanded = np.zeros((self.base.shape[1],) + values.shape[1:], dtype=np.float64)
        expanded[self.columns] = values
        return self.base @ expanded

    def transpose_dot(self, values):
        return np.asarray(self.base.T @ values)[self.columns]

    def row_slice(self, start, stop):
        return ImplicitColumnDesign(self.base[start:stop], self.columns)


def transfer_warm_start(theta, previous_columns, columns, rank):
    """Copy intercept, threshold coefficients, and matching state coordinates."""
    previous_columns = np.asarray(previous_columns, dtype=np.int64)
    columns = np.asarray(columns, dtype=np.int64)
    theta = np.asarray(theta, dtype=np.float64)
    if theta.shape != (1 + rank + len(previous_columns) * rank,):
        raise ValueError("warm-start layout mismatch")
    result = np.zeros(1 + rank + len(columns) * rank, dtype=np.float64)
    result[:1 + rank] = theta[:1 + rank]
    _, old, new = np.intersect1d(previous_columns, columns, return_indices=True)
    result[1 + rank:].reshape(len(columns), rank)[new] = (
        theta[1 + rank:].reshape(len(previous_columns), rank)[old]
    )
    return result


def chunked_threshold_objective(design, target, basis, l2, weights=None, chunk_rows=4096):
    """Create a loss/gradient evaluator with bounded row-by-threshold workspace."""
    if chunk_rows < 1:
        raise ValueError("chunk_rows must be positive")
    target = np.asarray(target, dtype=np.float64)
    basis = np.asarray(basis, dtype=np.float64)
    n, thresholds = target.shape
    rank = basis.shape[1]
    width = design.shape[1]
    if design.shape[0] != n or basis.shape[0] != thresholds or n == 0:
        raise ValueError("threshold objective shape mismatch")
    mass = float(n) if weights is None else float(np.sum(weights))
    scale = None if weights is None else np.asarray(weights, dtype=np.float64) / (mass * thresholds)

    def evaluate(theta):
        intercept = float(theta[0])
        threshold_coef = theta[1:1 + rank]
        state_coef = theta[1 + rank:].reshape(width, rank)
        loss = 0.0
        grad_intercept = 0.0
        grad_threshold = np.zeros(rank, dtype=np.float64)
        grad_state = np.zeros((width, rank), dtype=np.float64)
        for start in range(0, n, chunk_rows):
            stop = min(n, start + chunk_rows)
            if isinstance(design, ImplicitColumnDesign):
                block = design.row_slice(start, stop)
                transpose_dot = block.transpose_dot
            else:
                block = design[start:stop]
                transpose_dot = block.T.dot
            latent = np.asarray(block @ state_coef) + threshold_coef[None, :]
            logits = latent @ basis.T + intercept
            truth = target[start:stop]
            point_loss = np.logaddexp(0.0, logits) - truth * logits
            error = 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0))) - truth
            if scale is None:
                loss += float(np.sum(point_loss) / (n * thresholds))
                error /= n * thresholds
            else:
                row_scale = scale[start:stop, None]
                loss += float(np.sum(point_loss * row_scale))
                error *= row_scale
            latent_gradient = error @ basis
            grad_intercept += float(error.sum())
            grad_threshold += latent_gradient.sum(axis=0)
            grad_state += np.asarray(transpose_dot(latent_gradient))
        loss += 0.5 * l2 * float(np.dot(theta[1:], theta[1:]))
        grad_threshold += l2 * threshold_coef
        grad_state += l2 * state_coef
        return loss, np.concatenate([[grad_intercept], grad_threshold, grad_state.ravel()])

    return evaluate
