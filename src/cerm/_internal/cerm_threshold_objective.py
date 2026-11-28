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
            if isinstance(design, (ImplicitColumnDesign, StateCodeDesign)):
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


class StateCodeDesign:
    """Reference-state one-hot operator on codes, without any CSR allocation.

    Columns with unknown or reference (zero) states contribute nothing.
    The selected code columns share a single row-major maximal code bank.
    """

    def __init__(self, codes, cardinalities, columns=None):
        self.codes = np.asarray(codes)
        self.cardinalities = np.asarray(cardinalities, dtype=np.int64)
        if self.codes.ndim != 2 or self.cardinalities.shape != (self.codes.shape[1],):
            raise ValueError("state code layout mismatch")
        if not np.issubdtype(self.codes.dtype, np.integer):
            raise ValueError("state codes must be integers")
        if np.any(self.cardinalities < 1):
            raise ValueError("state cardinalities must be positive")
        self.columns = (np.arange(self.codes.shape[1], dtype=np.int64)
                        if columns is None else np.asarray(columns, dtype=np.int64))
        if (self.columns.ndim != 1 or np.any(self.columns < 0)
                or np.any(self.columns >= self.codes.shape[1])
                or len(np.unique(self.columns)) != len(self.columns)):
            raise ValueError("invalid state column selection")
        self.offsets = np.r_[0, np.cumsum(self.cardinalities[self.columns] - 1)]
        self.shape = (len(self.codes), int(self.offsets[-1]))

    def _encoded_rows(self):
        # A bounded row chunk gets one compact coordinate per semantic slot.
        # Sentinel width denotes an inactive/reference/unknown state.
        if not hasattr(self, "_row_indices"):
            codes = self.codes[:, self.columns]
            cards = self.cardinalities[self.columns]
            self._row_indices = np.where(
                (codes > 0) & (codes < cards[None, :]),
                self.offsets[:-1][None, :] + codes - 1,
                self.shape[1],
            )
        return self._row_indices

    def __matmul__(self, values):
        values = np.asarray(values, dtype=np.float64)
        if values.ndim not in (1, 2) or values.shape[0] != self.shape[1]:
            raise ValueError("state coefficient shape mismatch")
        padded = np.concatenate(
            [values, np.zeros((1,) + values.shape[1:], dtype=np.float64)], axis=0
        )
        if len(self.codes) > 4096:
            result = np.empty((len(self.codes),) + values.shape[1:], dtype=np.float64)
            for start in range(0, len(self.codes), 4096):
                stop = min(start + 4096, len(self.codes))
                result[start:stop] = self.row_slice(start, stop) @ values
            return result
        return padded[self._encoded_rows()].sum(axis=1)

    def transpose_dot(self, values):
        values = np.asarray(values, dtype=np.float64)
        if values.ndim not in (1, 2) or len(values) != len(self.codes):
            raise ValueError("state gradient shape mismatch")
        indices = self._encoded_rows().ravel()
        width, slots = self.shape[1], len(self.columns)
        if values.ndim == 1:
            return np.bincount(indices, weights=np.repeat(values, slots),
                               minlength=width+1)[:width]
        result = np.empty((width, values.shape[1]), dtype=np.float64)
        for r in range(values.shape[1]):
            result[:, r] = np.bincount(
                indices, weights=np.repeat(values[:, r], slots),
                minlength=width+1,
            )[:width]
        return result

    def row_slice(self, start, stop):
        return StateCodeDesign(self.codes[start:stop], self.cardinalities, self.columns)


class StateCodeBank:
    """The same encoded-coordinate IDs as EncodedColumnBank, with no CSR."""

    def __init__(self, train_codes, valid_codes, cardinalities):
        self.train = np.asarray(train_codes)
        self.valid = np.asarray(valid_codes)
        self.cardinalities = np.asarray(cardinalities, dtype=np.int64)
        self.offsets = np.r_[0, np.cumsum(self.cardinalities - 1)]

    def encoded_indices(self, columns):
        parts = [np.arange(self.offsets[j], self.offsets[j+1], dtype=np.int64)
                 for j in columns]
        return np.concatenate(parts) if parts else np.empty(0, dtype=np.int64)

    def view(self, columns):
        return (StateCodeDesign(self.train, self.cardinalities, columns),
                StateCodeDesign(self.valid, self.cardinalities, columns))
