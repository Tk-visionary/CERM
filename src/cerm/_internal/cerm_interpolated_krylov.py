"""Shift-invariant ridge iterations and residual-bounded validation screening.

The error bounds refer to the exact real-arithmetic ridge problem. Computed
bounds use a conservative floating-point guard; they are not interval proofs
of every BLAS operation. Unresolved candidates always take the direct path.
"""
from __future__ import annotations

import numpy as np
from scipy import linalg


def shared_shifted_krylov(matvec, rhs, alphas, max_steps=48, rtol=1e-9):
    """Lanczos projection shared across all positive diagonal shifts.

    Fully reorthogonalize the short basis, verify actual residuals, and never
    infer convergence solely from the tridiagonal recurrence.
    """
    rhs = np.asarray(rhs, dtype=np.float64)
    alphas = np.asarray(alphas, dtype=np.float64)
    if rhs.ndim != 1 or alphas.ndim != 1 or not len(alphas) or max_steps < 1:
        raise ValueError("invalid shifted Krylov dimensions")
    if not np.isfinite(rhs).all() or not np.isfinite(alphas).all() or np.any(alphas <= 0):
        raise ValueError("invalid shifted Krylov inputs")
    n = len(rhs)
    magnitude = np.linalg.norm(rhs)
    if magnitude == 0:
        return np.zeros((len(alphas), n)), np.zeros(len(alphas)), 0
    steps = min(n, int(max_steps))
    basis = np.empty((steps, n), dtype=np.float64)
    diagonal = np.empty(steps)
    off = np.empty(max(0, steps-1))
    q = rhs / magnitude
    for k in range(steps):
        basis[k] = q
        w = np.asarray(matvec(q), dtype=np.float64)
        if w.shape != rhs.shape or not np.isfinite(w).all():
            raise linalg.LinAlgError("invalid Krylov operator result")
        diagonal[k] = q @ w
        w -= diagonal[k]*q
        if k:
            w -= off[k-1]*basis[k-1]
        # Two passes prevent spurious duplicated Ritz values.
        Q = basis[:k+1]
        for _ in range(2):
            w -= (Q @ w) @ Q
        beta = np.linalg.norm(w)
        size = k+1
        done = size == steps or beta <= 1e-14 * max(1., abs(diagonal[k]))
        if done or size % 16 == 0:
            band = np.zeros((2, size))
            band[1, :-1] = off[:k]
            reduced_rhs = np.zeros(size)
            reduced_rhs[0] = magnitude
            vectors = []
            for alpha in alphas:
                band[0] = diagonal[:size] + alpha
                z = linalg.solveh_banded(band, reduced_rhs, lower=True, check_finite=False)
                vectors.append(z @ Q)
            solutions = np.asarray(vectors)
            residuals = np.asarray([
                np.linalg.norm(np.asarray(matvec(x)) + alpha*x - rhs)
                for x, alpha in zip(solutions, alphas)
            ])
            if done or np.all(residuals <= rtol * max(1., magnitude)):
                return solutions, residuals, size
        off[k] = beta
        q = w / beta
    raise RuntimeError("unreachable Krylov exit")


def validation_row_rms(valid_diag, cross, train_gram):
    """RMS norm of validation features centered by the training mean."""
    squared = np.asarray(valid_diag) - 2*cross.mean(axis=1) + train_gram.mean()
    # Enlarge, rather than shrink, the bound near cancellation.
    guard = 128*np.finfo(float).eps*max(1., np.max(np.abs(valid_diag)),
                                        np.max(np.abs(train_gram)))
    return float(np.sqrt(np.mean(np.maximum(squared, 0.) + guard)))


def dual_rmse_interval(gram, cross, rhs, solution, alpha, y_valid, y_mean,
                       row_rms, kernel_roundoff=0.):
    """Bound validation RMSE using the residual and ridge singular values.

    With A centered and r = b-(AA.T+alpha I)x, the coefficient error is
    A.T(AA.T+alpha I)^-1 r. Its operator norm is at most 1/(2 sqrt(alpha)).
    The RMSE error is at most RMS(||a_valid||)*||r||/(2 sqrt(alpha)).
    A Frobenius cross-Gram bound is an independent, sometimes tighter bound.
    """
    solution = np.asarray(solution, dtype=np.float64)
    rhs = np.asarray(rhs, dtype=np.float64)
    n = len(rhs)
    residual = gram @ solution + alpha*solution - rhs
    norm_x = np.linalg.norm(solution)
    # Conservative normwise rounding allowance for dot products and centered
    # Gram construction; no claim of a formal machine-arithmetic certificate.
    eps = np.finfo(float).eps
    matrix_max = float(np.max(np.abs(gram), initial=0.))
    guard = (16*eps*(n+4)*max(1., n*matrix_max)*norm_x
             + 16*eps*(n+4)*max(1., np.linalg.norm(rhs))
             + n*kernel_roundoff*norm_x)
    rnorm = np.linalg.norm(residual) + guard
    predicted = y_mean + cross @ solution
    score = float(np.sqrt(np.mean((predicted-y_valid)**2)))
    cross_rms = np.linalg.norm(cross, "fro") / np.sqrt(len(y_valid))
    radius = min(row_rms/(2*np.sqrt(alpha)), cross_rms/alpha)*rnorm
    radius += (16*eps*(n+4)*max(1., cross_rms)*norm_x
               + np.sqrt(n)*kernel_roundoff*norm_x
               + 16*eps*max(1., abs(y_mean), score))
    if not np.isfinite(score) or not np.isfinite(radius):
        return 0., np.inf, score
    return max(0., float(np.nextafter(score-radius, -np.inf))), float(
        np.nextafter(score+radius, np.inf)), score


def shared_inverse_shifted_path(gram, rhs, alphas, max_steps=48, rtol=1e-9):
    """Shift-and-invert Lanczos, reusing one centered SPD factorization.

    For B=(G+sI)^-1, (G+alpha I)x=b is equivalent to
    (I+(alpha-s)B)x=Bb. Every alpha uses the same orthogonal Krylov basis.
    A geometric-middle shift balances the extremal conditioning.
    """
    gram = np.asarray(gram,dtype=np.float64)
    rhs = np.asarray(rhs,dtype=np.float64)
    alphas = np.asarray(alphas,dtype=np.float64)
    n = len(rhs)
    if gram.shape!=(n,n) or n<1 or max_steps<1 or not len(alphas) or np.any(alphas<=0):
        raise ValueError("invalid inverse shifted path")
    shift = float(np.sqrt(alphas.min()*alphas.max()))
    work = np.array(gram,order="F",copy=True)
    work.flat[::n+1] += shift
    factor = linalg.cho_factor(work,lower=True,overwrite_a=True,check_finite=False)
    transformed = linalg.cho_solve(factor,rhs,check_finite=False)
    magnitude = np.linalg.norm(transformed)
    if magnitude==0:
        return np.zeros((len(alphas),n)),np.zeros(len(alphas)),0
    rhs_norm = np.linalg.norm(rhs)
    steps = min(n,int(max_steps))
    basis = np.empty((steps,n),dtype=np.float64)
    diagonal = np.empty(steps)
    off = np.empty(max(0,steps-1))
    q = transformed/magnitude
    for k in range(steps):
        basis[k] = q
        w = linalg.cho_solve(factor,q,check_finite=False)
        diagonal[k] = q@w
        w -= diagonal[k]*q
        if k:
            w -= off[k-1]*basis[k-1]
        Q = basis[:k+1]
        for _ in range(2):
            w -= (Q@w)@Q
        beta = np.linalg.norm(w)
        size = k+1
        done = size==steps or beta<=1e-14*max(1.,abs(diagonal[k]))
        if done or size%16==0:
            band = np.zeros((2,size))
            reduced_rhs = np.zeros(size)
            reduced_rhs[0] = magnitude
            vectors = []
            for alpha in alphas:
                delta = alpha-shift
                band[0] = 1+delta*diagonal[:size]
                band[1,:-1] = delta*off[:k]
                z = linalg.solveh_banded(band,reduced_rhs,lower=True,check_finite=False)
                vectors.append(z@Q)
            solutions = np.asarray(vectors)
            residuals = np.linalg.norm(
                gram@solutions.T + solutions.T*alphas[None,:]-rhs[:,None],axis=0)
            if done or np.all(residuals<=rtol*max(1.,rhs_norm)):
                return solutions,residuals,size
        off[k] = beta
        q = w/beta
    raise RuntimeError("unreachable inverse Krylov exit")
