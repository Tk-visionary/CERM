"""Shared active-space linear algebra, independent of model structure."""
from scipy.linalg import cholesky, cho_solve


def sym(a):
    return (a+a.T)*.5


def chol(a):
    return cholesky(sym(a), lower=True, check_finite=False)


def inv(L, b):
    """Apply the inverse using a Cholesky factor; never form the inverse."""
    return cho_solve((L, True), b, check_finite=False)
