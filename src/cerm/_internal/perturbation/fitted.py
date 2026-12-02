"""Persist the selected function, not a refitting recipe.

Store training-only knots, normalizations and fitted coefficients.
Only a selected donor retains row-level residuals and coordinates.
Prediction uses neither targets nor a normal-equation solve.
"""
from dataclasses import dataclass

import numpy as np
from scipy import sparse as sp
from scipy.linalg import cholesky, cho_solve, solve_triangular

from . import basis, coupled, donor, donor_utils, field, fine, metric, projection, region
from .moments import gram


@dataclass
class CoordinateMap:
    q: np.ndarray
    center: np.ndarray
    span: np.ndarray
    low: np.ndarray
    cdf: list
    d: int

    transform = basis.Geometry.transform
    additive = basis.Geometry.additive
    unit = basis.Geometry.unit
    space = basis.Geometry.space

    @classmethod
    def from_geometry(cls, G):
        return cls(G.q.copy(), G.center.copy(), G.span.copy(), G.low.copy(),
                   [(x.copy(), p.copy()) for x, p in G.cdf], G.d)


def _region_design(Q, splits, choices, means):
    Z = 2 * Q[1] - 1
    labels = region.membership(Q[1], splits)
    rows, cols, vals = [], [], []
    end = 0
    for (j, sel), mu in zip(choices, means):
        a = np.flatnonzero(labels == j)
        for k in range(1 + len(sel)):
            v = np.ones(len(a)) if k == 0 else Z[a, sel[k - 1]] - mu[k - 1]
            rows.append(a)
            cols.append(np.full(len(a), end, dtype=np.int32))
            vals.append(v)
            end += 1
    if not rows:
        return sp.csr_matrix((len(Z), 0))
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows),
                          np.concatenate(cols))), shape=(len(Z), end))


def _projection_coords(Q, mode):
    return np.clip(Q[0], -3., 3.) if mode == 0 else 2 * Q[1] - 1


def _projection_design(Q, blocks):
    matrices = []
    for mode, w, k, knots, indices in blocks:
        x = _projection_coords(Q, mode) @ w
        t = (np.full(len(x), .5) if len(knots) == 1
             else np.interp(x, knots, indices / (k - 1)))
        matrices.append(basis.lattice(t[:, None], k))
    return (sp.hstack(matrices, format="csr") if matrices
            else sp.csr_matrix((len(Q[0]), 0)))


@dataclass
class Patch:
    node: int
    terms: list
    center: np.ndarray
    scale: np.ndarray
    term_center: np.ndarray
    term_scale: np.ndarray
    coefficients: np.ndarray

    @staticmethod
    def raw_terms(U, terms):
        return np.column_stack([U[:, a] if b < 0 else U[:, a] * U[:, b]
                                for a, b in terms]) if terms else np.empty((len(U), 0))

    @classmethod
    def build(cls, node, X, terms):
        mu = X.mean(0) if len(X) else np.zeros(X.shape[1])
        sd = np.maximum(X.std(0), .15) if len(X) else np.ones(X.shape[1])
        U = np.clip((X - mu) / sd, -3., 3.)
        raw = cls.raw_terms(U, terms)
        tm = np.array([float(raw[:, j].mean()) if len(raw) else 0.
                       for j in range(raw.shape[1])])
        ts = np.array([max(float(raw[:, j].std()), .25) if len(raw) else 1.
                       for j in range(raw.shape[1])])
        return cls(node, terms, mu, sd, tm, ts, np.empty(0))

    def design(self, X):
        U = np.clip((X - self.center) / self.scale, -3., 3.)
        raw = self.raw_terms(U, self.terms)
        return np.column_stack((np.ones(len(X)), np.clip(
            (raw - self.term_center) / self.term_scale, -4., 4.)))


class FittedFunction:
    def __init__(self, G, y, rec, local, donor_recipe, seed):
        self.geometry = CoordinateMap.from_geometry(G)
        self.recipe = rec
        base = rec["base"]
        Q = (G.raw, G.rank)
        self.region_means = []
        if base["regional"]:
            labels = region.membership(G.rank, base["splits"])
            Z = 2 * G.rank - 1
            for node, sel in base["slopes"]:
                a = np.flatnonzero(labels == node)
                self.region_means.append(Z[a][:, sel].mean(0) if len(a)
                                         else np.zeros(len(sel)))
        self.projections = []
        for b in rec["blocks"]:
            mode, w, k = b["mode"], np.asarray(b["direction"]), b["k"]
            x = projection.coord(G, mode) @ w
            knots, indices = np.unique(np.quantile(x, np.linspace(0, 1, k)),
                                      return_index=True)
            self.projections.append((mode, w, k, knots, indices))

        # Match the original Stage108 final normal system exactly.
        A = G.additive(G.X, Q, base["mode"])
        R = (_region_design(Q, base["splits"], base["slopes"], self.region_means)
             if base["regional"] else sp.csr_matrix((G.n, 0)))
        F = fine.build(G, Q, base["spaces"], base["level"], R)
        P, _ = fine.mapping(tuple(len(a) for _, a in base["spaces"]),
                            base["level"], R.shape[1])
        E = _projection_design(Q, self.projections)
        AA = sp.hstack([A, F, E], format="csr")
        T = sp.block_diag([sp.eye(A.shape[1], format="csr"), P,
                           sp.eye(E.shape[1], format="csr")], format="csr")
        pen = np.r_[0., np.full(A.shape[1] - 1, base["alpha"]),
                    np.full(R.shape[1], 2.), np.full(P.shape[1] - R.shape[1], base["lam"]),
                    np.full(E.shape[1], rec["lam"])]
        H = T.T @ gram(AA) @ T
        H.flat[::len(H) + 1] += pen
        h = T.T @ (AA.T @ y)
        c = cho_solve((cholesky(H, lower=True, check_finite=False), True),
                      h, check_finite=False)
        residual = y - AA @ (T @ c)
        self.patches = []
        self.local_splits = [] if local is None else local["splits"]
        if local is not None:
            # Preserve the original parent and optimize all coefficients
            # simultaneously. Eliminate only the new disjoint patches.
            X = field.coordinates(Q)
            nodes = field.partition(G.rank, self.local_splits)
            parts = []
            W, u = [], []
            for node, terms in local["terms"]:
                ix = nodes[node]
                patch = Patch.build(node, X[ix], terms)
                L = patch.design(X[ix])
                B = T.T @ (AA[ix].T @ L)
                D = L.T @ L + local["lam"] * np.eye(L.shape[1])
                C = cholesky(D, lower=True, check_finite=False)
                g = L.T @ residual[ix]
                W.append(solve_triangular(C, B.T, lower=True, check_finite=False))
                u.append(solve_triangular(C, g, lower=True, check_finite=False))
                parts.append((patch, ix, L, B, C, g))
            if parts:
                W = np.vstack(W)
                u = np.concatenate(u)
                S = H - W.T @ W
                dc = cho_solve((cholesky(S, lower=True, check_finite=False), True),
                               -W.T @ u, check_finite=False)
                c = c + dc
                residual = y - AA @ (T @ c)
                for patch, ix, L, B, C, g in parts:
                    patch.coefficients = cho_solve((C, True), g - B.T @ dc,
                                                    check_finite=False)
                    residual[ix] -= L @ patch.coefficients
                    self.patches.append(patch)
        self.coefficients = T @ c
        self.donor_recipe = donor_recipe
        self.donor_tree = None
        self.donor_cap = None
        self.donor_residual = None
        if donor_recipe is not None:
            r = donor_recipe
            D = donor.Donor(G, residual, seed, r["mode"], r["axes"], (r["k"],))
            self.donor_tree = D.tree
            self.donor_cap = D.caps[r["k"]]
            self.donor_residual = residual.copy()
        if not np.isfinite(self.coefficients).all() or not np.isfinite(residual).all():
            raise FloatingPointError("non-finite adaptive regression fit")

    def predict(self, X):
        G = self.geometry
        rec = self.recipe
        base = rec["base"]
        Q = G.transform(X)
        A = G.additive(X, Q, base["mode"])
        R = (_region_design(Q, base["splits"], base["slopes"], self.region_means)
             if base["regional"] else sp.csr_matrix((len(X), 0)))
        F = fine.build(G, Q, base["spaces"], base["level"], R)
        E = _projection_design(Q, self.projections)
        result = sp.hstack([A, F, E], format="csr") @ self.coefficients
        if self.patches:
            Z = field.coordinates(Q)
            nodes = field.partition(Q[1], self.local_splits)
            for patch in self.patches:
                a = nodes[patch.node]
                result[a] += patch.design(Z[a]) @ patch.coefficients
        if self.donor_recipe is not None:
            r = self.donor_recipe
            U, inv = donor_utils.groups(G.space(r["mode"], r["axes"],
                                               (1.,) * len(r["axes"]), Q))
            # final_query uses only the stored tree, never fits it again.
            class TreeView:
                tree = self.donor_tree
            (ds, ix), _ = donor.final_query(TreeView, U, r["k"])
            result += (r["amp"] * metric.mean_delta(
                ds, ix, self.donor_residual, r["k"], r["lam"], self.donor_cap))[inv]
        return result
