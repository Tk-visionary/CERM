"""Train-only numeric/categorical adapter for the structured family.

Finite numeric input is left unchanged. Missing numeric entries get a
training median and an indicator if missingness was observed in training.
Categorical columns use bounded frequency-selected one-hot levels, plus
other and missing states. No target encoding or inference-time fitting.
"""
import numpy as np
import pandas as pd


def categorical_mask(X):
    if isinstance(X,pd.DataFrame):
        if not X.columns.is_unique:
            raise ValueError("Duplicate feature column names are not supported")
        return tuple(not pd.api.types.is_numeric_dtype(t) for t in X.dtypes)
    return None


def numeric_column(x):
    # Handles numpy NaN, pandas NA and nullable numeric extension columns.
    return pd.to_numeric(pd.Series(x), errors="raise").to_numpy(dtype=float,na_value=np.nan)


class InputAdapter:
    def __init__(self, max_categories=16):
        self.max_categories = max_categories

    def fit_transform(self, X, mask=None):
        self.specs = None
        if mask is None or not any(mask):
            try:
                a = np.asarray(X,dtype=float)
            except (TypeError,ValueError):
                a = None
            if a is not None and np.isfinite(a).all():
                self.width = a.shape[1]
                self.identity = True
                self.medians = np.median(a,axis=0)
                return a
        self.identity = False
        self.specs = []
        parts = []
        width = 0
        for j in range(X.shape[1]):
            z = X[:,j]
            iscat = mask is not None and mask[j]
            if not iscat:
                try:
                    v = numeric_column(z)
                except (TypeError,ValueError):
                    if mask is not None:
                        raise ValueError(f"Numeric feature {j} contains a nonnumeric value")
                    iscat = True
            if iscat:
                # Stable frequency order; unknowns are not assigned an
                # arbitrary ordinal distance in the structured grammar.
                try:
                    codes, levels = pd.factorize(z,sort=False)
                except TypeError as exc:
                    raise ValueError("Categorical features must contain hashable scalar values") from exc
                counts = np.bincount(codes[codes>=0],minlength=len(levels))
                order = np.argsort(-counts,kind="stable")[:self.max_categories]
                chosen = list(np.asarray(levels,dtype=object)[order])
                self.specs.append(("category",chosen))
                width += len(chosen)+2
                if width>64:
                    raise ValueError("Structured adaptive estimators currently support at most 64 adapted features")
                parts.append(self._cat(z,chosen))
            else:
                if np.isinf(v).any():
                    raise ValueError("Numeric features cannot contain infinity")
                missing = np.isnan(v)
                med = float(np.median(v[~missing])) if (~missing).any() else 0.
                flag = bool(missing.any())
                self.specs.append(("numeric",med,flag))
                width += 1+int(flag)
                if width>64:
                    raise ValueError("Structured adaptive estimators currently support at most 64 adapted features")
                parts.append(self._num(v,med,flag))
        a = np.column_stack(parts)
        self.width = a.shape[1]
        return a

    @staticmethod
    def _num(v,med,flag):
        if np.isinf(v).any():
            raise ValueError("Numeric features cannot contain infinity")
        missing = np.isnan(v)
        z = np.where(missing,med,v)
        return np.column_stack([z,missing]) if flag else z[:,None]

    @staticmethod
    def _cat(z,levels):
        code = pd.Index(levels,dtype=object).get_indexer(np.asarray(z,dtype=object))
        missing = np.asarray(pd.isna(z),dtype=bool)
        cols = [(code==i) for i in range(len(levels))]
        cols.extend([(code<0)&~missing,missing])
        return np.column_stack(cols).astype(float)

    def transform(self,X):
        if self.identity:
            a = np.asarray(X,dtype=float)
            if np.isinf(a).any():
                raise ValueError("Numeric features cannot contain infinity")
            if np.isnan(a).any():
                return np.where(np.isnan(a),self.medians,a)
            return a
        parts=[]
        for j,s in enumerate(self.specs):
            if s[0]=="numeric":
                parts.append(self._num(numeric_column(X[:,j]),s[1],s[2]))
            else:
                parts.append(self._cat(X[:,j],s[1]))
        return np.column_stack(parts)
