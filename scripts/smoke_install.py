"""Installed-package smoke test for primary structured tasks."""
import numpy as np
from cerm import CERMClassifier,CERMRegressor,__version__
from sklearn.datasets import load_iris,load_diabetes


def main():
    X,y=load_iris(return_X_y=True)
    for t in ((y>0).astype(int),y,np.column_stack([y>0,y>1]).astype(int)):
        m=CERMClassifier().fit(X,t)
        assert np.isfinite(m.predict_proba(X[:4])).all()
    X,y=load_diabetes(return_X_y=True)
    for loss in ("squared","huber","poisson"):
        assert np.isfinite(CERMRegressor(loss=loss).fit(X,y).predict(X[:4])).all()
    print(f"installed CERM {__version__} structured smoke test passed")


if __name__=="__main__":
    main()
