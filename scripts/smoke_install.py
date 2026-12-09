"""Installed-package smoke test for structured tasks and portable deployment."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from cerm import CERMClassifier, CERMRegressor, __version__, load_portable
from sklearn.datasets import load_iris, load_diabetes, make_classification


def main(runtime=None):
    X,y=load_iris(return_X_y=True)
    with tempfile.TemporaryDirectory(prefix="cerm-smoke-") as tmp:
        d=Path(tmp)
        cases=[(CERMClassifier(),X,t) for t in
               ((y>0).astype(int),y,np.column_stack([y>0,y>1]).astype(int))]
        X,y=load_diabetes(return_X_y=True)
        cases.extend((CERMRegressor(loss=loss),X,y) for loss in ("squared","huber","poisson"))
        X,y=make_classification(n_samples=420,n_features=8,n_informative=5,
                               n_classes=3,random_state=10)
        cases.append((CERMClassifier(random_state=19),X,y))
        for i,(m,X,y) in enumerate(cases):
            if i==len(cases)-1:
                saved={k:os.environ.get(k) for k in
                       ("CERM_MULTICLASS_227","CERM_PERTURBATION_PYTHON")}
                try:
                    os.environ.update(CERM_MULTICLASS_227="1",CERM_PERTURBATION_PYTHON="1")
                    m.fit(X,y)
                finally:
                    for k,v in saved.items():
                        if v is None:os.environ.pop(k,None)
                        else:os.environ[k]=v
                assert m.fit_diagnostics_["multiclass_structure"]=="227_mixture"
            else:
                m.fit(X,y)
            pred=m.predict(X[:4])
            assert np.isfinite(pred).all()
            p=m.export(d/f"model{i}.cerm")
            np.testing.assert_array_equal(load_portable(p).predict(X[:4]),pred)
            np.save(d/f"x{i}.npy",X[:4])
            np.save(d/f"y{i}.npy",pred)
            if hasattr(m,"predict_proba"):
                proba=m.predict_proba(X[:4])
                np.testing.assert_allclose(load_portable(p).predict_proba(X[:4]),proba,
                                           atol=1e-10,rtol=1e-10)
                np.save(d/f"p{i}.npy",proba)
        if runtime is not None:
            code="""import cerm,sys,numpy as np
from pathlib import Path
assert '.zip/' in cerm.__file__
d=Path(sys.argv[1])
for p in sorted(d.glob('model*.cerm')):
 i=p.stem.removeprefix('model')
 m=cerm.load_portable(p)
 np.testing.assert_allclose(m.predict(np.load(d/f'x{i}.npy',allow_pickle=False)),
                           np.load(d/f'y{i}.npy',allow_pickle=False),rtol=1e-12,atol=1e-12)
 if (d/f'p{i}.npy').exists():
  np.testing.assert_allclose(m.predict_proba(np.load(d/f'x{i}.npy',allow_pickle=False)),
                             np.load(d/f'p{i}.npy',allow_pickle=False),rtol=1e-10,atol=1e-10)
assert 'sklearn' not in sys.modules
assert not hasattr(cerm,'CERMClassifier')
"""
            subprocess.run([sys.executable,"-c",code,str(d)],cwd=d,check=True,
                           env=dict(os.environ,PYTHONPATH=str(Path(runtime).resolve())))
    print(f"installed CERM {__version__} structured smoke test passed")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime",type=Path)
    main(parser.parse_args().runtime)
