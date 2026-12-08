"""Installed-package smoke test for structured tasks and portable deployment."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from cerm import CERMClassifier, CERMRegressor, __version__, load_portable
from sklearn.datasets import load_iris, load_diabetes


def main(runtime=None):
    X,y=load_iris(return_X_y=True)
    with tempfile.TemporaryDirectory(prefix="cerm-smoke-") as tmp:
        d=Path(tmp)
        cases=[(CERMClassifier(),X,t) for t in
               ((y>0).astype(int),y,np.column_stack([y>0,y>1]).astype(int))]
        X,y=load_diabetes(return_X_y=True)
        cases.extend((CERMRegressor(loss=loss),X,y) for loss in ("squared","huber","poisson"))
        for i,(m,X,y) in enumerate(cases):
            m.fit(X,y)
            pred=m.predict(X[:4])
            assert np.isfinite(pred).all()
            p=m.export(d/f"model{i}.cerm")
            np.testing.assert_array_equal(load_portable(p).predict(X[:4]),pred)
            np.save(d/f"x{i}.npy",X[:4])
            np.save(d/f"y{i}.npy",pred)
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
