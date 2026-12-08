"""Versioned data-only model export, inference equivalence and format checks."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError

from cerm import CERMRegressor as R, CERMClassifier as C, load_portable
from cerm._portable.codec import canonical
from cerm._portable.exporter import snapshot


def data(n=520,d=6):
    rng=np.random.default_rng(20401)
    X=rng.normal(size=(n,d))
    f=.6*X[:,0]-.3*X[:,1]+.5*X[:,2]**2+.7*X[:,3]*X[:,4]
    y=f+rng.normal(size=n)*.3
    return rng,X,y


@pytest.mark.parametrize("kind",["squared","huber","quantile","multi_quantile","poisson",
                                 "gamma","tweedie","multioutput","histogram","fixed",
                                 "logistic","binary_weighted","multiclass","multilabel","constant"])
def test_portable_all_routes(kind,tmp_path):
    rng,X,y=data()
    a,b=np.arange(320),np.arange(320,520)
    w=None
    if kind in ("histogram","fixed","logistic","binary_weighted","multiclass","multilabel"):
        m=C(strategy=kind if kind in ("histogram","fixed","logistic") else "histogram")
        t=np.where(y>0,"positive","negative")
        if kind=="binary_weighted":w=rng.uniform(.2,2,len(a))
        if kind=="multiclass":t=np.array(["a","b","c"])[np.digitize(y,[-.5,.5])]
        if kind=="multilabel":t=np.c_[y>0,X[:,1]>0,X[:,2]>0]
    else:
        m=R(loss="squared" if kind in ("multioutput","constant") else kind)
        t=np.c_[y,y*y] if kind=="multioutput" else np.ones(len(y)) if kind=="constant" else np.exp(np.clip(y,-2,2)) if kind in ("poisson","gamma","tweedie") else y
    m.fit(X[a],t[a],sample_weight=w)
    p=tmp_path/"model.cerm"
    assert m.export(p)==p
    v=load_portable(p)
    V=X[b]
    np.testing.assert_array_equal(m.predict(V),v.predict(V))
    assert not hasattr(v,"fit")
    if isinstance(m,C):
        np.testing.assert_array_equal(m.predict_proba(V),v.predict_proba(V))
        np.testing.assert_array_equal(m.decision_function(V),v.decision_function(V))
        np.testing.assert_array_equal(m.classes_,v.classes_)
    # Deterministic serialization, independent of file path.
    q=tmp_path/"second.cerm";m.export(q)
    assert p.read_bytes()==q.read_bytes()
    assert v.n_features_in_==m.n_features_in_
    with pytest.raises(ValueError):v.predict(V[:,:-1])


@pytest.mark.parametrize("mode",["scalar","weighted","importance","vector","vector_importance","poisson"])
def test_portable_calibration_metadata(mode,tmp_path):
    rng,X,y=data(n=900,d=96)
    a,c,b=slice(0,300),slice(300,700),slice(700,None)
    vector=mode.startswith("vector")
    O=rng.normal(size=len(X))*.3
    E=np.exp(rng.uniform(-.5,.5,len(X)))
    w=np.exp(.2*X[:,0])
    Y=np.c_[y,y*y] if vector else y
    if vector:O=np.c_[O,2*O]
    if mode=="poisson":
        Y=rng.poisson(np.exp(np.clip(y,-2,2)+O)*E)
        m=R(loss="poisson")
    else:
        Y=Y+O
        m=R()
    train=dict(offset=O[a],exposure=E[a] if mode=="poisson" else None)
    cal=dict(offset=O[c],exposure=E[c] if mode=="poisson" else None)
    kw=dict(offset=O[b],exposure=E[b] if mode=="poisson" else None)
    importance="importance" in mode
    m.fit(X[a],Y[a],**train)
    m.calibrate_distribution(X[c],Y[c],sample_weight=None if mode in ("scalar","vector") else w[c],
                             weight_mode="importance" if importance else "reference",**cal)
    v=load_portable(m.export(tmp_path/"model.cerm"))
    V=X[b]
    np.testing.assert_array_equal(m.predict(V,**kw),v.predict(V,**kw))
    for method,args in [("predict_residual_cdf",()),("predict_survival",()),
                        ("predict_distribution",([-2.,0.,2.],)),("predict_quantiles",([.1,.5,.9],))]:
        np.testing.assert_array_equal(getattr(m,method)(V,*args,**kw),getattr(v,method)(V,*args,**kw))
    for simultaneous in (False,True):
        for coverage in (.8,.9,.9999):
            opts=dict(coverage=coverage,simultaneous=simultaneous,test_weight=w[b] if importance else None,**kw)
            np.testing.assert_array_equal(m.predict_interval(V,**opts),v.predict_interval(V,**opts))


def test_portable_typed_wide_and_unknowns(tmp_path):
    rng,X,y=data(n=450,d=90)
    df=pd.DataFrame(X,columns=[f"x{i}" for i in range(X.shape[1])])
    df["category"]=np.where(y>0,"a","b")
    df["nullable"]=pd.array(rng.integers(0,4,len(df)),dtype="Int64")
    df.loc[:12,"x0"]=np.nan;df.loc[:9,"nullable"]=pd.NA
    df.loc[:6,"category"]=None
    m=R(loss="huber").fit(df.iloc[:350],y[:350])
    v=load_portable(m.export(tmp_path/"model.cerm"))
    V=df.iloc[350:].copy()
    V.loc[350,"category"]="never seen";V.loc[351,"nullable"]=pd.NA
    np.testing.assert_array_equal(m.predict(V),v.predict(V))
    np.testing.assert_array_equal(v.feature_names_in_,m.feature_names_in_)
    with pytest.raises(ValueError):v.predict(V[V.columns[::-1]])


def test_portable_omitted_projection(tmp_path):
    rng=np.random.default_rng(20402);X=rng.normal(size=(1500,140))
    y=X@rng.choice([-1.,1.],140)/np.sqrt(140)+rng.normal(size=len(X))*.1
    m=R(loss="huber").fit(X[:1100],y[:1100])
    assert m.fit_diagnostics_["wide_screen"]["supervised_projections"]>0
    v=load_portable(m.export(tmp_path/"model.cerm"))
    np.testing.assert_array_equal(m.predict(X[1100:]),v.predict(X[1100:]))


def test_portable_inference_without_training_imports(tmp_path):
    _,X,y=data()
    m=R().fit(X[:350],y[:350])
    p=m.export(tmp_path/"m.cerm")
    x=tmp_path/"x.npy";pred=tmp_path/"p.npy"
    np.save(x,X[350:]);np.save(pred,m.predict(X[350:]))
    # Subprocess imports with an explicit blocker, not just sys.modules
    # inspection after the fact. Portable inference cannot import sklearn,
    # training implementation, native compilation, or legacy engine.
    code=r"""
import sys, importlib.abc
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        banned=('sklearn','cerm.structured','cerm.estimator','cerm.legacy',
                'cerm.fused_regression','cerm._portable.exporter',
                'cerm._internal.structured.model179','cerm._internal.structured.growth',
                'cerm._internal.structured.optimizers','cerm._internal.structured.kernels')
        if any(fullname==x or fullname.startswith(x+'.') for x in banned):
            raise ImportError('forbidden training import '+fullname)
sys.meta_path.insert(0,Block())
from cerm import load_portable
import numpy as np
m=load_portable(sys.argv[1])
np.testing.assert_array_equal(m.predict(np.load(sys.argv[2],allow_pickle=False)),
                              np.load(sys.argv[3],allow_pickle=False))
assert 'sklearn' not in sys.modules
assert 'cerm.structured' not in sys.modules
print('inference-only OK')
"""
    subprocess.run([sys.executable,"-c",code,str(p),str(x),str(pred)],check=True,
                   env=dict(os.environ,PATH=os.environ.get("PATH","")))


def mutate(p,fn):
    x=json.loads(p.read_bytes())
    fn(x)
    x["sha256"]=hashlib.sha256(canonical(x["state"])).hexdigest()
    p.write_bytes(canonical(x))


@pytest.mark.parametrize("kind",["checksum","version","unknown_engine","object_dtype","oversize_shape",
                                 "bad_recipe","bad_beta","extra_key","duplicate_key","bad_tree",
                                 "unknown_tag","nonfinite"])
def test_bad_portable_format_rejected(kind,tmp_path):
    _,X,y=data()
    m=R(loss="huber").fit(X,y)
    p=m.export(tmp_path/"m.cerm")
    if kind=="checksum":
        x=json.loads(p.read_bytes());x["state"]["loss"]="squared";p.write_bytes(canonical(x))
    elif kind=="duplicate_key":
        p.write_text('{"version":1,"version":1}')
    elif kind=="nonfinite":
        p.write_text('{"format":"cerm.structured.portable","version":1,"state":NaN,"sha256":"x"}')
    else:
        def change(x):
            s=x["state"]
            if kind=="version":x["version"]=2
            elif kind=="unknown_engine":s["engine"]="import arbitrary"
            elif kind=="object_dtype":s["beta"]["$array"]="O"
            elif kind=="oversize_shape":s["beta"]["shape"]=[2**60]
            elif kind=="bad_recipe":s["design"]["grammar"]["active"][0]=["hatshape",[],[],[],[],1.,2**40,[],[],1.]
            elif kind=="bad_beta":s["beta"]["shape"]=[1]
            elif kind=="extra_key":s["__class__"]="object"
            elif kind=="bad_tree":s["design"]["splits"]=[[0,0,.5,0,2]]
            elif kind=="unknown_tag":s["beta"]={"$code":"print('not executed')"}
        mutate(p,change)
    with pytest.raises(ValueError,match="Invalid portable model"):load_portable(p)


def test_portable_bad_distribution_and_unfitted(tmp_path):
    _,X,y=data()
    p=tmp_path/"m.cerm"
    with pytest.raises(NotFittedError):R().export(p)
    m=R().fit(X[:300],y[:300]);m.calibrate_distribution(X[300:450],y[300:450])
    m.export(p)
    mutate(p,lambda x:x["state"]["distribution"].update(axis=999999))
    with pytest.raises(ValueError):load_portable(p)
    m.fit(X[:300],y[:300])
    v=load_portable(m.export(p))
    with pytest.raises(ValueError,match="no calibrated"):v.predict_interval(X[450:])
    assert "distribution" not in snapshot(m)


def test_portable_does_not_persist_training_design_or_optimizer_state(tmp_path):
    _,X,y=data()
    m=R().fit(X,y)
    s=snapshot(m)
    assert s["engine"]=="regional"
    assert not {"X","Y","A","audit","snapshot","timing","optimizer","rng"}&set(s)
    p=m.export(tmp_path/"m.cerm")
    x=json.loads(p.read_bytes())
    assert x["format"]=="cerm.structured.portable" and x["version"]==1
    assert "state" in x and "sha256" in x
    assert Path(p).is_file()


def test_inference_only_runtime_archive(tmp_path):
    from zipfile import ZipFile
    root=Path(__file__).resolve().parents[1]
    script=root/"scripts"/"build_portable_runtime.py"
    archive=tmp_path/"runtime.zip"
    subprocess.run([sys.executable,str(script),str(archive)],check=True)
    second=tmp_path/"runtime2.zip"
    subprocess.run([sys.executable,str(script),str(second)],check=True)
    assert archive.read_bytes()==second.read_bytes()
    with ZipFile(archive) as z:
        names=z.namelist()
        assert "cerm/_portable/runtime.py" in names
        assert "cerm/structured.py" not in names
        assert "cerm/_portable/exporter.py" not in names
        assert "cerm/estimator.py" not in names
        assert all(not n.endswith((".so",".c",".cpp",".pkl")) for n in names)
        assert "LICENSE" in names
    _,X,y=data()
    m=C().fit(X[:320],np.where(y[:320]>0,"yes","no"))
    p=m.export(tmp_path/"model.cerm")
    x=tmp_path/"X.npy";ref=tmp_path/"p.npy"
    np.save(x,X[320:]);np.save(ref,m.predict_proba(X[320:]))
    code="""
import cerm,sys,numpy as np
assert '.zip/' in cerm.__file__
assert cerm.__all__ == ['__version__','show_versions','load_portable']
m=cerm.load_portable(sys.argv[1])
np.testing.assert_array_equal(m.predict_proba(np.load(sys.argv[2])),
                              np.load(sys.argv[3]))
assert 'sklearn' not in sys.modules
assert 'cerm.structured' not in sys.modules
assert not hasattr(cerm,'CERMClassifier')
"""
    subprocess.run([sys.executable,"-c",code,str(p),str(x),str(ref)],cwd=tmp_path,
                   env=dict(os.environ,PYTHONPATH=str(archive)),check=True)


def test_all_frozen_recipe_primitives():
    from cerm._portable.primitives import root_eval, eval_rec, coordinate
    from cerm._portable.validation import recipe
    from cerm._internal.structured.growth import Recipes
    from cerm._internal.structured.regional import eval_rec as train_eval, localcoords
    from cerm._internal.structured.discovery import coordinate as train_coordinate
    rng=np.random.default_rng(20405);X=rng.normal(size=(70,3))
    g=Recipes(X);C0=g.coords(X);C=localcoords(C0)
    w=np.array([.2,.5,-.4]);kn=np.linspace(-2,2,7);c=rng.normal(size=5)
    root=[("one",),("raw",0),("rank",1),("hinge",0,.5),("quad",0,2),
          ("tensor",0,0,1,5,rng.normal(size=25),.2,.4),
          ("tensor",1,1,2,5,rng.normal(size=25),.2,.4),
          ("proj",0,w,kn,c,.2,.4),("proj",1,w,kn,c,.2,.4)]
    for r in root:
        recipe(r,3,root=True)
        np.testing.assert_array_equal(root_eval(C0,r),g.eval(C0,r))
    rs=(("raw",0),("root_atom",root[-1]),("quad",1,2))
    mu=np.array([.2,.1,.3]);sd=np.array([.4,.8,.6]);mean=np.full(5,.2)
    hat=("hatshape",rs,mu,sd,w,.5,5,mean,c,3.)
    parent=("parenthat",(rs[0],.2,.4),*hat[1:])
    perturb=("perturb",rs,mu,sd,w,-w,.1,.2,2,.3,.5,4.)
    u=(rs[0],.2,.4);v=(rs[1],.3,.8)
    span=("vspan",(("u",u,5,mean),("t",u,v,5,np.full(25,.04)),
                   ("k",(u,v),rng.normal(size=(4,2)),.3,np.zeros(4))),
          (c,rng.normal(size=25),rng.normal(size=4)),4.)
    local=[*root[:7],("rawhinge",2,.1),("rawquad",1,2),hat,parent,
           ("shape",0,(w,),(kn,),5,c,.2,.4,8.),
           ("shape",1,(w,-w),(kn,kn),5,rng.normal(size=25),.2,.4,8.),
           ("vshape",rs,mu,sd,w,5,c,4.),perturb,
           ("perturbspan",(perturb,),np.array([.3]),4.),span,
           ("vproduct",(*u,mean),(*v,mean),5,c,-c,4.)]
    for r in local:
        recipe(r,3)
        np.testing.assert_array_equal(eval_rec(C,r),train_eval(C,r))
    r=("root_atom",root[-1]);recipe(r,3)
    np.testing.assert_array_equal(coordinate(C,r),train_coordinate(C,r))
