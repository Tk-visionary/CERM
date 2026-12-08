"""Stage201 wide-input and conditional residual distribution contracts."""
import pickle
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.metrics import log_loss
from threadpoolctl import threadpool_limits

from cerm import CERMRegressor as R, CERMClassifier as C
from cerm._internal.structured.highdim import WideReducer
from cerm._internal.structured.residual_distribution import ResidualDistribution


def sample(n=180,d=256,seed=201):
    rng=np.random.default_rng(seed)
    X=rng.normal(size=(n,d))
    f=2*X[:,-1]+.8*(X[:,-2]**2-1)+.3*X[:,-3]
    return rng,X,f


@pytest.mark.parametrize("kind",["squared","huber","quantile","multi_quantile",
                                 "poisson","gamma","tweedie","multioutput",
                                 "binary","multiclass","multilabel"])
def test_wide_all_tasks_and_serialization(kind):
    rng,X,f=sample()
    if kind in ("binary","multiclass","multilabel"):
        m=C(random_state=201)
        y=f>0 if kind=="binary" else np.digitize(f,[-1,1]) if kind=="multiclass" else np.c_[f>0,X[:,-2]>.2]
    elif kind=="multioutput":
        m=R(random_state=201);y=np.c_[f,X[:,-2]**2]
    else:
        m=R(loss=kind,random_state=201)
        y=np.exp(np.clip(f,-2,2)) if kind in ("poisson","gamma","tweedie") else f
    m.fit(X,y)
    d=m.fit_diagnostics_
    assert d["adapted_features"]==256
    assert 0<d["active_features"]<=64
    assert 255 in d["wide_screen"]["selected_axes"]
    assert len(d["wide_screen"]["selected_axes"])<=48
    p=m.predict_proba(X[:7]) if isinstance(m,C) else m.predict(X[:7])
    assert np.isfinite(p).all()
    new=pickle.loads(pickle.dumps(m))
    pp=new.predict_proba(X[:7]) if isinstance(m,C) else new.predict(X[:7])
    np.testing.assert_array_equal(pp,p)
    assert clone(m).get_params()==m.get_params()
    with pytest.raises(ValueError):m.predict(X[:7,:-1])


def test_wide_weights_typed_and_zero_weight_screen():
    rng,X,f=sample(d=80)
    df=pd.DataFrame(X,columns=[f"x{i}" for i in range(X.shape[1])])
    df["category"]=np.where(f>0,"a","b")
    df.loc[:4,"x79"]=np.nan
    w=rng.uniform(.1,2,len(f));w[:5]=0
    df.loc[:4,"category"]="zero-only"
    m=R().fit(df,f,sample_weight=w)
    ref=R().fit(df.iloc[5:],f[5:],sample_weight=w[5:])
    v=df.iloc[:10].copy();v.loc[0,"category"]="unseen"
    np.testing.assert_array_equal(m.predict(v),ref.predict(v))
    assert m.fit_diagnostics_["adapted_features"]>64
    assert m.fit_diagnostics_["active_features"]<=64
    assert "zero-only" not in m._input_adapter_.specs[-1][1]
    assert m.fit_diagnostics_["weighted"]


def test_dense_signal_projection_and_dimension_budget():
    rng=np.random.default_rng(20191)
    X=rng.normal(size=(1800,160))
    beta=rng.choice([-1.,1.],size=160)/np.sqrt(160)
    y=X@beta+rng.normal(size=len(X))*.1
    with threadpool_limits(limits=1):
        reducer=WideReducer(20191).fit(X[:1200],y[:1200,None])
        assert reducer.projection.shape[1]==1
        A=reducer.transform(X)
        assert A.shape[1]<=52
        assert reducer.projection_gain[0]>0
        # Direction is formed from omitted columns, not from chosen axes.
        omitted=X[:,reducer.omitted]@beta[reducer.omitted]
        assert abs(np.corrcoef(omitted[1200:],A[1200:,-1])[0,1])>.75
        manual=np.clip((X[1200:][...,reducer.omitted]-reducer.mean)/reducer.scale,-6,6)@reducer.projection
        np.testing.assert_allclose(A[1200:,-1:],manual,atol=1e-12)


def test_highdim_signal_beyond_prefix_and_binary_accuracy():
    rng,X,f=sample(n=900,d=512)
    y=f+.12*rng.normal(size=len(f))
    a,b=np.arange(600),np.arange(600,900)
    m=R(random_state=201).fit(X[a],y[a])
    assert np.mean((m.predict(X[b])-y[b])**2)<.35*np.mean((y[b]-y[a].mean())**2)
    c=C(random_state=201).fit(X[a],f[a]>0)
    p=c.predict_proba(X[b])
    prior=float(np.mean(f[a]>0))
    assert log_loss(f[b]>0,p)<.85*log_loss(f[b]>0,np.tile([1-prior,prior],(len(b),1)))
    np.testing.assert_allclose(p.sum(1),1.)


def test_lowdim_identity_keeps_all_coordinates_and_refit():
    _,X,f=sample(d=64)
    m=R().fit(X,f)
    assert m.fit_diagnostics_["active_features"]==64
    assert "wide_screen" not in m.fit_diagnostics_
    _,W,y=sample(d=128)
    m.fit(W,y)
    assert "wide_screen" in m.fit_diagnostics_
    m.fit(X,f)
    assert "wide_screen" not in m.fit_diagnostics_


def test_distribution_empirical_cdf_quantile_and_conformal_oracle():
    rng=np.random.default_rng(20111)
    A=rng.uniform(-1,1,(800,2));f=np.zeros(len(A))
    y=(.1+2*(A[:,0]>0))*rng.normal(size=len(A))
    d=ResidualDistribution(20111).fit(A,f,y)
    assert d.axis==0
    assert d.diagnostics["conditional"]
    G=d.group_ids(A[:20],f[:20]);t=np.array([-4.,-1.,0.,1.,4.])
    c=d.cdf(G,t)
    for i,g in enumerate(G):
        direct=(1-d.mix[g])*np.mean(d.global_residuals[:,None]<=t,axis=0)+d.mix[g]*np.mean(d.groups[g][:,None]<=t,axis=0)
        np.testing.assert_allclose(c[i],direct,atol=1e-15)
    q=d.quantiles(G,[.1,.5,.9])
    assert (np.diff(q,axis=1)>=0).all()
    assert np.all(d.cdf(G,q)>=np.array([.1,.5,.9])-1e-14)
    coverage=.9
    bounds=d._quantiles(np.array([.05,.95]))
    cg=d.cal_groups;r=d.cal_residuals
    scores=np.maximum.reduce([bounds[cg,0]-r,r-bounds[cg,1],np.zeros(len(r))])/d.scale[cg]
    k=int(np.ceil((len(scores)+1)*coverage))
    v=np.sort(scores)[k-1]*d.scale[G]
    expect=np.c_[bounds[G,0]-v,bounds[G,1]+v]
    np.testing.assert_allclose(d.interval(G,coverage),expect)
    assert np.isinf(d.interval(G,.999)).all()


def test_public_distribution_contract_and_refit_invalidation():
    rng=np.random.default_rng(20112)
    X=rng.uniform(-1,1,(700,3))
    y=2*X[:,0]+(.15+1.2*(X[:,1]>0))*rng.normal(size=len(X))
    m=R().fit(X[:200],y[:200])
    v=X[500:];old=m.predict(v)
    with pytest.raises(NotFittedError):m.predict_interval(v)
    m.calibrate_distribution(X[200:500],y[200:500])
    np.testing.assert_array_equal(m.predict(v),old)
    assert m.distribution_diagnostics_["reference_rows"]==150
    assert m.distribution_diagnostics_["conformal_rows"]==150
    grid=np.linspace(-10,10,31)
    r=m.predict_residual_cdf(v,grid)
    assert (np.diff(r,axis=1)>=-1e-15).all()
    np.testing.assert_allclose(m.predict_survival(v,grid),1-r)
    c=m.predict_distribution(v,grid)
    assert (np.diff(c,axis=1)>=-1e-15).all()
    assert (c[:,0]==0).all() and (c[:,-1]==1).all()
    q=m.predict_quantiles(v,[.9,.1,.5])
    assert (q[:,1]<=q[:,2]).all() and (q[:,2]<=q[:,0]).all()
    i=m.predict_interval(v,.9)
    assert i.shape==(len(v),2)
    assert (i[:,0]<=i[:,1]).all()
    assert np.mean((y[500:]>=i[:,0])&(y[500:]<=i[:,1]))>=.82
    new=pickle.loads(pickle.dumps(m))
    np.testing.assert_array_equal(new.predict_interval(v),i)
    for bad in (0,1,np.nan):
        with pytest.raises(ValueError):m.predict_interval(v,bad)
    with pytest.raises(ValueError):m.predict_quantiles(v,[0,.9])
    with pytest.raises(ValueError):m.predict_distribution(v,[np.nan])
    with pytest.raises(ValueError):m.calibrate_distribution(X[:30],y[:30])
    m.fit(X[:200],y[:200])
    with pytest.raises(NotFittedError):m.predict_survival(v)


def test_nonnegative_and_scalar_only_calibration():
    rng,X,f=sample(n=180,d=5)
    y=rng.poisson(np.exp(np.clip(f,-1,1)))
    m=R(loss="poisson").fit(X[:80],y[:80])
    m.calibrate_distribution(X[80:140],y[80:140],conditional=False)
    assert m.distribution_diagnostics_["conditional_axis"]==-2
    assert (m.predict_distribution(X[140:],[-2,-.1])==0).all()
    assert (m.predict_quantiles(X[140:])>=0).all()
    assert (m.predict_interval(X[140:],.999)[:,0]==0).all()
    assert np.isposinf(m.predict_interval(X[140:],.999)[:,1]).all()
    with pytest.raises(ValueError):m.calibrate_distribution(X[80:140],-np.ones(60))
    for m,t in [(R(),np.c_[f,f*f]),(R(loss="multi_quantile"),f)]:
        m.fit(X[:80],t[:80])
        with pytest.raises(ValueError,match="scalar"):
            m.calibrate_distribution(X[80:140],t[80:140])


def test_distribution_can_use_axis_omitted_by_point_predictor():
    rng=np.random.default_rng(20117)
    X=rng.normal(size=(2200,128))
    y=3*X[:,0]+(.05+1.2*(X[:,-1]>0))*rng.normal(size=len(X))
    m=R(random_state=20117).fit(X[:600],y[:600])
    # The variance-only feature is intentionally not required to survive
    # supervised mean screening. Distribution screening uses all columns.
    m.calibrate_distribution(X[600:1800],y[600:1800])
    assert m.distribution_diagnostics_["conditional_axis"]==127
    v=X[1800:];interval=m.predict_interval(v)
    width=interval[:,1]-interval[:,0]
    assert width[v[:,-1]>0].mean()>1.3*width[v[:,-1]<0].mean()
    assert np.mean((y[1800:]>=interval[:,0])&(y[1800:]<=interval[:,1]))>.8
