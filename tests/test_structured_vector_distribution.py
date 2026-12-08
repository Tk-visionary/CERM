"""Stage202 shared vector residuals and weighted conformal rank oracles."""
import pickle
import numpy as np
import pytest
from sklearn.exceptions import NotFittedError
from cerm import CERMRegressor as R
from cerm._internal.structured.vector_distribution import (
    VectorResidualDistribution, WeightedECDF, score_rank,
)


def sample(seed=20201,n=900):
    rng=np.random.default_rng(seed)
    X=rng.uniform(-1,1,(n,4))
    z=rng.normal(size=(n,3))
    e=np.column_stack([z[:,0],.7*z[:,0]+.7*z[:,1],z[:,2]])
    noise=(.15+1.4*(X[:,2]>0))[:,None]*e
    F=np.c_[2*X[:,0],3*X[:,1],10*(X[:,0]+X[:,1])]
    noise[:,2]*=10
    return X,F,F+noise


def test_weighted_ecdf_exact_support_ties_and_zero():
    v=np.array([-10.,-2.,-2.,0.,3.,8.])
    w=np.array([0.,1.,2.,3.,4.,0.])
    d=WeightedECDF(v,w)
    t=np.array([-10.,-2.,-.1,0.,2.,3.,8.])
    expect=(w[:,None]*(v[:,None]<=t)).sum(0)/w.sum()
    np.testing.assert_allclose(d.cdf(t),expect,atol=1e-15)
    np.testing.assert_array_equal(d.quantiles([0,.1,.3,.31,.6,.99,1]),[-2,-2,-2,0,0,3,3])
    np.testing.assert_array_equal(d.cdf(t),WeightedECDF(v,100*w).cdf(t))


@pytest.mark.parametrize("c",[.5,.8,.9,.95,.999])
def test_weighted_rank_oracle(c):
    rng=np.random.default_rng(20202)
    scores=np.round(rng.uniform(0,4,37),1)
    w=rng.uniform(0,3,len(scores));w[:4]=0
    test=np.array([.01,.5,2.,20.,1000.])
    def oracle(t):
        s=np.r_[scores,np.inf];v=np.r_[w,t]
        o=np.argsort(s)
        return s[o[np.searchsorted(np.cumsum(v[o]),c*v.sum(),side="left")]]
    expected=np.array([oracle(t) for t in test])
    np.testing.assert_array_equal(score_rank(scores,c,w,test),expected)
    np.testing.assert_array_equal(score_rank(scores,c,w*10,test*10),expected)
    ones=np.ones(len(scores))
    np.testing.assert_array_equal(score_rank(scores,c,ones,np.ones(3)),
                                  np.full(3,score_rank(scores,c)))
    assert np.isinf(score_rank(scores,c,np.zeros(len(scores)),test)).all()


@pytest.mark.parametrize("mode",["reference","importance"])
def test_vector_cdf_intervals_against_direct_oracles(mode):
    X,F,Y=sample()
    w=np.exp(X[:,0]);w[:15]=0
    d=VectorResidualDistribution(20201,weight_mode=mode).fit(X,F,Y,w)
    assert d.axis==2 and d.n_outputs==3
    assert d.diagnostics["conditional"]
    a,b=np.split(np.random.default_rng(20201+20191).permutation(len(Y)),[len(Y)//2])
    a=a[w[a]>0];rr=Y[a]-F[a];gref=d.group_ids(X[a],F[a])
    g=d.group_ids(X[:12],F[:12]);t=np.array([[-2.,0.,2.],[-2.,0.,2.],[-20.,0.,20.]])
    actual=d.cdf(g,t)
    for i,h in enumerate(g):
        mask=gref==h
        for j in range(3):
            glob=np.average(rr[:,j,None]<=t[j],axis=0,weights=w[a])
            loc=np.average(rr[mask,j,None]<=t[j],axis=0,weights=w[a][mask])
            np.testing.assert_allclose(actual[i,j],(1-d.mix[h])*glob+d.mix[h]*loc,atol=1e-14)
    q=d.quantiles(g,[.1,.5,.9])
    assert (np.diff(q,axis=-1)>=0).all()
    assert (d.cdf(g,q)>=np.array([.1,.5,.9])-1e-14).all()
    c=.9;bounds=d._quantiles(np.array([.05,.95]))
    r=Y[b]-F[b];cg=d.group_ids(X[b],F[b])
    scores=np.maximum.reduce([bounds[cg,:,0]-r,r-bounds[cg,:,1],np.zeros_like(r)])/d.scale[cg]
    tw=np.exp(X[:12,0]) if mode=="importance" else None
    for joint in (False,True):
        s=scores.max(axis=1) if joint else scores
        if s.ndim==1:s=s[:,None]
        if tw is None:
            inflation=np.sort(s,axis=0)[int(np.ceil((len(b)+1)*c))-1]
        else:
            inflation=[]
            for t0 in tw:
                row=[]
                for j in range(s.shape[1]):
                    z=np.r_[s[:,j],np.inf];v=np.r_[w[b],t0]
                    o=np.argsort(z);row.append(z[o[np.searchsorted(np.cumsum(v[o]),c*v.sum())]])
                inflation.append(row)
            inflation=np.asarray(inflation)
        width=inflation*d.scale[g]
        expected=np.stack([bounds[g,:,0]-width,bounds[g,:,1]+width],axis=-1)
        np.testing.assert_allclose(d.interval(g,c,simultaneous=joint,test_weight=tw),expected)
    marginal=d.interval(g,c,test_weight=tw)
    joint=d.interval(g,c,simultaneous=True,test_weight=tw)
    assert (joint[:,:,0]<=marginal[:,:,0]).all()
    assert (joint[:,:,1]>=marginal[:,:,1]).all()


def test_reference_fit_does_not_use_conformal_labels_or_weights():
    X,F,Y=sample();w=np.exp(X[:,0])
    a,b=np.split(np.random.default_rng(20201+20191).permutation(len(Y)),[len(Y)//2])
    d=VectorResidualDistribution(20201).fit(X,F,Y,w)
    yy=Y.copy();yy[b]+=999.;ww=w.copy();ww[b]=0.
    z=VectorResidualDistribution(20201).fit(X,F,yy,ww)
    assert d.axis==z.axis
    np.testing.assert_array_equal(d.cuts,z.cuts)
    np.testing.assert_array_equal(d.scale,z.scale)
    np.testing.assert_array_equal(d.thresholds,z.thresholds)
    np.testing.assert_array_equal(d._quantiles(np.array([.1,.5,.9])),z._quantiles(np.array([.1,.5,.9])))
    assert len(z.cal_residuals)==len(b)
    assert z.cal_weight is None
    assert (z.interval(np.zeros(2,dtype=int),.9)[:,:,1]>d.interval(np.zeros(2,dtype=int),.9)[:,:,1]).all()


@pytest.mark.parametrize("mode",["reference","importance"])
@pytest.mark.parametrize("scalar",[False,True])
def test_public_distribution_shapes_refit_and_pickle(mode,scalar):
    X,_,Y=sample()
    y=Y[:,0] if scalar else Y
    m=R(random_state=20201).fit(X[:300],y[:300])
    v=X[700:];old=m.predict(v)
    w=np.exp(X[300:700,0]);w[:10]=0.
    with pytest.raises(NotFittedError):m.predict_interval(v)
    m.calibrate_distribution(X[300:700],y[300:700],sample_weight=w,weight_mode=mode)
    np.testing.assert_array_equal(m.predict(v),old)
    tw=np.exp(v[:,0]) if mode=="importance" else None
    shape=(len(v),) if scalar else (len(v),3)
    p=m.predict_interval(v,simultaneous=True,test_weight=tw)
    assert p.shape==shape+(2,)
    q=m.predict_quantiles(v,[.9,.1,.5])
    assert q.shape==shape+(3,)
    assert (q[...,1]<=q[...,2]).all() and (q[...,2]<=q[...,0]).all()
    c=m.predict_distribution(v,[-100.,0.,100.])
    assert c.shape==shape+(3,) and (np.diff(c,axis=-1)>=0).all()
    if not scalar:
        grids=np.array([[-1.,2.],[-3.,4.],[-10.,20.]])
        assert m.predict_distribution(v,grids).shape==(len(v),3,2)
    r=m.predict_residual_cdf(v)
    assert r.shape==shape+(101,)
    np.testing.assert_array_equal(m.predict_survival(v),1-r)
    new=pickle.loads(pickle.dumps(m))
    np.testing.assert_array_equal(new.predict_interval(v,simultaneous=True,test_weight=tw),p)
    if mode=="importance":
        with pytest.raises(ValueError,match="requires test_weight"):m.predict_interval(v)
        for bad in (0.,-1.,np.nan,np.ones(len(v)-1)):
            with pytest.raises(ValueError):m.predict_interval(v,test_weight=bad)
        assert np.isinf(m.predict_interval(v,test_weight=1e100)).all()
    else:
        with pytest.raises(ValueError,match="only used"):m.predict_interval(v,test_weight=1.)
    m.fit(X[:300],y[:300])
    with pytest.raises(NotFittedError):m.predict_interval(v)


def test_scalar_constant_weights_exact_and_dispatch_independence():
    X,_,Y=sample()
    y=Y[:,0];m=R(random_state=20201).fit(X[:300],y[:300])
    x0,y0=X[300:700],y[300:700];v=X[700:]
    m.calibrate_distribution(x0,y0)
    old=[m.predict_interval(v),m.predict_quantiles(v),m.predict_survival(v)]
    a,b=np.split(np.random.default_rng(20201+20191).permutation(len(y0)),[len(y0)//2])
    w=np.ones(len(y0))*7
    w[b]=np.linspace(0,3,len(b))
    for ww in (np.ones(len(y0)),np.full(len(y0),7.),w):
        m.calibrate_distribution(x0,y0,sample_weight=ww)
        new=[m.predict_interval(v),m.predict_quantiles(v),m.predict_survival(v)]
        for x,z in zip(old,new):np.testing.assert_array_equal(x,z)


def test_weighted_positive_support_invalid_and_zero_cal_mass():
    X,F,Y=sample()
    a,b=np.split(np.random.default_rng(20201+20191).permutation(len(Y)),[len(Y)//2])
    w=np.ones(len(Y));w[b]=0.
    d=VectorResidualDistribution(20201,weight_mode="importance").fit(X,F,Y,w)
    assert d.diagnostics["conformal_effective_rows"]==0
    assert np.isinf(d.interval(np.zeros(4,dtype=int),.9,test_weight=1.,simultaneous=True)).all()
    m=R().fit(X[:300],Y[:300])
    for ww in (np.zeros(400),np.full(400,-1.),np.ones(399),np.full(400,np.inf)):
        with pytest.raises(ValueError,match="sample_weight"):
            m.calibrate_distribution(X[300:700],Y[300:700],sample_weight=ww)
    with pytest.raises(ValueError,match="weight_mode"):
        m.calibrate_distribution(X[300:700],Y[300:700],weight_mode="bad")
    with pytest.raises(ValueError,match="requires sample_weight"):
        m.calibrate_distribution(X[300:700],Y[300:700],weight_mode="importance")
    w=np.zeros(400);w[:5]=1.
    with pytest.raises(ValueError,match="reference"):
        m.calibrate_distribution(X[300:700],Y[300:700],sample_weight=w)
    with pytest.raises(ValueError):
        m.calibrate_distribution(X[300:700],Y[300:700,0])


def test_nonnegative_weighted_distribution():
    X,_,Y=sample();y=np.exp(np.clip(Y[:,0],-1.,1.))
    m=R(loss="gamma").fit(X[:300],y[:300])
    m.calibrate_distribution(X[300:700],y[300:700],sample_weight=np.exp(X[300:700,0]))
    v=X[700:]
    assert (m.predict_distribution(v,[-2.,-.1])==0).all()
    assert (m.predict_quantiles(v)>=0).all()
    assert (m.predict_interval(v,.999)[:,0]==0).all()
