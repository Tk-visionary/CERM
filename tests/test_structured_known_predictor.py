"""Stage203 fixed predictor and exposure contracts."""
import pickle
import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize
from sklearn.metrics import r2_score, mean_pinball_loss
from sklearn.exceptions import NotFittedError
from threadpoolctl import threadpool_limits

from cerm import CERMRegressor as R
from cerm._internal.structured.known_predictor import prepare_regression
from cerm._internal.structured.losses import TweedieLoss
from cerm._internal.structured.generalized_head import fit_head


def data(n=180,d=5,seed=20301):
    rng=np.random.default_rng(seed)
    X=rng.normal(size=(n,d))
    f=.65*X[:,-1]-.4*X[:,-2]+.3*X[:,0]*X[:,1]
    offset=rng.normal(size=n)*.6
    exposure=np.exp(rng.uniform(-1.5,1.5,n))
    w=rng.uniform(.2,2,n)
    return rng,X,f,offset,exposure,w


@pytest.mark.parametrize("power",[1.,1.000001,1.25,1.5,1.999999,2.])
def test_log_link_transform_objective_derivatives_and_solver(power):
    rng=np.random.default_rng(20302)
    n,p=120,6
    A=np.c_[np.ones(n),rng.normal(size=(n,p-1))]
    eta=A@rng.normal(size=p)*.3
    o=rng.normal(size=n)*.8
    exposure=np.exp(rng.normal(size=n)) if power==1 else None
    shift=o if exposure is None else o+np.log(exposure)
    mu=np.exp(eta+shift)
    y=rng.gamma(2.,mu/2) if power==2 else rng.poisson(mu).astype(float)
    w=rng.uniform(.2,2,n)
    loss=TweedieLoss(power)
    name="poisson" if power==1 else "gamma" if power==2 else "tweedie"
    t,v=prepare_regression(name,y,w,o,exposure,power)
    pen=np.full(p,.5);pen[0]=1e-6
    beta=rng.normal(size=p)*.2
    # Pointwise score and curvature agree after exact target/weight
    # transformation; objective values can differ by a constant.
    r,h=loss.newton_terms(y,A@beta+shift)
    rt,ht=loss.newton_terms(t,A@beta)
    np.testing.assert_allclose(w*r,v*rt,atol=1e-10,rtol=1e-10)
    np.testing.assert_allclose(w*h,v*ht,atol=1e-10,rtol=1e-10)
    def direct(b):
        f=A@b+shift
        r,_=loss.newton_terms(y,f)
        return float(w@loss.pointwise(y,f)+.5*(pen*b)@b),-A.T@(w*r)+pen*b
    def transformed(b):
        return float(v@loss.pointwise(t,A@b)+.5*(pen*b)@b)
    np.testing.assert_allclose(direct(beta)[0]-direct(np.zeros(p))[0],
                               transformed(beta)-transformed(np.zeros(p)),rtol=1e-9,atol=1e-9)
    with threadpool_limits(limits=1):
        b,d=fit_head(loss,A,t,pen,v)
        assert d["converged"]
        ref=minimize(direct,np.zeros(p),jac=True,method="BFGS",options={"gtol":1e-8})
        val,g=direct(b)
        np.testing.assert_allclose(val,ref.fun,rtol=1e-9,atol=1e-8)
        assert np.max(abs(g))<1e-4


@pytest.mark.parametrize("name",["squared","huber","quantile","multi_quantile","multioutput"])
@pytest.mark.parametrize("weighted",[False,True])
def test_identity_offset_matches_adjusted_target(name,weighted):
    rng,X,f,o,e,w=data()
    y=f+rng.normal(size=len(f))*.3
    if name=="multioutput":
        y=np.c_[y,2*f+X[:,1]]
        o=np.c_[o,2*o]
    total=y+o
    weights=w if weighted else None
    if weighted:
        weights[:5]=0
    loss="squared" if name=="multioutput" else name
    a=R(loss=loss,random_state=20301).fit(X,total,sample_weight=weights,offset=o)
    b=R(loss=loss,random_state=20301).fit(X,total-o,sample_weight=weights)
    base=a.predict(X[:20])
    np.testing.assert_array_equal(base,b.predict(X[:20]))
    expected=base+o[:20,None] if name=="multi_quantile" else base+o[:20]
    np.testing.assert_array_equal(a.predict(X[:20],offset=o[:20]),expected)
    assert a.fit_diagnostics_["offset_used"] and not a.fit_diagnostics_["exposure_used"]
    if name=="multi_quantile":
        q=a.predict(X,offset=o)
        want=-np.mean([mean_pinball_loss(total,q[:,j],alpha=t,sample_weight=weights)
                      for j,t in enumerate(a._quantiles_)])
    else:
        want=r2_score(total,a.predict(X,offset=o),sample_weight=weights)
    np.testing.assert_allclose(a.score(X,total,sample_weight=weights,offset=o),want)
    assert (a.predict(X[:8],offset=3.)==a.predict(X[:8])+3.).all()
    np.testing.assert_array_equal(a.predict(X[:8],offset=o[:8]),
                                  pickle.loads(pickle.dumps(a)).predict(X[:8],offset=o[:8]))


@pytest.mark.parametrize("name,power",[("poisson",1),("gamma",2),("tweedie",1.5),("tweedie",1),("tweedie",2)])
def test_log_link_public_transformation_and_prediction(name,power):
    rng,X,f,o,e,w=data()
    exposure=e if name=="poisson" else None
    shift=o if exposure is None else o+np.log(exposure)
    scale=np.exp(shift)
    mu=scale*np.exp(f)
    y=rng.gamma(3,mu/3) if power==2 else rng.poisson(mu).astype(float)
    w[:8]=0
    a=R(loss=name,tweedie_power=power,random_state=20303).fit(X,y,sample_weight=w,offset=o,exposure=exposure)
    b=R(loss=name,tweedie_power=power,random_state=20303).fit(X,y/scale,sample_weight=w*scale**(2-power))
    rate=a.predict(X[:20])
    np.testing.assert_allclose(rate,b.predict(X[:20]),atol=1e-12,rtol=1e-10)
    p=a.predict(X[:20],offset=o[:20],exposure=None if exposure is None else exposure[:20])
    np.testing.assert_allclose(p,rate*scale[:20],rtol=1e-13)
    assert a.fit_diagnostics_["effective_sample_weighted"]
    assert a.fit_diagnostics_["offset_used"]
    assert a.fit_diagnostics_["exposure_used"]==(exposure is not None)
    np.testing.assert_array_equal(p,pickle.loads(pickle.dumps(a)).predict(
        X[:20],offset=o[:20],exposure=None if exposure is None else exposure[:20]))
    assert a._engine_.beta.shape==b._engine_.beta.shape
    # The fitted model holds no train-row offsets/exposure arrays.
    assert not hasattr(a,"offset_") and not hasattr(a,"exposure_")


@pytest.mark.parametrize("name",["squared","poisson","gamma","tweedie","huber","quantile","multi_quantile"])
def test_neutral_metadata_preserves_fit(name):
    rng,X,f,o,e,w=data(n=100)
    y=np.exp(f) if name in ("poisson","gamma","tweedie") else f
    a=R(loss=name).fit(X,y)
    b=R(loss=name).fit(X,y,offset=0.,exposure=1. if name=="poisson" else None)
    np.testing.assert_array_equal(a.predict(X),b.predict(X))
    assert a.fit_diagnostics_["engine"]==b.fit_diagnostics_["engine"]
    np.testing.assert_array_equal(a.predict(X),a.predict(X,offset=0.,exposure=1. if name=="poisson" else None))


def test_highdim_weighted_poisson_metadata_before_screen():
    rng,X,f,o,e,w=data(n=400,d=128)
    # Exposure and offset determine a nuisance signal that should be
    # removed from the target before wide supervised screening.
    o=2*X[:,0]
    e=np.exp(np.clip(X[:,1],-2,2))
    y=np.exp(f+o)*e
    w[:10]=0
    df=pd.DataFrame(X,columns=[f"x{j}" for j in range(X.shape[1])])
    df["cat"]=np.where(f>0,"a","b")
    df.loc[:4,"x0"]=np.nan
    s=np.exp(o+np.log(e))
    a=R(loss="poisson").fit(df,y,sample_weight=w,offset=o,exposure=e)
    b=R(loss="poisson").fit(df,y/s,sample_weight=w*s)
    da,db=a.fit_diagnostics_["wide_screen"],b.fit_diagnostics_["wide_screen"]
    for key in ("selected_axes","supervised_projections","screening_rows","active_features"):
        assert da[key]==db[key]
    np.testing.assert_allclose(da["projection_validation_gain"],db["projection_validation_gain"],rtol=1e-10,atol=1e-12)
    np.testing.assert_allclose(a.predict(df[:15]),b.predict(df[:15]),atol=1e-12,rtol=1e-10)
    np.testing.assert_allclose(a.predict(df[:15],offset=o[:15],exposure=e[:15]),
                               b.predict(df[:15])*s[:15],rtol=1e-13)


def test_constant_and_matrix_offset_shapes():
    _,X,f,o,e,w=data()
    m=R().fit(X,o+4.,offset=o)
    np.testing.assert_allclose(m.predict(X[:10],offset=o[:10]),4.+o[:10],atol=1e-10)
    m=R().fit(X,np.c_[f,2*f]+o[:,None],offset=o)
    p=m.predict(X[:10])
    np.testing.assert_array_equal(m.predict(X[:10],offset=o[:10]),p+o[:10,None])
    np.testing.assert_array_equal(m.predict(X[:10],offset=np.c_[o[:10],2*o[:10]]),p+np.c_[o[:10],2*o[:10]])
    with pytest.raises(ValueError,match="offset"):m.predict(X[:10],offset=np.ones((10,3)))


def test_offset_exposure_domains_and_numerics():
    _,X,f,o,e,w=data()
    for kwargs in (dict(offset=np.ones(len(X)-1)),dict(offset=np.inf),
                   dict(exposure=0.),dict(exposure=-1.),dict(exposure=np.nan),
                   dict(offset=1000.),dict(offset=-1000.)):
        with pytest.raises(ValueError):R(loss="poisson").fit(X,np.exp(f),**kwargs)
    for name in ("squared","gamma","tweedie","quantile"):
        with pytest.raises(ValueError,match="Poisson"):
            R(loss=name).fit(X,np.exp(f),exposure=e)
    for name in ("gamma","tweedie"):
        with pytest.raises(ValueError):
            R(loss=name,tweedie_power=2).fit(X,np.zeros(len(X)),offset=o)
    with pytest.raises(ValueError):R(loss="poisson").fit(X,-np.ones(len(X)),offset=o)
    m=R(loss="poisson").fit(X,np.exp(f))
    for kwargs in (dict(exposure=0.),dict(offset=np.ones((10,2))),dict(offset=np.nan)):
        with pytest.raises(ValueError):m.predict(X[:10],**kwargs)
    # Combine on the link scale before exp; individually exp(710) is
    # not representable, but the combined term is.
    t,v=prepare_regression("poisson",np.exp(f),None,710.,np.exp(-700.),1.)
    np.testing.assert_allclose(t,np.exp(f-10.),rtol=1e-12)
    np.testing.assert_allclose(v,np.exp(10.),rtol=1e-12)
    np.testing.assert_allclose(m.predict(X[:10],offset=710.,exposure=np.exp(-700.)),
                               m.predict(X[:10],offset=10.),rtol=1e-12)
    m.set_params(loss="squared").fit(X,f)
    assert not m.fit_diagnostics_["offset_used"] and not m.fit_diagnostics_["exposure_used"]
    with pytest.raises(ValueError,match="Poisson"):m.predict(X[:10],exposure=1.)


def test_offset_calibration_all_methods_and_joint():
    rng,X,f,o,e,w=data(n=900)
    Y=np.c_[f,2*f]+rng.normal(size=(len(X),2))*.4
    O=np.c_[o,3*o]
    # Use global distributions to isolate the exact shift relation.
    a=R().fit(X[:300],Y[:300]+O[:300],offset=O[:300])
    b=R().fit(X[:300],Y[:300]+O[:300]-O[:300])
    y=Y[300:700]+O[300:700]
    a.calibrate_distribution(X[300:700],y,offset=O[300:700],conditional=False,
                             sample_weight=w[300:700],weight_mode="importance")
    b.calibrate_distribution(X[300:700],y-O[300:700],conditional=False,
                             sample_weight=w[300:700],weight_mode="importance")
    V=X[700:];off=O[700:];tw=w[700:]
    q=a.predict_quantiles(V,offset=off)
    np.testing.assert_allclose(q,b.predict_quantiles(V)+off[:,:,None],atol=1e-12)
    bounds=a.predict_interval(V,simultaneous=True,offset=off,test_weight=tw)
    np.testing.assert_allclose(bounds,b.predict_interval(V,simultaneous=True,test_weight=tw)+off[:,:,None],atol=1e-12)
    thresholds=[-2.,0.,2.]
    r=a.predict_residual_cdf(V,thresholds,offset=off)
    np.testing.assert_array_equal(r,b.predict_residual_cdf(V,thresholds))
    np.testing.assert_array_equal(a.predict_survival(V,thresholds,offset=off),1-r)
    # For arbitrary row offsets, response CDF uses actual total prediction.
    d,g,p=a._distribution_inputs(V,off)
    expected=d.cdf(g,np.asarray(thresholds)[None,None,:]-p[:,:,None])
    np.testing.assert_array_equal(a.predict_distribution(V,thresholds,offset=off),expected)
    assert a.distribution_diagnostics_["offset_used"]
    np.testing.assert_array_equal(bounds,pickle.loads(pickle.dumps(a)).predict_interval(
        V,simultaneous=True,offset=off,test_weight=tw))
    a.fit(X[:300],Y[:300])
    with pytest.raises(NotFittedError):a.predict_interval(V)


def test_poisson_exposure_calibration_on_total_scale():
    rng,X,f,o,e,w=data(n=900)
    Y=rng.poisson(np.exp(f+o)*e)
    a=R(loss="poisson").fit(X[:300],Y[:300],offset=o[:300],exposure=e[:300])
    c=slice(300,700);b=slice(700,None)
    old=a.predict(X[b],offset=o[b],exposure=e[b])
    a.calibrate_distribution(X[c],Y[c],offset=o[c],exposure=e[c],sample_weight=w[c])
    np.testing.assert_array_equal(old,a.predict(X[b],offset=o[b],exposure=e[b]))
    d=a._residual_distribution_
    ix=np.random.default_rng(20191).permutation(400)[200:]
    expected=Y[c]-a.predict(X[c],offset=o[c],exposure=e[c])
    np.testing.assert_array_equal(d.cal_residuals[:,0],expected[ix])
    q=a.predict_quantiles(X[b],offset=o[b],exposure=e[b])
    p=a.predict_interval(X[b],offset=o[b],exposure=e[b])
    assert (q>=0).all() and (p>=0).all()
    assert np.mean((Y[b]>=p[:,0])&(Y[b]<=p[:,1]))>.8
    assert (a.predict_distribution(X[b],[-2.,-1.],offset=o[b],exposure=e[b])==0).all()
    assert a.distribution_diagnostics_["exposure_used"]
