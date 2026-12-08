"""Independent finite-population sampling and full-data fit checks."""
import itertools
import numpy as np
import pytest
from cerm import CERMRegressor, load_portable
from cerm._internal.structured.growth import Recipes
from cerm._internal.structured.linear_algebra import chol
from cerm._internal.structured.guarded_basis import penalty
from cerm._internal.structured.informative_pilot import (
    allocate, partition_moments, sampling_variance, stratified_draw,
    discovery_sample, moment_signature,
)
from cerm._internal.structured.multioutput_basis import (
    schur_order, tensor_candidates, univariate_candidates, shared_pair_screen,
    pair_scores, fit_multioutput_profile,
)
from cerm._internal.structured.logarithmic_search import pilot_rows


@pytest.fixture(autouse=True)
def isolate_stage213(monkeypatch):
    monkeypatch.setenv("CERM_MULTIOUTPUT_214","off")
    monkeypatch.setenv("CERM_MULTIOUTPUT_215","off")
    monkeypatch.setenv("CERM_MULTIOUTPUT_216","off")
    monkeypatch.setenv("CERM_MULTIOUTPUT_217","off")
    monkeypatch.setenv("CERM_MULTIOUTPUT_218","off")


@pytest.mark.parametrize("m",[5,6,42,150,179])
def test_allocation_has_positive_bounded_counts(m):
    pop=np.array([1,3,10,45,120])
    count=allocate(pop,np.array([0.,10.,.5,3.,1.]),m)
    assert count.sum()==m
    assert np.all((count>=1)&(count<=pop))
    count=allocate(pop,np.zeros(5),m)
    assert count.sum()==m and np.all((count>=1)&(count<=pop))


def test_stratified_mean_and_variance_exact_enumeration():
    sig=np.array([[1.,3.],[3.,-1.],[2.,4.],[8.,2.],[9.,4.],[7.,1.],[6.,3.]])
    cell=np.array([0,0,0,1,1,1,1])
    ids,pop,var=partition_moments(sig,cell)
    np.testing.assert_allclose(var,[np.var(sig[cell==j],axis=0,ddof=1).sum() for j in range(2)])
    count=np.array([1,2]);n=len(sig);mass=5.
    means=[]
    for a in itertools.combinations(range(3),1):
        for b in itertools.combinations(range(3,7),2):
            means.append((pop[0]*sig[list(a)].mean(0)+pop[1]*sig[list(b)].mean(0))/n)
    means=np.asarray(means)
    np.testing.assert_allclose(means.mean(0),sig.mean(0),atol=1e-14)
    np.testing.assert_allclose(np.var(means,axis=0).sum(),sampling_variance(pop,var,count),rtol=1e-14)
    ix,w=stratified_draw(ids,pop,count,21361,mass)
    assert len(ix)==3 and len(np.unique(ix))==3
    np.testing.assert_allclose(w,mass*pop[ids[ix]]/(n*count[ids[ix]]))
    np.testing.assert_allclose(w.sum(),mass)


def test_informative_budget_certificate_and_uniform_control():
    rng=np.random.default_rng(21362);n=6000
    X=rng.normal(size=(n,5));C=Recipes(X).coords(X)
    A=np.c_[np.ones(n),C[1],C[2]]
    r=np.c_[np.sin(4*X[:,0]),X[:,1]*X[:,2]]+(.1+.5*(X[:,3]>1))[:,None]*rng.normal(size=(n,2))
    L=chol(A.T@A+np.diag(penalty(A.shape[1])))
    pairs=shared_pair_screen(C,r,21362)
    ix,w,diag=discovery_sample(A,C,r,L,pairs,21362,"informative")
    assert diag["method"]=="informative"
    assert len(ix) in (512,576,640,704,768)
    assert len(np.unique(ix))==len(ix) and np.all(w>0)
    np.testing.assert_allclose(w.sum(),768.)
    assert diag["variance_ratio"]<=1.
    # Recreate the actual partition and independently verify its
    # conditional finite-pool variance against uniform 768 draws.
    sig,lev,strength=moment_signature(A,C,r,L,21362)
    from scipy.stats import rankdata
    s=.75*rankdata(np.sum(r*r,axis=1))+.25*rankdata(lev)
    order=np.lexsort((np.random.default_rng(21363).random(n),s))
    q=np.empty(n,int);q[order]=np.minimum(np.arange(n)*8//n,7)
    bins=np.minimum((np.clip(C[0],0,1)*5).astype(int),4)
    name=diag["partition"]
    if name.startswith("pair"):
        _,i,j=name.split("_");cell=5*bins[:,int(i)]+bins[:,int(j)]
    elif name.startswith("axis"):
        j=int(name.split("_")[1]);assert j==int(np.argmax(strength))
        cell=5*bins[:,j]+np.minimum(q*5//8,4)
    else:cell=q
    ids,pop,var=partition_moments(sig,cell)
    count=np.bincount(ids[ix],minlength=len(pop))
    reference=(1-768/n)*np.var(sig,axis=0,ddof=1).sum()/768
    np.testing.assert_allclose(diag["variance_ratio"],sampling_variance(pop,var,count)/reference,rtol=1e-12)
    i2,w2,d2=discovery_sample(A,C,r,L,pairs,21362,"informative")
    np.testing.assert_array_equal(ix,i2);np.testing.assert_array_equal(w,w2);assert diag==d2
    i,w,d=discovery_sample(A,C,r,L,pairs,21362,"shared")
    assert w is None and len(i)==768 and d["method"]=="uniform"


def test_weighted_schur_order_matches_direct_objective():
    rng=np.random.default_rng(21363);n=180;p=9;q=35;k=4
    A=np.c_[np.ones(n),rng.normal(size=(n,p-1))]
    Z=rng.normal(size=(n,q));Z[:,0]=A[:,2]+.001*Z[:,0]
    r=rng.normal(size=(n,k));w=rng.uniform(.25,2.,n);w*=768/w.sum()
    beta=rng.normal(size=(p,k));pen=penalty(p)
    g=A.T@(w[:,None]*r)-pen[:,None]*beta
    want=[]
    for _ in range(8):
        D=np.column_stack([A,Z[:,want]])
        H=D.T@(w[:,None]*D)+np.diag(np.r_[pen,np.full(len(want),.5)])
        grad=np.vstack([g,Z[:,want].T@(w[:,None]*r)])
        scores=[]
        for j in range(q):
            if j in want:continue
            z=Z[:,j];c=D.T@(w*z)
            den=z@(w*z)+.5-c@np.linalg.solve(H,c)
            v=z@(w[:,None]*r)-c@np.linalg.solve(H,grad)
            scores.append((float(v@v/den),j))
        want.append(max(scores)[1])
    assert schur_order(A,Z,r,pen,g,8,w)==want


@pytest.mark.parametrize("tensor",[True,False])
def test_full_pool_shape_statistics_scaled_mass(tensor,monkeypatch):
    monkeypatch.setenv("CERM_FUSED_CPP","1")
    rng=np.random.default_rng(21364);X=rng.normal(size=(1200,5));C=Recipes(X).coords(X)
    r=np.c_[np.sin(5*X[:,0]),X[:,0]*X[:,1]]+.2*rng.normal(size=(len(X),2))
    g=Recipes(X)
    f=tensor_candidates if tensor else univariate_candidates
    args=(C,r,[(1.,0,1)],(5,9)) if tensor else (C,r)
    a=f(*args,sparse=False,mass=768);b=f(*args,sparse=True,mass=768)
    assert len(a)==len(b)>0
    for u,v in zip(a,b):
        x=g.eval(C,u);y=g.eval(C,v)
        # SVD may flip signs; both normalized directions must agree.
        sign=1 if x@y>=0 else -1
        np.testing.assert_allclose(x,sign*y,atol=2e-10,rtol=2e-10)


def test_wide_pair_shortlist_is_rescored_on_full_pool():
    rng=np.random.default_rng(21365);X=rng.normal(size=(1500,25));C=Recipes(X).coords(X)
    r=rng.normal(size=(len(X),3));r[:,0]+=X[:,0]*X[:,1]
    ix=np.sort(np.random.default_rng(21365).choice(len(X),768,replace=False))
    first=pair_scores(tuple(x[ix] for x in C),r[ix],native=True)
    full={ (i,j):v for v,i,j in pair_scores(C,r,native=True)}
    want=sorted([(full[i,j],i,j) for _,i,j in first[:24]],reverse=True)
    got=shared_pair_screen(C,r,21365)
    assert [z[1:] for z in got]==[z[1:] for z in want]
    np.testing.assert_allclose([z[0] for z in got],[z[0] for z in want],rtol=1e-12)


@pytest.mark.parametrize("mode",["shared","informative"])
def test_sampled_fit_uses_all_rows_and_existing_portable(mode,monkeypatch,tmp_path):
    rng=np.random.default_rng(21366);n=21000;X=rng.uniform(-1,1,(n+500,5))
    Y=np.c_[4*np.sin(9*X[:,0])*np.cos(3*X[:,1]),2*np.sin(6*X[:,2])+X[:,0]*X[:,1]]
    Y+=rng.normal(size=Y.shape)*.08
    monkeypatch.setenv("CERM_MULTIOUTPUT_213",mode)
    m=CERMRegressor(random_state=21366).fit(X[:n],Y[:n])
    d=m.fit_diagnostics_
    assert d["logarithmic_pilot"] and d["search_rows"]==pilot_rows(n)
    assert d["multioutput_structure"]=="accepted" and len(d["discovery213"])>=1
    assert all(z["discovery_pool"]==d["inner_rows"] for z in d["discovery213"])
    assert all(z["discovery_rows"]<=768 for z in d["discovery213"])
    A=m._engine_.basis.transform(X[:n]);beta=m._engine_.beta
    grad=A.T@(A@beta-Y[:n])+penalty(len(beta))[:,None]*beta
    assert np.max(abs(grad))<1e-7
    p=m.predict(X[n:])
    q=load_portable(m.export(tmp_path/"model.cerm")).predict(X[n:])
    np.testing.assert_allclose(p,q,atol=1e-12,rtol=1e-12)


def test_discovery_does_not_use_validation_targets(monkeypatch):
    from cerm._internal.structured import informative_pilot
    rng=np.random.default_rng(21367);n=1100;X=rng.normal(size=(n,6));Y=rng.normal(size=(n,2))
    Y[:,0]+=X[:,0]*X[:,1]
    order=np.random.default_rng(21367+2092).permutation(n);a,b=order[:880],order[880:]
    original=informative_pilot.discovery_sample;seen=[]
    def capture(A,C,r,L,pairs,seed,method):
        ix,w,d=original(A,C,r,L,pairs,seed,method)
        if seed==21367+2091:
            seen.append((A.copy(),r.copy(),ix.copy(),None if w is None else w.copy(),d))
        return ix,w,d
    monkeypatch.setattr(informative_pilot,"discovery_sample",capture)
    fit_multioutput_profile(X,Y,21367,"log",selection_only=True,discovery="informative")
    Y2=Y.copy();Y2[b]+=100*rng.normal(size=(len(b),2))
    fit_multioutput_profile(X,Y2,21367,"log",selection_only=True,discovery="informative")
    assert len(seen)==2 and len(seen[0][0])==len(a)
    for x,y in zip(seen[0][:4],seen[1][:4]):
        if x is None:assert y is None
        else:np.testing.assert_array_equal(x,y)
    assert seen[0][4]==seen[1][4]


def test_small_and_weighted_routes(monkeypatch):
    rng=np.random.default_rng(21368);X=rng.normal(size=(400,5));Y=X[:,:2]+.2*rng.normal(size=(400,2))
    monkeypatch.setenv("CERM_MULTIOUTPUT_213","informative")
    m=CERMRegressor().fit(X,Y)
    assert not m.fit_diagnostics_["logarithmic_pilot"]
    assert m.fit_diagnostics_["discovery213"][0]["discovery_rows"]==320
    m=CERMRegressor().fit(X,Y,sample_weight=np.linspace(.3,1.7,len(X)))
    assert m.fit_diagnostics_["weighted"] and "discovery213" not in m.fit_diagnostics_


def test_uninformative_population_retains_uniform_budget():
    n=1200;X=np.zeros((n,2));C=Recipes(X).coords(X)
    A=np.ones((n,1));r=np.zeros((n,2));L=chol(A.T@A+np.diag(penalty(1)))
    ix,w,d=discovery_sample(A,C,r,L,[],21369,"informative")
    assert len(ix)==768 and w is None and d["method"]=="uniform"
    assert d["variance_ratio"]==1.
