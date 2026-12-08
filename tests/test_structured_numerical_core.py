"""Independent moment, local interpolation and hierarchical solver witnesses.

Exercise the retained engine directly, including the Python fallbacks. No
historical finite-state, fused or prebuilt-runtime implementation is used.
"""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial import cKDTree

from cerm._internal.structured import (
    adaptive_views, fast_hat, fast_initial_stats, fast_neighbors, fast_tree,
    joint_smoother, nested, native_local, sampled_joint, kernels, path_screen,
)
from cerm._internal.structured import accuracy
from cerm._internal.structured.growth import Recipes, hats
from cerm._internal.structured.regional import eval_rec, localcoords, matrix
from cerm._internal.structured.solver import Partition, Messages, moments, add


@pytest.mark.parametrize("fallback",[False,True])
def test_sparse_hat_moments_and_restriction(monkeypatch,fallback):
    if fallback:
        monkeypatch.setattr(nested,"native_function",lambda *a,**k:None)
    rng=np.random.default_rng(20501)
    A=rng.normal(size=(211,7));y=rng.normal(size=len(A))
    phi=rng.normal(size=len(A));t=rng.uniform(-.1,1.1,len(A))
    B=A[:43]*.7;v=y[:43];pv=phi[:43];tv=t[:43]
    for centered in (False,True):
        result=nested.all_mom(A,B,y,v,phi,pv,t,tv,[5,9,17],centered)
        for k,(tr,va,mu) in result.items():
            T=hats(t,k);V=hats(tv,k)
            expect=(phi**2)@T/(phi@phi) if centered else np.zeros(k)
            np.testing.assert_allclose(mu,expect,atol=2e-14,rtol=2e-14)
            for block,XX,yy,z in [(tr,A,y,(T-mu)*phi[:,None]),
                                  (va,B,v,(V-mu)*pv[:,None])]:
                for actual,want in zip(block,(XX.T@z,z.T@z,z.T@yy,z.sum(0))):
                    np.testing.assert_allclose(actual,want,atol=2e-12,rtol=2e-12)
    a=fast_hat.moments(A,y,t,[5,9,17],native=True)
    b=fast_hat.moments(A,y,t,[5,9,17],native=False)
    for k in a:
        for x,z in zip(a[k],b[k]):np.testing.assert_allclose(x,z,rtol=1e-12,atol=1e-12)


@pytest.mark.parametrize("fallback",[False,True])
def test_batched_pair_split_and_recipe_statistics(monkeypatch,fallback):
    if fallback:monkeypatch.setattr(kernels,"native_function",lambda *a,**k:None)
    rng=np.random.default_rng(20502)
    R=rng.uniform(0,1,(193,14));r=rng.normal(size=len(R))
    bins=np.minimum((R*5).astype(int),4)
    for g,i,j in fast_initial_stats.pairs(R,r):
        ids=5*bins[:,i]+bins[:,j]
        h=np.bincount(ids,weights=r,minlength=25)
        n=np.bincount(ids,minlength=25)
        np.testing.assert_allclose(g,np.sum(h*h/(n+3)),atol=1e-13,rtol=1e-13)
    E=rng.normal(size=(len(R),9));Q=E**2
    cuts=[(j,float(t)) for j in range(R.shape[1]) for t in [.2,.5,.8]]
    L,V=fast_initial_stats.splitmom(R,E,Q,cuts)
    M=np.asarray([R[:,j]<=t for j,t in cuts],dtype=float)
    np.testing.assert_allclose(L,M@E,atol=1e-12,rtol=1e-12)
    np.testing.assert_allclose(V,M@Q,atol=1e-12,rtol=1e-12)
    C=localcoords(Recipes(R).coords(R))
    recs=[("one",),("raw",1),("rank",0),("hinge",0,.5),("rawhinge",3,.2)]
    recs += [(kind,i,j) for kind in ("quad","rawquad") for i in range(14) for j in range(i,14)]
    recs += [("tensor",1,1,3,5,rng.normal(size=25),.2,.5)]
    np.testing.assert_array_equal(fast_initial_stats.matrix(C,recs,eval_rec),matrix(C,recs))


@pytest.mark.parametrize("fallback",[False,True])
def test_tree_partition_against_reference(monkeypatch,fallback):
    if fallback:monkeypatch.setattr(fast_tree,"native_function",lambda *a,**k:None)
    rng=np.random.default_rng(20503)
    X=rng.uniform(0,1,(240,4))
    # Distinct split gains avoid representation-dependent ties.
    r=3*(X[:,0]>.4)+.5*(X[:,1]>.5)+rng.normal(size=len(X))*.02
    a=Partition(X,depth=2,min_leaf=32,residual=r)
    b=fast_tree.FastPartition(X,depth=2,min_leaf=32,residual=r)
    assert a.children==b.children
    assert a.splits.keys()==b.splits.keys()
    for k in a.splits:
        assert a.splits[k][0]==b.splits[k][0]
        np.testing.assert_allclose(a.splits[k][1],b.splits[k][1],atol=1e-15)
    for k,ix in a.route(X).items():np.testing.assert_array_equal(ix,b.route(X)[k])


@pytest.mark.parametrize("d",[1,2,5,13])
def test_local_ridge_and_sparse_operator_against_dense(d,monkeypatch):
    rng=np.random.default_rng(20504+d)
    U=rng.normal(size=(180,d));V=rng.normal(size=(23,d));r=rng.normal(size=len(U))
    # Independent direct weighted ridge including a free intercept.
    def oracle(Z,w,y,ridge):
        A=np.c_[np.ones(len(Z)),Z]
        P=np.r_[0.,np.full(Z.shape[1],ridge)]
        return np.linalg.solve(A.T@(w[:,None]*A)+np.diag(P),A.T@(w*y))[0]
    ds,ix=cKDTree(U).query(V,k=32)
    h=np.maximum(ds[:,-1:],1e-8);w=np.exp(-2*(ds/h)**2);w/=w.sum(1,keepdims=True)
    Z=(U[ix]-V[:,None,:])/h[:,:,None];y=r[ix]
    expected=np.array([oracle(z,a,b,.05) for z,a,b in zip(Z,w,y)])
    np.testing.assert_allclose(fast_neighbors.local(Z,w,y,.05),expected,atol=1e-12,rtol=1e-12)
    np.testing.assert_allclose(np.sum(fast_neighbors.weights(Z,w,.05)*y,axis=1),expected,atol=1e-12)
    if d<=2:
        a,b=native_local.low_bank(U,V,r,ds,ix,[8,32])
        monkeypatch.setattr(native_local,"native_function",lambda *a,**k:None)
        c,e=native_local.low_bank(U,V,r,ds,ix,[8,32])
        np.testing.assert_allclose(a,c,atol=1e-13);np.testing.assert_allclose(b,e,atol=1e-12)
        np.testing.assert_allclose(e[-1],expected,atol=1e-12)
    # Compare retained batched predictor against independent reference path.
    for linear,quad in [(False,False),(True,False),(True,True)]:
        a=fast_neighbors.predictions(U,V,r,(8,32),linear,quad)
        b=accuracy.neighbor_predictions(U,V,r,(8,32),linear,quad)
        assert set(a)==set(b)
        for key in a:np.testing.assert_allclose(a[key],b[key],atol=1e-12,rtol=1e-12)
    assert fast_neighbors.predictions(U[:2],V,r[:2],(2,))=={}
    for kind in ("mean","linear","quadratic") if d<=5 else ("mean","linear"):
        S=joint_smoother.operator(U,U,32,kind,loo=True)
        ids=np.array([0,2,5,15,72,100])
        T=sampled_joint.operator(U,32,kind,ids)
        np.testing.assert_allclose(T.toarray(),S[ids].toarray(),atol=1e-14)
        np.testing.assert_array_equal(S.diagonal(),np.zeros(len(U)))
        np.testing.assert_allclose(S.sum(1),np.ones((len(U),1)),atol=1e-12)
    assert joint_smoother.operator(U[:2],V,32,"mean").nnz==0


def test_neighbor_brute_query_ties_and_frozen_metric():
    rng=np.random.default_rng(20505)
    U=rng.normal(size=(800,9));V=rng.normal(size=(135,9))
    U[1]=U[0];V[0]=U[0]
    a,b=fast_neighbors.query(U,V,16,brute=True)
    c,d=cKDTree(U).query(V,k=16)
    np.testing.assert_allclose(a,c,atol=1e-13)
    np.testing.assert_array_equal(b,d)
    m=SimpleNamespace(grammar=Recipes(U))
    A=np.c_[np.ones(len(U)),U[:,:3]];B=np.c_[np.ones(len(V)),V[:,:3]];beta=np.arange(4.)
    for mode in ("raw","rank","learned"):
        P,Q=accuracy.metric_pair(m,U,V,A,B,beta,mode)
        assert P.shape[1]==Q.shape[1]
        assert len(P)==len(U) and len(Q)==len(V)
    P,Q=accuracy.metric_pair(m,U,V,A[:,:1],B[:,:1],beta[:1],"learned")
    a,b=accuracy.metric_pair(m,U,V,A,B,beta,"raw")
    np.testing.assert_array_equal(P,a);np.testing.assert_array_equal(Q,b)


def test_joint_sampled_moments_match_explicit_normal_equations():
    rng=np.random.default_rng(20506)
    n,p=90,5
    A=np.c_[np.ones(n),rng.normal(size=(n,p-1))]
    y=rng.normal(size=n);beta=rng.normal(size=p);pen=np.full(p,.4)
    U=rng.normal(size=(n,3));geo=[(("raw",),16,"linear",.6,U)]
    m=SimpleNamespace(random_state=11)
    for cap in (n,30):
        ix=np.arange(n) if cap==n else np.sort(np.random.default_rng(11+17901).choice(n,cap,replace=False))
        S=sampled_joint.operator(U,16,"linear",ix)
        D=A[ix]-.6*(S@A);v=y[ix]-.6*(S@y)
        for eta,b in sampled_joint.solve(m,A,y,beta,geo,pen,[0.,.2,.5,.9],cap).items():
            if eta==0.:np.testing.assert_array_equal(b,beta);continue
            H=(1-eta)*A.T@A+eta*(n/len(ix))*(D.T@D)+np.diag(pen)
            h=(1-eta)*A.T@y+eta*(n/len(ix))*(D.T@v)
            np.testing.assert_allclose(b,np.linalg.solve(H,h),atol=1e-12,rtol=1e-12)


def test_hierarchical_schur_messages_match_joint_ridge():
    # Retained hierarchical moment primitive: independently verify the
    # profiled global root and leaf coefficients and exact trial rollback.
    rng=np.random.default_rng(20507)
    F=rng.normal(size=(100,4));y=rng.normal(size=100)
    V=rng.normal(size=(60,4));v=rng.normal(size=60)
    children={0:(1,2),1:(),2:()}
    tr={1:moments(F[:50],y[:50]),2:moments(F[50:],y[50:])}
    va={1:moments(V[:30],v[:30]),2:moments(V[30:],v[30:])}
    active={0:((0,1,2,3),.4),1:((0,2),.7)}
    msg=Messages(children,tr,va,active)
    def direct(choice):
        train=[F];val=[V];pen=np.full(4,.4).tolist()
        for i in (1,2):
            if i not in choice:continue
            idx,lam=choice[i];z=np.zeros((len(F),len(idx)));w=np.zeros((len(V),len(idx)))
            a=slice(0,50) if i==1 else slice(50,None)
            b=slice(0,30) if i==1 else slice(30,None)
            z[a]=F[a][:,idx];w[b]=V[b][:,idx]
            train.append(z);val.append(w);pen.extend([lam]*len(idx))
        A=np.column_stack(train);B=np.column_stack(val);pen=np.asarray(pen)
        b=np.linalg.solve(A.T@A+np.diag(pen),A.T@y)
        return float(np.sum((y-A@b)**2)+np.dot(pen,b*b)),float(np.sum((v-B@b)**2))
    obj,loss=direct(active)
    np.testing.assert_allclose(msg.objective,obj,atol=1e-11)
    np.testing.assert_allclose(msg.loss,loss,atol=1e-11)
    coeff=msg.coefficients()
    actual=np.r_[V[:30]@coeff[1],V[30:]@coeff[2]]
    np.testing.assert_allclose(np.sum((actual-v)**2),loss,atol=1e-11)
    choice=((1,3),.3)
    expect=direct(active | {2:choice})[1]
    raw={**tr,0:add(tr[1],tr[2])}
    np.testing.assert_allclose(msg.frontier_loss(2,choice,raw,{}),expect,atol=1e-10)
    np.testing.assert_allclose(msg.trial(2,choice),expect,atol=1e-10)
    assert msg.loss==loss or abs(msg.loss-loss)<1e-11
    np.testing.assert_allclose(msg.change(2,choice),expect,atol=1e-10)
    np.testing.assert_allclose(msg.change(2,None),loss,atol=1e-10)


def test_mixture_and_bounded_weight_helpers():
    rng=np.random.default_rng(20508)
    p=rng.normal(size=(1000,2));e=p@np.array([.65,.7])+.1*rng.normal(size=len(p))
    pool=[]
    for j in range(2):
        g,a,q=accuracy.amp_choose(e,p[:,j]);pool.append((g,(("raw","subset",(j,)),16,"mean"),p[:,j],a))
    pool.sort(key=lambda x:x[0],reverse=True)
    recipe,g,is_mix=adaptive_views.choose_mix(pool,e,20508,pool[0])
    assert is_mix and len(recipe)==2 and g>pool[0][0]
    assert sum(w for _,w in recipe)<=1.5
    np.testing.assert_array_equal(adaptive_views.fit_weights(np.empty((len(e),0)),e),np.empty(0))
    assert adaptive_views.choose_mix([],e,1,(0.,None,np.zeros(len(e)),0.))[0]==[]
    assert (adaptive_views.fit_weights(p,100*e)>=0).all()
    w=adaptive_views.variogram(p,e)
    assert np.all((w>=np.sqrt(.35))&(w<=2.))
    np.testing.assert_array_equal(adaptive_views.variogram(p[:10],e[:10]),np.ones(2))


@pytest.mark.parametrize("policy",["anchor","safe","approx"])
def test_penalty_screen_is_bounded_and_uses_real_loss(policy):
    rng=np.random.default_rng(20509)
    A=np.c_[np.ones(300),rng.normal(size=(300,5))]
    y=(A[:,1]+rng.normal(size=len(A))*.3>0).astype(float)
    B=A[200:];v=y[200:];A=A[:200];y=y[:200]
    from cerm._internal.structured.logistic import loss
    out=path_screen.select(A,B,y,v,A.T@A,{},"adaptive",policy)
    l,lam,b,pen,_=out
    assert lam in (.1,.5,2.) and pen[0]==1e-6
    np.testing.assert_allclose(l,loss(v,B@b),atol=1e-14)
    if policy=="anchor":assert lam==.5
    if policy=="safe":
        anchor=path_screen.select(A,B,y,v,A.T@A,{},"adaptive","anchor")
        assert l<=anchor[0]+1e-14


@pytest.mark.parametrize("mode",["lazy","batch","fullgrow"])
def test_root_growth_paths_preserve_selected_dictionary_objective(mode):
    from cerm._internal.structured.growth_fast import prepare
    rng=np.random.default_rng(20510)
    X=rng.uniform(-1,1,(300,5))
    y=2*X[:,0]*X[:,1]+3*X[:,2]**2+np.sin(5*X[:,3])+rng.normal(size=len(X))*.03
    a,b=np.arange(220),np.arange(220,300)
    g,R,F,tr,_,lam,z,diag,C=prepare(X,y,a,b,20510,mode=mode,
                                    max_steps=8,return_coords=True)
    np.testing.assert_array_equal(R,C[0])
    np.testing.assert_allclose(F,g.matrix(C,g.active),rtol=1e-13,atol=1e-13)
    H,h,c=tr
    np.testing.assert_allclose(H,F[a].T@F[a],rtol=1e-12,atol=1e-12)
    np.testing.assert_allclose(h,F[a].T@y[a],rtol=1e-12,atol=1e-12)
    np.testing.assert_allclose(c,y[a]@y[a])
    pen=np.full(len(z),lam);pen[0]=max(lam*1e-6,1e-9)
    np.testing.assert_allclose(z,np.linalg.solve(H+np.diag(pen),h),rtol=1e-10,atol=1e-11)
    assert diag["final_growth_val"]<=diag["initial_val"]
    assert diag["active_width"]==F.shape[1]


def test_compiler_unavailable_and_failure_are_reference_fallback(monkeypatch):
    import subprocess
    kernels._load.cache_clear()
    try:
        with monkeypatch.context() as m:
            m.setattr(kernels.shutil,"which",lambda *a:None)
            assert kernels._load("hatmom.c") is None
            assert kernels.native_function("hatmom.c","hatmom",[]) is None
        kernels._load.cache_clear()
        with monkeypatch.context() as m:
            m.setattr(kernels.shutil,"which",lambda *a:"cc")
            def fail(*a,**k):raise subprocess.CalledProcessError(1,"cc")
            m.setattr(kernels.subprocess,"run",fail)
            assert kernels._load("hatmom.c") is None
    finally:
        kernels._load.cache_clear()


def test_direction_rng_reuse_preserves_draws_and_future_state():
    from cerm._internal.structured.perturb import randdir
    from cerm._internal.structured.rng_reuse import directions_only
    from cerm._internal.structured.stochastic_space import bin_scores, directions
    rng=np.random.default_rng(20511)
    U=rng.normal(size=(170,7));r=U[:,0]*U[:,1]+np.sin(U[:,2])
    for seeds in ([],list(np.eye(U.shape[1]))):
        for skip in (0,3,10):
            a=np.random.default_rng(20511);b=np.random.default_rng(20511)
            W,_=randdir(a,7,10,seeds);Z=directions_only(b,7,10,seeds,skip)
            np.testing.assert_array_equal(Z[:,skip:],W[:,skip:])
            np.testing.assert_array_equal(a.random(20),b.random(20))
    W=rng.normal(size=(7,13))
    scores=bin_scores(U,W,r)
    for j in range(W.shape[1]):
        t=U@W[:,j];t/=max(t.std(),.1)
        expected=[]
        for k in (8,16):
            ids=np.clip(((t+3)*k/6).astype(np.int32),0,k-1)
            h=np.bincount(ids,weights=r,minlength=k);n=np.bincount(ids,minlength=k)
            expected.append(np.sum(h*h/(n+3))/np.sqrt(k))
        np.testing.assert_allclose(scores[j],max(expected),atol=1e-12)
    for mode in (False,True,"short","seed","vector2","vector"):
        ws=directions(U,r,np.random.default_rng(20511),32,mode)
        assert 1<=len(ws)<=4
        np.testing.assert_allclose(np.linalg.norm(ws,axis=1),np.ones(len(ws)),atol=1e-14)
        for i,w in enumerate(ws):
            assert all(abs(w@v)<=.995 for v in ws[:i])
        again=directions(U,r,np.random.default_rng(20511),32,mode)
        np.testing.assert_array_equal(ws,again)


def test_projection_and_regularized_difference_moments():
    rng=np.random.default_rng(20512)
    X=rng.normal(size=(160,4));y=X[:,0]+X[:,1]**2+rng.normal(size=len(X))*.2
    A=np.c_[np.ones(len(X)),X];p=np.full(A.shape[1],.5)
    H,h=accuracy.graph_moments(X,A,y)
    assert np.linalg.eigvalsh(H).min()>=-1e-10
    assert np.allclose(H[0],0)
    z=accuracy.fit(A,y,p,(H,h))
    np.testing.assert_allclose(z,np.linalg.solve(A.T@A+H+np.diag(p),A.T@y+h),atol=1e-12)
    for d in (1,2):
        ws=accuracy.dirs(X,y)[:d]
        rec=accuracy.proj_make(X,ws,7)
        F=accuracy.proj_eval(X,rec)
        assert F.shape==(len(X),7**d)
        np.testing.assert_allclose(F.sum(axis=1),np.ones(len(X)),atol=1e-14)
        assert np.linalg.eigvalsh(accuracy.proj_pen(7,d)).min()>=.5-1e-12
    assert accuracy.proj_make(np.ones((20,4)),[np.ones(4)],7) is None
    R=accuracy.shrink_pen(A,y,p,20512)
    assert np.linalg.eigvalsh(R).min()>=-1e-10
    np.testing.assert_array_equal(R,R.T)
    np.testing.assert_array_equal(R,accuracy.shrink_pen(A,y,p,20512))
