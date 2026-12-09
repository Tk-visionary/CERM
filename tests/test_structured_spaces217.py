"""Independent dense oracles for adaptive shared local spline spaces."""
import numpy as np
import pytest
from cerm import CERMRegressor,load_portable
from cerm._internal.structured.growth import Recipes,hats,lattice
from cerm._internal.structured.multioutput_basis import ProfileBasis
from cerm._internal.structured.shared_spaces217 import (
    Patch,patch_recipes,parent_families,local_patches,node_statistics,
    nested_statistics,restricted_sketch,joint_patch_order,fast_proposals,
    grow_spaces,
)
from cerm._internal.structured.local_refit217 import (
    node_plan,sparse_nodes,LocalAccumulator,local_complement,split_solve,
)
from cerm._internal.structured.moment_discovery import buckets
from cerm._internal.structured.moment_ledger import MomentLedger
from cerm._internal.structured.logarithmic_search import uniform_pilot,final_moments,pilot_rows
from cerm._internal.structured.linear_algebra import chol,inv
from cerm._internal.structured.guarded_basis import penalty


@pytest.fixture(autouse=True)
def isolate_stage217(monkeypatch):
    monkeypatch.setenv("CERM_MULTIOUTPUT_218","off")


@pytest.mark.parametrize("native",["0","1"])
@pytest.mark.parametrize("tensor,coarse",[(False,9),(True,5),(True,9)])
def test_nested_diagonal_response_and_restricted_sketch(native,tensor,coarse,monkeypatch):
    monkeypatch.setenv("CERM_FUSED_CPP",native)
    rng=np.random.default_rng(21761);n=937
    t=rng.uniform(-.2,1.2,n);t[:5]=[0.,.25,.5,.75,1.]
    u=rng.uniform(-.2,1.2,n) if tensor else None
    r=rng.normal(size=(n,7));r[:,0]=0.
    a=nested_statistics(t,u,r,coarse)
    ids,sign=buckets(n,128,21761);S=np.zeros((128,n));S[ids,np.arange(n)]=sign
    for k,(diag,H) in a.items():
        B=lattice(t,u,k) if tensor else hats(t,k)
        np.testing.assert_allclose(diag,np.sum(B*B,axis=0),atol=2e-12,rtol=2e-12)
        np.testing.assert_allclose(H,B.T@r,atol=2e-12,rtol=2e-12)
        d,h=node_statistics(t,u,r,k)
        np.testing.assert_allclose(d,diag,atol=2e-12,rtol=2e-12)
        np.testing.assert_allclose(h,H,atol=2e-12,rtol=2e-12)
        nodes=np.sort(rng.choice(B.shape[1],min(8,B.shape[1]),replace=False))
        np.testing.assert_allclose(restricted_sketch(t,u,k,nodes,ids,sign,128),
                                   S@B[:,nodes],atol=2e-12,rtol=2e-12)


def test_bad_native_inputs_rejected():
    t=np.ones(100);r=np.ones((100,2));ids=np.arange(100,dtype=np.int32);s=np.ones(100)
    for tt,uu,rr,k in ((t[:-1],None,r,5),(t,t[:-1],r,5),(t,None,r,18),
                       (t,None,np.full_like(r,np.nan),5)):
        with pytest.raises(ValueError):node_statistics(tt,uu,rr,k)
    with pytest.raises(ValueError):nested_statistics(t,None,r,10)
    for nodes in ([0,0],[-1],[5],[.2]):
        with pytest.raises(ValueError):restricted_sketch(t,None,5,nodes,ids,s,100)
    with pytest.raises(ValueError):restricted_sketch(t,None,5,[0],ids,s[:-1],100)
    with pytest.raises(ValueError):restricted_sketch(t,None,5,[0],ids,s,99)


@pytest.mark.parametrize("key,k",[(("axis",0,0),9),(("axis",1,1),17),(("pair",0,0,1),5),
                                  (("pair",1,0,1),17)])
def test_spatial_blocks_partition_nodes(key,k):
    ps=list(local_patches(key,k))
    nodes=[i for p in ps for i in p.nodes]
    assert sorted(nodes)==list(range(k if key[0]=="axis" else k*k))
    assert all(0<p.width<=(4 if key[0]=="axis" else 9) for p in ps)
    for p in ps:
        if key[0]=="axis":
            assert all(p.cell[0]<=j<=p.cell[1] for j in p.nodes)
        else:
            a,b,c,d=p.cell
            assert all(a<=j//k<=b and c<=j%k<=d for j in p.nodes)


def test_joint_conditional_group_order_dense_oracle():
    rng=np.random.default_rng(21762);n=200;q=33;k=4
    Z=rng.normal(size=(n,q));Z[:,10:14]=Z[:,:4]+.01*Z[:,10:14]
    Q=Z.T@Z;h=rng.normal(size=(q,k))
    groups=[np.arange(a,min(a+4,q)) for a in range(0,q,4)]
    H=Q+.5*np.eye(q);chosen=[];used=[];width=0;limit=21
    while len(chosen)<6:
        scores=[]
        for i,ix in enumerate(groups):
            if i in chosen or width+len(ix)>limit:continue
            if used:
                A=H[np.ix_(used,used)];B=H[np.ix_(used,ix)]
                D=H[np.ix_(ix,ix)]-B.T@np.linalg.solve(A,B)
                v=h[ix]-B.T@np.linalg.solve(A,h[used])
            else:D=H[np.ix_(ix,ix)];v=h[ix]
            gain=float(np.sum(v*np.linalg.solve(D,v)))
            scores.append((gain/(len(ix)**.35),i,gain))
        if not scores:break
        score,i,gain=max(scores)
        chosen.append(i);used.extend(groups[i]);width+=len(groups[i])
    actual=joint_patch_order(Q,h,groups,limit)
    assert [i for i,_,_ in actual]==chosen


def frozen_dictionary(X):
    rng=np.random.default_rng(21763);g=Recipes(X);d=X.shape[1]
    g.active=[("one",)]+[(t,j) for t in ("rank","raw") for j in range(d)]
    g.active+=[("quad",0,1),("tensor",1,0,1,5,rng.normal(size=25),0.,1.)]
    p=len(g.active)
    for key,k,nodes in ((("axis",0,0),17,(0,3,4,8,16)),
                        (("axis",1,1),9,(0,3,5,8)),
                        (("pair",0,0,1),9,(0,8,9,11,20,80)),
                        (("pair",1,2,3),17,(0,22,67,200,288))):
        sd=rng.uniform(.125,.4,len(nodes))
        g.active+=patch_recipes(Patch(key,k,nodes),sd,d)
    b=ProfileBasis(21763);b.grammar=g;b.width_=len(g.active)
    return b,p


@pytest.mark.parametrize("native",["0","1"])
def test_sparse_nodes_and_fused_moment_oracle(native,monkeypatch):
    monkeypatch.setenv("CERM_FUSED_CPP",native)
    rng=np.random.default_rng(21764);X=rng.normal(size=(1400,5));X[:,4]=0.
    X[-3:,:3]=[[-100.,0.,100.],[100.,-100.,0.],[0.,100.,-100.]]
    Y=rng.normal(size=(len(X),4));Y[:,3]=0.
    b,p=frozen_dictionary(X[:1100]);g=b.grammar;q=b.width_-p
    plan=node_plan(g.active[p:],g.d);assert plan is not None
    A=b.transform(X);U,Z=A[:,:p],A[:,p:]
    np.testing.assert_allclose(sparse_nodes(g.coords(X),plan,q).toarray(),Z,atol=2e-12)
    acc=LocalAccumulator(g,plan,p,q)
    C=np.zeros((q,p));D=np.zeros((q,q));H=np.zeros((q,Y.shape[1]));total=0
    for lo,hi in ((0,211),(211,900),(900,len(X))):
        W,nnz=acc.accumulate(X[lo:hi],Y[lo:hi],C,D,H);total+=nnz
        np.testing.assert_allclose(W,U[lo:hi],atol=2e-12,rtol=2e-12)
    np.testing.assert_allclose(C,Z.T@U,atol=2e-9,rtol=2e-12)
    np.testing.assert_allclose(D,Z.T@Z,atol=2e-9,rtol=2e-12)
    np.testing.assert_allclose(H,Z.T@Y,atol=2e-9,rtol=2e-12)
    assert total==np.count_nonzero(Z)
    with pytest.raises(ValueError):acc.accumulate(X,Y,C[:,:-1],D,H)
    bad=("tensor",0,0,1,5,np.ones(25),0.,1.)
    assert node_plan([bad],g.d) is None
    assert node_plan([g.active[p],g.active[p]],g.d) is None
    assert node_plan([("proj",0,np.ones(g.d),np.linspace(-1,1,5),np.eye(5)[0],0.,1.)],g.d) is None


@pytest.mark.parametrize("native",["0","1"])
def test_exact_complement_and_original_ridge(native,monkeypatch):
    monkeypatch.setenv("CERM_FUSED_CPP",native)
    rng=np.random.default_rng(21765);X=rng.normal(size=(4000,5))
    Y=np.c_[np.sin(4*X[:,0]),X[:,0]*X[:,1],np.zeros(len(X))]
    ids=uniform_pilot(len(X),871,21765);b,p=frozen_dictionary(X[ids]);q=b.width_-p
    A=b.transform(X);P=A[ids];M=MomentLedger(P.T@P,P.T@Y[ids],len(ids))
    direct,_,_=final_moments(b,X,Y,ledger=M,pilot_indices=ids)
    sol,d=local_complement(b,X,Y,ids,M,q,block=211)
    assert sol is not None and d["local_refit217"]=="converged"
    z=sol[0]
    np.testing.assert_allclose(z,direct,atol=2e-9,rtol=2e-9)
    np.testing.assert_array_equal(z[:,2],np.zeros(len(z)))
    G=A.T@A;H=A.T@Y
    np.testing.assert_allclose(split_solve(G[:p,:p],G[:p,p:],G[p:,p:],H[:p],H[p:]),direct,
                               atol=2e-9,rtol=2e-9)
    assert np.max(abs(A.T@(A@z-Y)+penalty(len(z))[:,None]*z))<1e-6
    assert local_complement(b,X,Y,ids[:-1],M,q)[0] is None


def make_data(n,seed):
    rng=np.random.default_rng(seed);X=rng.uniform(-1,1,(n,6))
    u,v=X[:,0],X[:,1]
    Y=np.c_[4*np.sin(12*u)*np.cos(7*v)+6*np.maximum(1-abs(u-.45)/.19,0)*np.maximum(1-abs(v+.4)/.3,0),
             np.sin(11*X[:,2])+.5*X[:,3]*X[:,4]]
    Y+=.08*rng.normal(size=Y.shape)
    return X,Y


@pytest.mark.parametrize("mode,cap,rounds",[("multi",64,2),("compact",32,1)])
def test_learned_spaces_full_objective_portable(mode,cap,rounds,monkeypatch,tmp_path):
    n=21000;X,Y=make_data(n+400,21766)
    monkeypatch.setenv("CERM_MULTIOUTPUT_217",mode)
    m=CERMRegressor(random_state=21766).fit(X[:n],Y[:n]);d=m.fit_diagnostics_
    assert d["logarithmic_pilot"] and d["search_rows"]==pilot_rows(n)
    assert 8<=d["space_nodes"]<=cap and len(d["space217"])<=rounds
    assert d["local_refit217"]=="converged" and d["exact_moment_ledger"]
    assert d["refit_rows"]+d["reused_fit_rows"]==n
    nodes=[]
    for info in d["space217"]:
        for p in info.get("patches",[]):
            nodes.extend((tuple(p["key"]),p["k"],j) for j in p["nodes"])
    assert len(nodes)==len(set(nodes))==d["space_nodes"]
    V=m._engine_.basis.transform(X[:n]);z=m._engine_.beta
    H=V.T@Y[:n]
    assert np.max(abs(V.T@(V@z-Y[:n])+penalty(len(z))[:,None]*z))<=1e-7+1e-9*np.max(abs(H))
    p=m.predict(X[n:])
    np.testing.assert_allclose(p,load_portable(m.export(tmp_path/"m.cerm")).predict(X[n:]),atol=1e-12)


def test_first_patch_rank_uses_only_inner_training_and_rejection(monkeypatch):
    from cerm._internal.structured import shared_spaces217 as ss
    X,Y=make_data(1500,21767);a=np.arange(1200);v=np.arange(1200,len(X))
    def state():
        b=ProfileBasis(21767)
        A,C,G,H=b.compile(X[a],Y[a],reuse_moments=True)
        D=b.grammar.coords(X[v]);B=b.grammar.matrix(D,b.grammar.active)
        L=chol(G+np.diag(penalty(len(G))));z=inv(L,H)
        return b,A,B,C,D,G,H,L,z
    seen=[];original=ss.joint_rank
    def capture(*args,**kwargs):
        out=original(*args,**kwargs)
        seen.append([(p.key,p.k,p.nodes) for _,_,p,_ in out[0]])
        return out
    monkeypatch.setattr(ss,"joint_rank",capture)
    monkeypatch.setattr(ss,"accept",lambda *a:(False,0.,1.))
    for Yb in (Y[v],Y[v]+100):
        b,A,B,C,D,G,H,L,z=state()
        result,d=grow_spaces(b,A,B,C,D,Y[a],Yb,G,H,L,z,21767,selection_only=True,
                             initial_added=1,rounds=1,budget=32)
        basis,M,_=result;V=basis.transform(X)
        assert d["space_nodes"]==0 and d["space217"][0]["accepted_width"]==0
        np.testing.assert_allclose(M.gram,V.T@V,atol=1e-9,rtol=1e-12)
        np.testing.assert_allclose(M.rhs,V.T@np.vstack([Y[a],Yb]),atol=1e-9,rtol=1e-12)
    assert len(seen)==2 and seen[0]==seen[1] and seen[0]
    b,A,B,C,D,G,H,L,z=state()
    pool,_=fast_proposals(C,np.zeros_like(Y[a]),parent_families(b.grammar.active,b.grammar.d),set(),21767)
    assert pool==[]


def test_full_row_weighted_and_failed_sparse_fallback(monkeypatch):
    from cerm._internal.structured import local_refit217 as lr
    X,Y=make_data(21000,21768);monkeypatch.setenv("CERM_MULTIOUTPUT_217","compact")
    a=CERMRegressor(random_state=21768).fit(X,Y)
    assert a.fit_diagnostics_["local_refit217"]=="converged"
    monkeypatch.setattr(lr,"local_complement",lambda *a,**k:(None,{"local_refit217":"certificate_failure"}))
    b=CERMRegressor(random_state=21768).fit(X,Y)
    assert b.fit_diagnostics_["local_refit217"]=="certificate_failure"
    np.testing.assert_allclose(a.predict(X[:500]),b.predict(X[:500]),atol=1e-8,rtol=1e-8)
    m=CERMRegressor().fit(X[:1000],Y[:1000])
    assert not m.fit_diagnostics_["logarithmic_pilot"] and "local_refit217" not in m.fit_diagnostics_
    w=CERMRegressor().fit(X[:1000],Y[:1000],sample_weight=np.linspace(.5,1.5,1000))
    assert w.fit_diagnostics_["weighted"] and "space217" not in w.fit_diagnostics_
