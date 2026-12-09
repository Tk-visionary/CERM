"""Experimental bounded-pilot multiclass mixture, Stage227 frozen arm."""
import numpy as np
from scipy.special import softmax
from scipy.optimize import minimize, minimize_scalar
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split, StratifiedKFold
from . import multiclass_basis as mb
from .regional import localcoords
from .fast_multiclass227 import solve
from .native_multiclass227 import posterior
from ..._portable.primitives import base_u
from ..._portable.multiclass_mix import (local_experts,experts,mix,gate_features,sharp)

def solver_mode(p,k):
    return "block" if k<=6 or p<=100 else "shared"

def proto(C,Y,P,seed,count=8):
 n,k=Y.shape;labels=Y.argmax(1)
 specs=[];scales=[];parts=[];maps=[]
 for mode in (0,1):
  desc=mb.metric(C,Y,mode)
  T=np.column_stack([base_u(C,q) for q in desc])
  centers=[];classes=[]
  for c in range(k):
   ids=np.flatnonzero(labels==c)
   if not len(ids):continue
   # Density centers, not solely hardest outliers.
   km=KMeans(n_clusters=min(count,len(ids)),n_init=1,max_iter=20,random_state=seed+c+mode*k)
   km.fit(T[ids])
   centers.extend(km.cluster_centers_);classes.extend([c]*len(km.cluster_centers_))
  centers=np.asarray(centers);classes=np.asarray(classes)
  D=np.maximum((T*T).sum(1)[:,None]+(centers*centers).sum(1)-2*T@centers.T,0)
  k0=max(3,min(n-1,int(n*.04)))
  bw=np.sqrt(np.maximum(np.partition(D,k0,axis=0)[k0],1e-8))
  for fac in (.65,1.3):
   # Single bandwidth per class retains comparable density maps.
   for c in range(k):
    ids=np.flatnonzero(classes==c)
    if not len(ids):continue
    h=max(float(np.median(bw[ids]))*fac,1e-4)
    Z=np.exp(-.5*D[:,ids]/h**2);m=Z.mean(0);sd=np.maximum(Z.std(0),.04)
    specs.append(('k',desc,centers[ids].copy(),h,m.copy()));scales.append(sd);parts.append((Z-m)/sd)
    maps.append(sd/len(ids))
 Z=np.column_stack(parts)
 U=np.zeros((Z.shape[1],len(maps)));off=0
 for j,v in enumerate(maps):
  U[off:off+len(v),j]=v;off+=len(v)
 std=np.maximum((Z@U).std(0),.04);U/=std
 return specs,scales,Z,U

def donors(basis,X,Y):
    C=localcoords(basis.grammar.coords(X));d=X.shape[1];views=[]
    for mode in (0,1):
        desc=mb.metric(C,Y,mode)
        Z=np.column_stack([base_u(C,q) for q in desc])
        views.append((desc,np.ascontiguousarray(Z[:,:d],dtype=np.float32),
                      np.ascontiguousarray(Z[:,d:],dtype=np.float32)))
    return dict(labels=Y.argmax(1).astype(np.int32),views=views)

def fit_gate(p,qs,Y):
    Q=np.stack(qs,axis=1);G=gate_features(p,Q.mean(1))
    g,e=G.shape[1],Q.shape[1]
    pt=np.sum(p*Y,1);d=np.einsum("nek,nk->ne",Q,Y)-pt[:,None]
    T=(G[:,:,None]*d[:,None,:]).reshape(len(p),-1)
    def fun(t):
        v=np.maximum(pt+T@t,1e-15)
        return -np.log(v).sum()+3.*np.sum(t*t),-T.T@(1/v)+6.*t
    cons=dict(type="ineq",fun=lambda t:.8-t.reshape(g,e).sum(1),
              jac=lambda t:-np.kron(np.eye(g),np.ones((1,e))))
    z=np.zeros(g*e)
    opt=minimize(fun,z,jac=True,bounds=[(0,.8)]*(g*e),constraints=[cons],
                 method="SLSQP",options=dict(maxiter=100,ftol=1e-9))
    if not np.isfinite(opt.x).all():return z.reshape(g,e)
    w=np.maximum(opt.x.reshape(g,e),0.)
    w/=np.maximum(1.,w.sum(1,keepdims=True)/.8)
    return w if fun(w.ravel())[0]<=fun(z)[0]+1e-9 else z.reshape(g,e)

def split(ids,labels,size,seed):
    if size>=len(ids):return ids
    # Small minority classes can be omitted by stratified allocation.
    # Reject the experimental route rather than constructing invalid donors.
    selected,_=train_test_split(ids,train_size=size,random_state=seed,stratify=labels[ids])
    return selected

def fit(X,Y,seed):
    n=len(X);k=Y.shape[1];labels=Y.argmax(1)
    if n<256 or k<3 or k>32 or X.shape[1]>64 or np.bincount(labels,minlength=k).min()<4:
        return None,dict(multiclass_structure="227_not_applicable")
    try:
        a,b=train_test_split(np.arange(n),test_size=max(k,int(.22*n)),
                             random_state=seed+2102,stratify=labels)
        m=min(len(a),max(12*k,int(np.ceil(16*np.log(n)**2))))
        ix=split(a,labels,m,seed+22304)
        refs=split(a,labels,min(len(a),3*m,32768),seed+22631)
        c=np.arange(len(b))
        if len(c)>m:c=split(c,labels[b],m,seed+22634)
    except ValueError:
        return None,dict(multiclass_structure="227_insufficient_inner_classes")
    if np.bincount(labels[b],minlength=k).min()<3 or any(
            len(np.unique(labels[v]))!=k for v in (a,ix,refs,b[c])):
        return None,dict(multiclass_structure="227_insufficient_inner_classes")
    basis=mb.LocalSpanBasis(seed);basis.fit_transform(X[a],Y[a]);g=basis.grammar;p=basis.width_
    A=basis.transform(X[ix]);B=basis.transform(X[b]);lam=.5;eta=2.
    pen=mb.pen(p,lam*m/len(a));elam=eta*m/len(a)
    beta,dg=solve(A,Y[ix],pen,mode=solver_mode(p,k),tol=.003)
    if not dg.get("converged",False):return None,dict(multiclass_structure="227_inner_not_converged")
    froot=B@beta;best=mb.val_loss(Y[b],froot)
    C=localcoords(g.coords(X[ix]));V=localcoords(g.coords(X[b]));P=softmax(A@beta,axis=1)
    specs,scales,Z,U=proto(C,Y[ix],P,seed);r=Y[ix]-P
    h=np.maximum(np.mean(P*(1-P),axis=1),.015)
    comp=mb.compress(A,Z,r,h,pen,beta,elam)
    if comp is not None:U=np.column_stack([U,comp[0]])
    W=mb.normalized_design(V,specs,scales)@U
    f0,pr=mb.profile_geometry(A,beta,pen,Z)
    f,z,valid,_=mb.conditional_fit(A,B,Y[ix],beta,pen,Z@U,W,elam,f0,pr@U)
    now=mb.val_loss(Y[b],f);yes,mu,guard=mb.decision(best,now)
    pc=softmax(froot,axis=1)
    for u,v in StratifiedKFold(n_splits=3,shuffle=True,random_state=seed+22610).split(b,labels[b]):
        if valid and mb.decision(best[u],now[u])[0]:pc[v]=softmax(f[v],axis=1)
    if yes and valid:beta=z;mb.finish(basis,specs,scales,U)
    pp=np.r_[mb.pen(p,lam),np.full(basis.width_-p,eta)]
    state=donors(basis,X[refs],Y[refs])
    Q=local_experts(localcoords(g.coords(X[b[c]])),state,posterior)
    temp=[]
    for q in Q:
        t=minimize_scalar(lambda t:-np.log(np.maximum(np.sum(sharp(q,t)*Y[b[c]],1),1e-15)).sum()+12*(t-1)**2,
                          bounds=(.7,2.5),method="bounded").x
        temp.append(float(t))
    state["scales"]=np.asarray(temp)
    state["gate"]=fit_gate(pc[c],experts(pc[c],Q,temp),Y[b[c]])
    full=basis.transform(X);beta,dg=solve(full,Y,pp,beta,mode=solver_mode(full.shape[1],k),tol=.003)
    if not dg.get("converged",False):return None,dict(multiclass_structure="227_final_not_converged")
    dg.update(multiclass_structure="227_mixture",pilot=len(ix),reference=len(refs),calibration=len(c),
              selected_width=full.shape[1]-p,basis_width=full.shape[1],weighted=False,
              structure_gain=mu,structure_guard=guard)
    return (basis,beta,state,dg),{}
