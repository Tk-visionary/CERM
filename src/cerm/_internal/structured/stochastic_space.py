"""Stochastic search of function spaces, not just individual atoms.
Exact conditional fit inside each selected span. All ranking before
the fixed 8 validation trials uses inner-training labels only.
"""
import numpy as np
from .regional import chol,inv,sym
from .discovery import feature_views,seeds,Problem,eval_atom
from .perturb import Score,draw,raw,normal,record,value,randdir
def eval_space(C,rec):
 _,atoms,c,bd=rec
 return sum(a*value(C,r) for a,r in zip(c,atoms))

def scalar(C,rec):
 if rec[0]=='parenthat':
  from .parent_mutation import value as parent_value
  return parent_value(C,rec)
 if rec[0]=='hatshape':
  from .fast_hat import value as hat_value
  return hat_value(C,rec)
 if rec[0]=='vshape':return eval_atom(C,rec)
 if rec[0]=='perturbspan':return eval_space(C,rec)
 return value(C,rec)

def solve_space(sc,Z,R,recs):
 C=sc.X.T@Z;Q=inv(sc.L,C)
 H=sym(Z.T@Z-C.T@Q);h=Z.T@sc.r
 c=inv(chol(H+R),h);g=float(h@c)
 a=np.sqrt(max(float(c@R@c/sc.lam),1e-30));c=c/a
 rec=('perturbspan',tuple(recs),c,float(abs(c)@np.array([r[-1] for r in recs])))
 return g,rec

def spans(sc,U,recs,mu,sd,rng,n):
 dirs=seeds(U,sc.r);W,D,B,E,k=draw(rng,U.shape[1],n,dirs)
 Z,m,s,bd=normal(raw(U,W,D,B,E,k),k);g,Q,a=sc.train(Z)
 ids=[];V=[]
 for j in np.argsort(-g,kind='stable'):
  p=(W[:,j],D[:,j],B[j],E[j],k[j]);r=record(recs,mu,sd,p,m[j],s[j],bd[j])
  if not sc.valid(r,Q[:,j],a[j]):continue
  z=Z[:,j];v=z/max(np.linalg.norm(z),1e-30)
  if any(abs(q@v)>.97 for q in V):continue
  ids.append((j,r));V.append(v)
  if len(ids)>=24:break
 out=[(float(g[j]),r) for j,r in ids[:4]]
 if len(ids)<4:return out
 # Grow nested spans using exact conditional Gram over at most24 atoms.
 ix=[j for j,_ in ids];Z=Z[:,ix]
 C=sc.X.T@Z;K=sym(Z.T@Z-C.T@inv(sc.L,C));h=Z.T@sc.r
 used=[];order=[];avail=set(range(len(ids)))
 for _ in range(min(16,len(ids))):
  L=chol(K[np.ix_(used,used)]+sc.lam*np.eye(len(used))) if used else None
  a=inv(L,h[used]) if used else np.empty(0)
  k0=sorted(avail);C=K[np.ix_(used,k0)];S=np.diag(K)[k0]+sc.lam
  if used:S=S-np.sum(C*inv(L,C),axis=0)
  gain=(h[k0]-C.T@a)**2/np.maximum(S,1e-12)
  q=k0[int(np.argmax(gain))];avail.remove(q);used.append(q)
  if len(used) in (4,8,16):
   rs=[ids[j][1] for j in used]
   # fixed complexity penalty, not selected with validation labels.
   gg,rec=solve_space(sc,Z[:,used],2*sc.lam*np.eye(len(used)),rs)
   out.append((gg,rec))
 return out

def bin_scores(U,W,r):
 # Full-row grouped residual moments, cheap smooth-resolution proxy.
 T=U@W;T/=np.maximum(T.std(0),.1);n,m=T.shape;out=np.zeros(m)
 for k in (8,16):
  ix=np.clip(((T+3)*k/6).astype(np.int32),0,k-1)+k*np.arange(m)[None,:]
  count=np.bincount(ix.ravel(),minlength=k*m).reshape(m,k)
  h=np.bincount(ix.ravel(),weights=np.broadcast_to(r[:,None],ix.shape).ravel(),minlength=k*m).reshape(m,k)
  out=np.maximum(out,np.sum(h*h/(count+3.),axis=1)/np.sqrt(k))
 return out

def directions(U,r,rng,n,evolve):
 d=U.shape[1];seed=seeds(U,r);bank=[];parents=[];waves=(2 if evolve in ("short","vector2") else 1 if evolve=="seed" else 4) if evolve else 1
 for j in range(waves):
  m=n//4+(j<n%4) if isinstance(evolve,str) else n//waves+(j<n%waves)
  if isinstance(evolve,str) and evolve.startswith("vector"):
   from .vector_rng import draw as vector_draw
   W=vector_draw(rng,d,m,seed)
  else:
   from .rng_reuse import directions_only
   W=directions_only(rng,d,m,seed,min(len(seed),m) if j==0 else m//2 if parents else 0)
  if j==0:
   for k,s in enumerate(seed[:m]):W[:,k]=s
  elif parents:
   for k in range(m//2):
    p=parents[int(rng.integers(len(parents)))];W[:,k]=p+rng.normal(0,(.04,.12,.3)[int(rng.integers(3))],size=d)
  W/=np.maximum(np.linalg.norm(W,axis=0),1e-20)
  g=bin_scores(U,W,r)
  bank.extend((float(q),w.copy()) for q,w in zip(g,W.T))
  tol=1e-10*max(1.,float(r@r))
  bank.sort(key=lambda z:round(z[0]/tol),reverse=True);bank=bank[:16]
  parents=[w for _,w in bank[:4]]
 keep=[]
 for g,w in bank:
  if any(abs(w@v)>.995 for v in keep):continue
  keep.append(w)
  if len(keep)>=4:break
 return keep

def splines(sc,U,recs,mu,sd,rng,n,mode):
 ws=directions(U,sc.r,rng,n,mode!='spline');out=[];calls=0;best=[]
 for k in (9,17,33):
  if k>max(9,len(U)//6):continue
  pr=Problem(sc.X,sc.r,sc.L@sc.L.T-sc.X.T@sc.X,U,k,sc.lam)
  for w in ws:
   g,u,c,bd=pr.compile(w);rec=('vshape',recs,mu,sd,u,k,c,bd)
   out.append((g,rec));best.append((g,w,pr));calls+=1
 if mode=='splhyb' and best:
  for g,w,pr in sorted(best,key=lambda q:q[0],reverse=True)[:1]:
   old=pr.calls;w=pr.optimize(w,8);g,u,c,bd=pr.compile(w);calls+=pr.calls-old
   out.append((g,('vshape',recs,mu,sd,u,pr.k,c,bd)))
 return out,calls

def grow(J,blocks,ids,root_recs,mode,steps,initial,cap):
 import re
 kind,m=re.fullmatch(r'([a-z]+)([0-9]+)',mode).groups();m=int(m)
 threshold=0.
 if kind in ('hatshortstop','hatseedstop'):
  threshold=.04;kind=kind[:-4]
 if kind.startswith('hatstop'):
  threshold={'hatstopa':.02,'hatstopb':.04,'hatstopc':.06}[kind];kind='hatevo'
 hist=[];stats=[];maxerr=0.;maxval=0.;spaces={};view_cache={}
 for step in range(steps):
  changed=False;before=J.loss
  for i,b in enumerate(blocks):
   if len(b.recs)>=cap:continue
   if kind in ("hatevo","hatshort","hatseed","hatvector","hatvectorb"):
    from .schur_score import Score as SchurScore
    sc=SchurScore(J,b,i)
   else:sc=Score(J,b,i)
   pool=[];calls=0
   if kind.startswith("hatrecycle"):views=[]
   else:
    from .cached_views import Views
    if i not in view_cache:view_cache[i]=Views(b.coords)
    views=view_cache[i].select(sc.r)
   rng=np.random.default_rng(16601+step*173+i*7919+len(b.y)*3)
   if kind.startswith('hatrecycle'):
    from .recycle import create
    if i not in spaces:spaces[i]=create(sc,root_recs,rng,m,kind)
    for sp in spaces[i]:pool.extend(sp.propose(sc))
    calls=len(pool)
   if kind.startswith('parent'):
    from .parent_mutation import parents,propose as parent_propose
    cache=parents(sc,root_recs)
   for U,recs,mu,sd,_ in views:
    if kind=='rspan':z=spans(sc,U,recs,mu,sd,rng,m//len(views))
    elif kind.startswith('parent'):
     from .fast_hat import propose as hat_propose
     q=max(4,m//len(views))
     if kind=='parentmix':
      z,c=hat_propose(sc,U,recs,mu,sd,rng,q//2,'hatevo')
      zz,cc=parent_propose(sc,U,recs,mu,sd,rng,q-q//2,kind,root_recs,cache)
      z+=zz;c+=cc
     else:z,c=parent_propose(sc,U,recs,mu,sd,rng,q,kind,root_recs,cache)
     calls+=c
    elif kind.startswith('hat'):
     from .fast_hat import propose
     z,c=propose(sc,U,recs,mu,sd,rng,m//len(views),kind);calls+=c
    else:
     z,c=splines(sc,U,recs,mu,sd,rng,m//len(views),kind);calls+=c
    pool.extend(z)
   if not pool:continue
   tol=1e-10*max(1.,float(sc.r@sc.r))
   pool.sort(key=lambda p:round(p[0]/tol),reverse=True)
   # Full original train conditional gain and exact bound check, then
   # at most eight validation trials. All candidates' internal shapes
   # were already fit on train. Include a fixed fraction single atoms
   # in rspan to avoid monopolizing by larger effective degrees of freedom.
   recs=[];Z=[];scores=[]
   if kind in ("hatevo","hatshort","hatseed","hatvector","hatvectorb"):
    from .fast_hat import cached_values
    for lo in range(0,len(pool),8):
     cand=pool[lo:lo+8];rr=[r for _,r in cand]
     ZZ=cached_values(b.coords,rr);gg,QQ,aa=sc.train(ZZ)
     for j,(g,r) in enumerate(cand):
      if abs(gg[j]-g)>1e-7*max(1.,g):raise ArithmeticError(("span gain",gg[j],g))
      if sc.valid(r,QQ[:,j],aa[j]):recs.append(r);Z.append(ZZ[:,j]);scores.append(g)
      if len(recs)>=8:break
     if len(recs)>=8:break
    if not recs:continue
    Z=np.column_stack(Z);W=cached_values(b.vcoords,recs)
   else:
    for g,r in pool:
     z=scalar(b.coords,r);gg,Q,a=sc.train(z[:,None])
     if abs(gg[0]-g)>1e-7*max(1.,g):raise ArithmeticError(("span gain",gg[0],g))
     if sc.valid(r,Q[:,0],a[0]):recs.append(r);Z.append(z);scores.append(g)
     if len(recs)>=8:break
    if not recs:continue
    Z=np.column_stack(Z);W=np.column_stack([scalar(b.vcoords,r) for r in recs])
   g,Q,a=sc.train(Z);v=sc.val(W,Q,a)
   stats.append(dict(region=int(ids[i]),step=step,generated=m,shape_fits=calls,val_trials=len(recs),best_train_gain=float(max(g)),best_val_gain=float(max(v))))
   for j in np.argsort(-np.round(v/tol),kind='stable'):
    if g[j]<1e-8 or v[j]<=.0003*max(initial,1e-9):break
    q=J.trial(i,b.trial(Z[:,j:j+1],W[:,j:j+1],[recs[j]],()))
    err=abs(q['gain']-g[j])/max(1.,g[j]);ve=abs(J.loss-q['loss']-v[j])/max(1.,J.loss)
    maxerr=max(maxerr,err);maxval=max(maxval,ve)
    if max(err,ve)>1e-7:raise ArithmeticError('score mismatch')
    J.accept(q);changed=True
    r=recs[j]
    hist.append(dict(region=int(ids[i]),family=r[0],width=len(r[1]) if r[0]=='perturbspan' else r[5] if r[0]=='vshape' else r[6] if r[0]=='hatshape' else r[7] if r[0]=='parenthat' else 1,gain=float(g[j]),val_gain=float(v[j]),loss=float(q['loss'])))
    break
  if not changed or (threshold and before-J.loss<threshold*max(before,1e-12)):break
 return dict(history=hist,stats=stats,max_gain_error=maxerr,max_val_error=maxval)
