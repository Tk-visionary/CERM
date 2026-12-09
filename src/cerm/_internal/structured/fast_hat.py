"""Nested hat-space perturbations with exact full-row conditional moments.
Identical directions, knots, penalty and selection in dense/native arms.
No approximated objective. One scan at finest resolution per direction.
"""
import numpy as np
from functools import lru_cache
from .growth import hats
from .regional import chol,inv,sym
from .discovery import coordinate
from .stochastic_space import directions
from .nested import raw_mom,center_mom,restrict

def coordinate_t(U,w,scale):
 return np.clip((U@w/scale+3.)/6.,0.,1.)

def value(C,rec):
 _,recs,mu,sd,w,scale,k,mean,c,bd=rec
 U=np.clip((np.column_stack([coordinate(C,r) for r in recs])-mu)/sd,-3.,3.)
 t=coordinate_t(U,w,scale)
 return np.interp(t,np.linspace(0.,1.,k),c)-mean@c

@lru_cache(None)
def restriction(K,k):return hats(np.linspace(0.,1.,K),k)

def moments(X,r,t,ks,native):
 n=len(t);K=max(ks);out={}
 if native:
  m=raw_mom(X,r,np.ones(n),t,K);mu=m[3]/n
  tr=center_mom(m,mu)
  for k in ks:
   if k==K:out[k]=(tr[0],tr[1],tr[2],mu)
   else:
    R=restriction(K,k);a=restrict(tr,R);out[k]=(a[0],a[1],a[2],mu@R)
 else:
  for k in ks:
   Z=hats(t,k);mu=Z.mean(0);Z-=mu
   out[k]=(X.T@Z,Z.T@Z,Z.T@r,mu)
 return out

@lru_cache(None)
def penalty(k):
 D=np.diff(np.eye(k),n=2,axis=0)
 return np.eye(k)+2*D.T@D

def propose(sc,U,recs,mu,sd,rng,n,mode):
 ws=directions(U,sc.r,rng,n,'vector2' if mode=='hatvectorb' else 'vector' if mode=='hatvector' else 'short' if mode=='hatshort' else 'seed' if mode=='hatseed' else mode=='hatevo')
 ks=[k for k in (9,17,33) if k<=max(9,len(U)//6)]
 if not ks:return [],0
 out=[];calls=0
 for w in ws:
  proj=U@w;scale=max(float(np.std(proj)),.1);t=np.clip((proj/scale+3.)/6.,0.,1.)
  if hasattr(sc,"solve") and mode!="hatdense":
   K=max(ks);C,D,h0,mu0=moments(sc.X,sc.r,t,[K],True)[K]
   M=sym(D-C.T@sc.solve(C));items=[]
   for k in ks:
    if k==K:items.append((k,M,h0,mu0))
    else:
     P=restriction(K,k);items.append((k,sym(P.T@M@P),P.T@h0,mu0@P))
  else:
   items=[(k,sym(D-C.T@(sc.solve(C) if hasattr(sc,"solve") else inv(sc.L,C))),h,mean) for k,(C,D,h,mean) in moments(sc.X,sc.r,t,ks,mode!='hatdense').items()]
  for k,M,h,mean in items:
   R=penalty(k);S=sym(M+sc.lam*R)
   c=inv(chol(S),h);g=float(h@c);calls+=1
   a=np.sqrt(max(float(c@R@c),1e-30));c=c/a
   bd=float(max(abs(c.min()-mean@c),abs(c.max()-mean@c)))
   out.append((g,('hatshape',recs,mu,sd,w,scale,k,mean,c,bd)))
 return out,calls

def cached_values(C,rr):
 views={};projs={};out=[]
 for rec in rr:
  _,recs,mu,sd,w,scale,k,mean,c,bd=rec
  key=id(recs)
  if key not in views:
   views[key]=np.clip((np.column_stack([coordinate(C,r) for r in recs])-mu)/sd,-3.,3.)
  q=(key,id(w))
  if q not in projs:projs[q]=coordinate_t(views[key],w,scale)
  out.append(np.interp(projs[q],np.linspace(0.,1.,k),c)-mean@c)
 return np.column_stack(out)
