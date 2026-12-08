"""Parent-function perturbations: conditional varying coefficient spaces.
Parent values cached once per region/round. For each stochastic
parent/direction pair, accumulate weighted hat moments once at finest
resolution, then restrict to coarse grids. Shape solve exact, screen heuristic.
"""
import numpy as np
from .discovery import coordinate,seeds
from .perturb import randdir
from .fast_hat import coordinate_t,penalty
from .growth import hats
from .nested import raw_mom,center_mom,restrict
from .regional import chol,inv,sym

def parent_val(C,p):
 rec,mu,sd=p
 return np.clip((coordinate(C,rec)-mu)/sd,-3.,3.)

def value(C,rec):
 _,p,recs,mu,sd,w,scale,k,mean,c,bd=rec
 phi=parent_val(C,p)
 U=np.clip((np.column_stack([coordinate(C,r) for r in recs])-mu)/sd,-3.,3.)
 t=coordinate_t(U,w,scale)
 return phi*(np.interp(t,np.linspace(0,1,k),c)-mean@c)

def parents(sc,root_recs):
 b=sc.b;C=b.coords;r=sc.r
 pool=[]
 # Use root atoms as functions on the clipped local geometry.
 # Actual root coefficients only prioritize parents; do not claim
 # these values equal the global design for raw/projection atoms.
 for j,q in enumerate(root_recs):
  if q[0]=='one':continue
  pool.append((float(abs(sc.J.z[j])*max(b.F[:,j].std(),1e-12)),('root_atom',q)))
 for j,q in enumerate(b.recs):
  if q[0]=='one':continue
  pool.append((float(abs(sc.J.u[sc.i][j])*max(b.A[:,j].std(),1e-12)),q))
 pool.sort(key=lambda x:x[0],reverse=True)
 P=[];spec=[]
 for _,q in pool:
  z=coordinate(C,q);mu=float(z.mean());sd=float(z.std())
  if sd<1e-7:continue
  z=np.clip((z-mu)/sd,-3,3)
  if any(abs(z@a)>.97*np.linalg.norm(z)*np.linalg.norm(a) for a in P):continue
  spec.append((q,mu,sd));P.append(z)
  if len(P)>=8:break
 return spec,np.column_stack(P) if P else np.empty((len(r),0))

def pair_screen(U,P,r,rng,m):
 n,d=U.shape;w,_=randdir(rng,d,m,seeds(U,r))
 for j in range(min(d,m)):w[:,j]=np.eye(d)[:,j]
 w/=np.maximum(np.linalg.norm(w,axis=0),1e-20)
 ip=rng.integers(P.shape[1],size=m)
 for j in range(min(P.shape[1],m)):ip[j]=j
 T=U@w;scale=np.maximum(T.std(0),.1);T=np.clip((T/scale+3)/6,0,1)
 phi=P[:,ip];q=phi*r[:,None];p2=phi*phi
 ans=np.zeros(m)
 for k in (8,16):
  ix=np.minimum((T*k).astype(np.int32),k-1)+k*np.arange(m)[None,:]
  a=np.bincount(ix.ravel(),weights=q.ravel(),minlength=k*m).reshape(m,k)
  b=np.bincount(ix.ravel(),weights=p2.ravel(),minlength=k*m).reshape(m,k)
  h=a-b*(q.sum(0)/np.maximum(p2.sum(0),1e-12))[:,None]
  ans=np.maximum(ans,np.sum(h*h/(b+3),axis=1)/np.sqrt(k))
 keep=[]
 for j in np.argsort(-ans,kind='stable'):
  if any(ip[j]==ip[l] and abs(w[:,j]@w[:,l])>.995 for l in keep):continue
  keep.append(j)
  if len(keep)>=4:break
 return [(int(ip[j]),w[:,j],float(scale[j]),T[:,j]) for j in keep]

def moments(X,r,p,t,ks,native=True):
 out={};K=max(ks)
 if native:
  raw=raw_mom(X,r,p,t,K);mu=raw[3]/max(raw[-1][0],1e-30);tr=center_mom(raw,mu)
  for k in ks:
   if k==K:out[k]=(*tr[:3],mu)
   else:
    R=hats(np.linspace(0,1,K),k);a=restrict(tr,R);out[k]=(*a[:3],mu@R)
 else:
  for k in ks:
   B=hats(t,k);mu=(p*p)@B/max(p@p,1e-30);Z=p[:,None]*(B-mu)
   out[k]=(X.T@Z,Z.T@Z,Z.T@r,mu)
 return out

def propose(sc,U,recs,mu,sd,rng,n,mode,root_recs,cache):
 spec,P=cache
 if not len(spec):return [],0
 ks=[k for k in (9,17,33,65) if k<=max(9,len(U)//6)]
 out=[];calls=0
 for j,w,scale,t in pair_screen(U,P,sc.r,rng,n):
  p=P[:,j]
  for k,(C,D,h,mean) in moments(sc.X,sc.r,p,t,ks,mode!='parentdense').items():
   R=penalty(k);S=sym(D-C.T@inv(sc.L,C)+sc.lam*R)
   c=inv(chol(S),h);g=float(h@c);calls+=1
   a=np.sqrt(max(float(c@R@c),1e-30));c=c/a
   bd=3.*max(abs(c.min()-mean@c),abs(c.max()-mean@c))
   out.append((g,('parenthat',spec[j],recs,mu,sd,w,scale,k,mean,c,float(bd))))
 return out,calls
