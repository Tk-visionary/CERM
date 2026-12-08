"""Conditional optimal function synthesis in structured candidate spans.
All spans formed from inner-training data, shared between marginal and
conditional ablations. Original validation selects and scalar joint
ridge commits. No claim of reduced statistical degrees of freedom.
"""
import numpy as np
from scipy.linalg import block_diag
from scipy.spatial import cKDTree
from .discovery import coordinate,feature_views,smooth,local_problem
from .regional import chol,inv,sym,bounds
from .growth import hats,lattice

def base_u(C,desc):
 rec,mu,sd=desc
 return np.clip((coordinate(C,rec)-mu)/sd,-3,3)

def uni(C,spec):
 _,desc,k,mean=spec
 return smooth(base_u(C,desc),k)[0]-mean

def tensor(C,spec):
 _,d1,d2,k,mean=spec
 a=smooth(base_u(C,d1),k)[0];b=smooth(base_u(C,d2),k)[0]
 return (a[:,:,None]*b[:,None,:]).reshape(len(a),k*k)-mean

def kernel(C,spec):
 _,desc,centers,h,mean=spec
 U=np.column_stack([base_u(C,q) for q in desc])
 dist=np.maximum(np.sum(U*U,1)[:,None]+np.sum(centers*centers,1)-2*U@centers.T,0.)
 Q=np.exp(-.5*dist/(h*h))
 return Q-mean

def mat(C,spec):
 if spec[0]=='u':return uni(C,spec)
 if spec[0]=='t':return tensor(C,spec)
 return kernel(C,spec)

def eval_span(C,rec):
 _,specs,cs,bd=rec
 out=np.zeros(len(C[0]))
 for sp,c in zip(specs,cs):out+=mat(C,sp)@c
 return out

def penalty(k,dim):
 D=np.diff(np.eye(k),n=2,axis=0);R=D.T@D
 if dim==2:R=np.kron(R,np.eye(k))+np.kron(np.eye(k),R)
 return np.eye(R.shape[0])+2*R

def make_unis(U,desc,k):
 B=[];spec=[];R=[]
 for j,q in enumerate(desc):
  Z=smooth(U[:,j],k)[0];m=Z.mean(0);B.append(Z-m);spec.append(('u',q,k,m));R.append(penalty(k,1))
 return B,spec,R

def pair_rank(U,r,k=7):
 B=[smooth(U[:,j],k)[0] for j in range(U.shape[1])]
 B=[Z-Z.mean(0) for Z in B]
 out=[]
 for i in range(len(B)):
  for j in range(i+1,len(B)):
   H=B[i].T@(r[:,None]*B[j])
   den=max(np.sqrt(np.sum(B[i]**2)*np.sum(B[j]**2)),1e-30)
   out.append((np.linalg.norm(H)/den,i,j))
 return sorted(out,reverse=True)

def make_pairs(U,desc,r,k,top):
 B=[];spec=[];R=[];rank=pair_rank(U,r)
 for _,i,j in rank[:top]:
  a=smooth(U[:,i],k)[0];b=smooth(U[:,j],k)[0];Z=(a[:,:,None]*b[:,None,:]).reshape(len(U),k*k)
  m=Z.mean(0);B.append(Z-m);spec.append(('t',desc[i],desc[j],k,m));R.append(penalty(k,2))
 return B,spec,R

def make_kernel(U,desc,rng,k):
 # Deterministic seed + farthest-first coverage on training only.
 centers=[];mind=np.full(len(U),np.inf);j=int(rng.integers(len(U)))
 for _ in range(min(k,len(U))):
  centers.append(U[j]);d=np.sum((U-U[j])**2,1);mind=np.minimum(mind,d);j=int(mind.argmax())
  if mind[j]<1e-10:break
 centers=np.asarray(centers);dist=np.maximum(np.sum(U*U,1)[:,None]+np.sum(centers*centers,1)-2*U@centers.T,0.)
 # Typical nearest-center distance with positive floor.
 h=max(float(np.sqrt(np.median(dist.min(1))))*1.5,.15)
 Q=np.exp(-.5*dist/h**2);m=Q.mean(0)
 return [Q-m],[('k',tuple(desc),centers,h,m)],[np.eye(len(centers))]

def combine(*v):
 return tuple([a for t in v for a in t[i]] for i in range(3))

def families(C,r,root_recs,local_recs,seed,composed,kernel_on):
 rng=np.random.default_rng(seed);n=len(r)
 for U,recs,mu,sd,mode in feature_views(C,r,root_recs,local_recs,composed):
  desc=tuple((a,float(b),float(c)) for a,b,c in zip(recs,mu,sd))
  # Resolution selected as a candidate, not optimized against test data.
  for k in (9,33):
   if k>max(9,n//6):continue
   # Top four at high resolution to bound active width.
   m=len(desc) if k==9 else min(4,len(desc))
   yield mode+'_add'+str(k),make_unis(U[:,:m],desc[:m],k)
  if n>=96 and len(desc)>=2:
   A=make_unis(U,desc,9)
   T=make_pairs(U,desc,r,7,2 if n<500 else 4)
   yield mode+'_tensor',T
   yield mode+'_joint',combine(A,T)
  if kernel_on:
   for k in (24,64):
    if k>n//3:continue
    yield mode+'_kernel'+str(k),make_kernel(U,desc,rng,k)
   # Narrow predictive subspaces. This allows fine residual structure
   # in one or two variables without splitting the training sample.
   for j in range(min(2,len(desc))):
    k=65 if n>=500 else 17
    if k<=max(17,n//5):
     yield mode+'_fine'+str(j),make_unis(U[:,j:j+1],desc[j:j+1],k)

def shape_bound(spec,c):
 if spec[0] in ('u','t'):
  m=spec[-1];v=float(m@c)
  return max(abs(float(c.min())-v),abs(float(c.max())-v))
 # Every RBF takes values in [0,1], not a partition of unity.
 m=spec[-1];v=float(m@c)
 return max(abs(float(np.minimum(c,0).sum())-v),abs(float(np.maximum(c,0).sum())-v))

def solve_span(X,L,r,lam,B,specs,Rs,conditional):
 Z=np.column_stack(B)
 R=lam*block_diag(*Rs)
 D=Z.T@Z;h=Z.T@r;C=X.T@Z
 S=sym(D-C.T@inv(L,C)+R)
 c=inv(chol(S if conditional else D+R),h)
 scale=np.sqrt(max(float(c@R@c/lam),1e-30));c=c/scale
 f=Z@c
 gain=float((f@r)**2/max(f@f-(X.T@f)@inv(L,X.T@f)+lam,1e-30))
 if conditional:
  # Compression exactly preserves optimized full-block ridge gain.
  orig=float(h@inv(chol(S),h))
  if not np.isclose(orig,gain,rtol=1e-7,atol=1e-8):raise ArithmeticError('span normalization')
 cs=[];j=0
 for z in B:
  cs.append(c[j:j+z.shape[1]]);j+=z.shape[1]
 bd=float(sum(shape_bound(s,c) for s,c in zip(specs,cs)))
 return gain,('vspan',tuple(specs),tuple(cs),bd),len(c)

def grow(J,blocks,ids,root_recs,mode,steps,initial,cap):
 hist=[];stats=[];max_error=0.
 for step in range(steps):
  changed=False
  for i,b in enumerate(blocks):
   if len(b.recs)>=cap:continue
   X,r,P=local_problem(J,b,i);L=chol(X.T@X+P)
   best=None;attempts=0;maxwidth=0
   for name,(B,specs,R) in families(b.coords,r,root_recs,b.recs,16311+step*137+i,mode=='spancompose',mode in ('spankernel','spancompose')):
    if not B:continue
    gain,rec,width=solve_span(X,L,r,b.lam,B,specs,R,mode!='spanmarginal')
    z=eval_span(b.coords,rec)[:,None];v=eval_span(b.vcoords,rec)[:,None]
    q=J.trial(i,b.trial(z,v,[rec],()));attempts+=1;maxwidth=max(width,maxwidth)
    err=abs(q['gain']-gain)/max(1.,gain);max_error=max(max_error,err)
    if err>1e-7:raise ArithmeticError('span gain mismatch')
    if not all(abs(u)@bounds(bb.recs+[rec] if j==i else bb.recs)<=6. for j,(bb,u) in enumerate(zip(blocks,q['u']))):continue
    if q['loss']>=J.loss-.0003*max(initial,1e-9):continue
    if best is None or q['loss']<best[0]:best=(q['loss'],q,name,width)
   stats.append(dict(region=int(ids[i]),step=step,attempts=attempts,maxwidth=maxwidth))
   if best is not None:
    _,q,name,width=best;J.accept(q);changed=True
    hist.append(dict(region=int(ids[i]),family=name,raw_width=width,gain=q['gain'],loss=q['loss']))
  if not changed:break
 return dict(history=hist,stats=stats,max_gain_error=max_error)
