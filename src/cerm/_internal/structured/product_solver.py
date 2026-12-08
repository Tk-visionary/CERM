"""Conditional rank-one tensor discovery, exact alternating Rayleigh solves.
Each factor uses a centered smooth partition of unity. The two-factor
coefficient tensor has separable quadratic penalty. All optimization
uses training data, not validation. No full tensor design formed.
"""
import numpy as np
from scipy.linalg import solve_triangular
from .discovery import coordinate,feature_views,smooth,local_problem
from .regional import chol,inv,sym,bounds

def basis(C,desc,k):
 rec,mu,sd,mean=desc
 u=np.clip((coordinate(C,rec)-mu)/sd,-3,3)
 return smooth(u,k)[0]-mean

def eval_product(C,rec):
 _,d1,d2,k,c,d,bd=rec
 return (basis(C,d1,k)@c)*(basis(C,d2,k)@d)

def Rmat(k):
 D=np.diff(np.eye(k),n=2,axis=0)
 return np.eye(k)+2*D.T@D

def norm(c,R):
 return c/max(np.sqrt(max(float(c@R@c),0.)),1e-30)

class Conditional:
 def __init__(self,X,r,P,lam):
  self.X=X;self.r=r;self.L=chol(X.T@X+P);self.lam=lam
 def solve(self,B,f,R):
  Z=B*f[:,None];C=self.X.T@Z
  S=chol(sym(Z.T@Z-C.T@inv(self.L,C)+self.lam*R))
  h=Z.T@self.r;c=inv(S,h)
  return norm(c,R),float(h@c)
 def gain(self,z):
  c=self.X.T@z
  s=float(z@z-c@inv(self.L,c)+self.lam)
  return float((self.r@z)**2/max(s,1e-20))
 def alternate(self,B,D,b,R,sweeps):
  b=norm(b,R);a,g=self.solve(B,D@b,R)
  gains=[self.gain((B@a)*(D@b))]
  for _ in range(sweeps):
   b,g=self.solve(D,B@a,R);a,g=self.solve(B,D@b,R)
   gains.append(self.gain((B@a)*(D@b)))
   if gains[-1]+1e-8*max(1.,gains[-2])<gains[-2]:raise ArithmeticError('nonmonotone ALS')
   if gains[-1]-gains[-2]<1e-4*max(gains[-1],1e-12):break
  return a,b,gains

def build_pairs(U,recs,mu,sd,r,k):
 n,d=U.shape;R=Rmat(k);B=[];means=[];L=[];Wh=[]
 for j in range(d):
  Z=smooth(U[:,j],k)[0];m=Z.mean(0);Z=Z-m
  l=chol(Z.T@Z/n+.03*R)
  B.append(Z);means.append(m);L.append(l)
  Wh.append(solve_triangular(l,Z.T,lower=True,check_finite=False).T)
 pool=[]
 for i in range(d):
  for j in range(i+1,d):
   H=Wh[i].T@(r[:,None]*Wh[j])
   _,v,V=np.linalg.svd(H,full_matrices=False)
   a=solve_triangular(L[j].T,V[0],lower=False,check_finite=False)
   pool.append((float(v[0]),i,j,a))
 pool.sort(key=lambda x:x[0],reverse=True)
 ds=[(rec,float(m),float(s),mean) for rec,m,s,mean in zip(recs,mu,sd,means)]
 return [(sc,B[i],B[j],ds[i],ds[j],a,k,R) for sc,i,j,a in pool[:3]]

def proposals(J,b,i,root_recs,mode):
 X,r,P=local_problem(J,b,i);cp=Conditional(X,r,P,b.lam);n=len(r);out=[];ratios=[];solves=0
 for U,recs,mu,sd,view in feature_views(b.coords,r,root_recs,b.recs,mode=='productcompose'):
  for k in (7,13):
   if k*k>max(49,n//2):continue
   for sc,B,D,d1,d2,seed,k,R in build_pairs(U,recs,mu,sd,r,k):
    a,c,g=cp.alternate(B,D,seed,R,0 if mode=='productfixed' else 6)
    solves+=1+2*(len(g)-1)
    # Each centered probability basis is bounded by 2*max(abs(c));
    # sharper bound via extrema minus weighted mean.
    def bound(v,m):return max(abs(v.min()-m@v),abs(v.max()-m@v))
    bd=float(bound(a,d1[-1])*bound(c,d2[-1]))
    rec=('vproduct',d1,d2,k,a,c,bd)
    out.append((g[-1],rec));ratios.append(g[-1]/max(g[0],1e-30))
 return out,dict(solves=solves,gain_ratios=ratios)

def grow(J,blocks,ids,root_recs,mode,steps,initial,cap):
 hist=[];stats=[];max_error=0.
 for step in range(steps):
  changed=False
  for i,b in enumerate(blocks):
   if len(b.recs)>=cap:continue
   pool,d=proposals(J,b,i,root_recs,mode);best=None
   for gain,rec in pool:
    z=eval_product(b.coords,rec)[:,None];v=eval_product(b.vcoords,rec)[:,None]
    tr=b.trial(z,v,[rec],());q=J.trial(i,tr)
    err=abs(q['gain']-gain)/max(1.,gain);max_error=max(max_error,err)
    if err>1e-7:raise ArithmeticError(('product gain',err))
    if not all(abs(u)@bounds(bb.recs+[rec] if j==i else bb.recs)<=6. for j,(bb,u) in enumerate(zip(blocks,q['u']))):continue
    if q['loss']>=J.loss-.0003*max(initial,1e-9):continue
    if best is None or q['loss']<best['loss']:best=q
   stats.append(dict(region=int(ids[i]),step=step,attempts=len(pool),**d))
   if best is not None:
    J.accept(best);changed=True;rec=best['t']['recs'][0]
    hist.append(dict(region=int(ids[i]),knots=rec[3],learned_coordinates=sum(q[0][0] not in ('raw','rank') for q in rec[1:3]),gain=best['gain'],loss=best['loss']))
  if not changed:break
 return dict(history=hist,stats=stats,max_gain_error=max_error)
