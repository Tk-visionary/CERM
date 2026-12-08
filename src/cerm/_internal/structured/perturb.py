"""Batched stochastic nonlinear atoms with exact conditional gain.
No full candidate Gram. Training-only ranking/mutation; inner validation
only shortlists. All accepted atoms jointly refit in Stage137.
"""
import numpy as np
from scipy.optimize import minimize
from .discovery import coordinate,feature_views,seeds,local_problem
from .regional import chol,inv,bounds
from .path_solver import outside_val

KINDS=('sin','tanh','rbf','product','window')
def raw(U,W,D,B,E,k):
 t=U@W+B;v=U@D+E
 F=np.empty_like(t)
 for j in range(len(KINDS)):
  ix=np.flatnonzero(k==j);x=t[:,ix];y=v[:,ix]
  if j==0:F[:,ix]=np.sin(x)
  elif j==1:F[:,ix]=np.tanh(x)
  elif j==2:F[:,ix]=np.exp(-.5*x*x)
  elif j==3:F[:,ix]=np.tanh(x)*np.tanh(y)
  else:F[:,ix]=np.sin(x)*np.exp(-.5*y*y)
 return F

def value(C,rec):
 _,recs,mu,sd,w,d,b,e,k,m,s,bd=rec
 U=np.clip((np.column_stack([coordinate(C,r) for r in recs])-mu)/sd,-3.,3.)
 return (raw(U,w[:,None],d[:,None],np.array([b]),np.array([e]),np.array([k]))[:,0]-m)/s

class Score:
 def __init__(self,J,b,i):
  self.J=J;self.b=b;self.i=i
  self.X,self.r,P=local_problem(J,b,i)
  self.L=chol(self.X.T@self.X+P)
  self.V=np.column_stack([b.V,b.B]);self.K,self.v,self.e=outside_val(J,b,i)
  self.s=b.F.shape[1];self.lam=b.lam
 def train(self,Z):
  C=self.X.T@Z;Q=inv(self.L,C);h=Z.T@self.r
  S=np.sum(Z*Z,axis=0)-np.sum(C*Q,axis=0)+self.lam
  if np.any(S<=0):raise ArithmeticError('nonpositive conditional curvature')
  a=h/S;return h*a,Q,a
 def val(self,W,Q,a):
  D=(W-self.V@Q)*a
  root=Q[:self.s]*a
  return 2*(self.e@D-self.v@root)-np.sum(D*D,axis=0)-np.sum(root*(self.K@root),axis=0)
 def valid(self,rec,Q,a):
  J=self.J;root=Q[:self.s]*a
  for j,b in enumerate(J.blocks):
   u=J.u[j]-Q[self.s:]*a if j==self.i else J.u[j]+b.P@root
   v=abs(u)@bounds(b.recs)
   if j==self.i:v+=abs(a)*rec[-1]
   if v>6.:return False
  return True

def randdir(rng,d,m,dirs):
 W=np.zeros((d,m));D=np.zeros_like(W)
 counts=(1,2,3,d);scales=(.5,1.,2.,4.,8.)
 cdf=np.cumsum([.12,.24,.28,.24,.12]);cdf/=cdf[-1]
 for j in range(m):
  for A in (W,D):
   if rng.random()<.45 and dirs:
    z=dirs[int(rng.integers(len(dirs)))].copy()
    if rng.random()<.5:z+=rng.normal(0,.2,d)
   else:
    z=np.zeros(d);ix=rng.choice(d,min(d,counts[int(rng.integers(4))]),replace=False);z[ix]=rng.normal(size=len(ix))
   A[:,j]=z/max(np.linalg.norm(z),1e-12)*scales[int(np.searchsorted(cdf,rng.random(),side='right'))]
 return W,D

def draw(rng,d,m,dirs,parents=None):
 W,D=randdir(rng,d,m,dirs)
 B=rng.uniform(-3.,3.,m);E=rng.uniform(-3.,3.,m);k=rng.integers(len(KINDS),size=m)
 if parents:
  # Half of each wave remains global exploration.
  for j in range(m//2):
   w,d0,b,e,kk=parents[int(rng.integers(len(parents)))]
   amp=float(rng.choice([.08,.25,.6]));W[:,j]=w+rng.normal(size=d)*amp*max(np.linalg.norm(w),.5)/np.sqrt(d)
   D[:,j]=d0+rng.normal(size=d)*amp*max(np.linalg.norm(d0),.5)/np.sqrt(d)
   B[j]=b+rng.normal(0,amp);E[j]=e+rng.normal(0,amp)
   k[j]=kk if rng.random()<.85 else int(rng.integers(len(KINDS)))
 return W,D,B,E,k

def normal(F,k):
 m=F.mean(0);s=np.maximum(F.std(0),.15)
 lo=np.where(k==2,0.,-1.)
 bd=np.maximum(abs(lo-m),abs(1.-m))/s
 return (F-m)/s,m,s,bd

def refine(sc,U,w,d,b,e,k,steps=8):
 # Scalar normalized atom, analytic profiled gain gradient.
 # Refine only a few top training candidates; trust box around seed.
 p=len(w);theta=np.r_[w,d,b,e];calls=0
 def fg(t):
  nonlocal calls
  calls+=1;w0=t[:p];d0=t[p:2*p];b0,e0=t[-2:];x=U@w0+b0;y=U@d0+e0
  if k==0:f=np.sin(x);dx=np.cos(x);dy=np.zeros_like(x)
  elif k==1:f=np.tanh(x);dx=1-f*f;dy=np.zeros_like(x)
  elif k==2:f=np.exp(-.5*x*x);dx=-x*f;dy=np.zeros_like(x)
  elif k==3:
   h=np.tanh(x);j=np.tanh(y);f=h*j;dx=(1-h*h)*j;dy=h*(1-j*j)
  else:
   h=np.exp(-.5*y*y);f=np.sin(x)*h;dx=np.cos(x)*h;dy=-y*f
  sd=float(f.std());s=max(sd,.15);z=(f-f.mean())/s
  gain,Q,a=sc.train(z[:,None]);a=a[0]
  g=2*a*(sc.r-a*(z-sc.X@Q[:,0]));g-=g.mean()
  if sd>.15:g-=z*float(g@z)/len(z)
  g/=s
  u=g*dx;v=g*dy
  return -gain[0],-np.r_[U.T@u,U.T@v,u.sum(),v.sum()]
 radius=np.r_[np.full(2*p,.8),.8,.8]
 box=list(zip(theta-radius,theta+radius))
 q=minimize(fg,theta,jac=True,method='L-BFGS-B',bounds=box,options={'maxiter':steps,'maxls':8,'ftol':1e-8})
 return (q.x[:p],q.x[p:2*p],q.x[-2],q.x[-1],k),calls

def record(recs,mu,sd,p,m,s,bd):
 w,d,b,e,k=p
 # Store only coordinates with nonzero coefficients for inference.
 ix=np.flatnonzero((abs(w)>1e-14)|(abs(d)>1e-14))
 return ('perturb',tuple(recs[j] for j in ix),mu[ix],sd[ix],w[ix],d[ix],float(b),float(e),int(k),float(m),float(s),float(bd))

def compile_view(sc,U,recs,mu,sd,rng,n,mode):
 dirs=seeds(U,sc.r)
 # Store only leading candidates across waves, no all-bank Gram.
 bank=[];parents=[];calls=0;count=0;waves=4 if mode in ('evo','compose','hybrid') else 1
 for wave in range(waves):
  m=n//waves+(wave<n%waves)
  if m<=0:continue
  W,D,B,E,k=draw(rng,U.shape[1],m,dirs,parents if wave else None)
  F=raw(U,W,D,B,E,k);Z,m0,s0,bd=normal(F,k);g,Q,a=sc.train(Z);count+=m
  for j in np.argsort(-g,kind='stable')[:min(12,len(g))]:
   p=(W[:,j].copy(),D[:,j].copy(),B[j],E[j],k[j])
   rec=record(recs,mu,sd,p,m0[j],s0[j],bd[j])
   if sc.valid(rec,Q[:,j],a[j]):
    bank.append((float(g[j]),p,rec))
  bank.sort(key=lambda q:q[0],reverse=True);bank=bank[:12]
  parents=[p for _,p,_ in bank[:4]]
 if mode=='hybrid':
  for _,p,_ in bank[:2]:
   p,c=refine(sc,U,*p,steps=8);calls+=c
   w,d,b,e,k=p;F=raw(U,w[:,None],d[:,None],np.array([b]),np.array([e]),np.array([k]))
   Z,m,s,bd=normal(F,np.array([k]));g,Q,a=sc.train(Z)
   rec=record(recs,mu,sd,p,m[0],s[0],bd[0])
   if sc.valid(rec,Q[:,0],a[0]):bank.append((float(g[0]),p,rec))
 return [(g,rec) for g,_,rec in sorted(bank,key=lambda x:x[0],reverse=True)[:8]],count,calls

def grow(J,blocks,ids,root_recs,mode,steps,initial,cap):
 # mode rand16 / rand64 / rand256 / evo64 / evo256 / compose256 / hybrid64
 import re
 kind,m=re.fullmatch(r'([a-z]+)([0-9]+)',mode).groups();m=int(m)
 hist=[];stats=[];maxerr=0.;maxval=0.
 for step in range(steps):
  changed=False
  for i,b in enumerate(blocks):
   if len(b.recs)>=cap:continue
   sc=Score(J,b,i);pool=[];count=0;calls=0
   views=feature_views(b.coords,sc.r,root_recs,b.recs,kind=='compose')
   rng=np.random.default_rng(16601+step*173+i*7919+len(b.y)*3)
   for U,recs,mu,sd,_ in views:
    z,n,c=compile_view(sc,U,recs,mu,sd,rng,max(1,m//len(views)),kind)
    pool.extend(z);count+=n;calls+=c
   if not pool:continue
   # Fixed maximum number of validation comparisons regardless of m.
   pool.sort(key=lambda p:p[0],reverse=True);pool=pool[:8]
   recs=[r for _,r in pool]
   Z=np.column_stack([value(b.coords,r) for r in recs]);W=np.column_stack([value(b.vcoords,r) for r in recs])
   g,Q,a=sc.train(Z);v=sc.val(W,Q,a)
   if not np.allclose(g,[q[0] for q in pool],rtol=1e-7,atol=1e-8):raise ArithmeticError('recipe mismatch')
   stats.append(dict(region=int(ids[i]),step=step,generated=count,refine_calls=calls,val_trials=len(pool),best_train_gain=float(max(g)),best_val_gain=float(max(v))))
   for j in np.argsort(-v,kind='stable'):
    if g[j]<1e-8 or v[j]<=.0003*max(initial,1e-9):break
    if not sc.valid(recs[j],Q[:,j],a[j]):continue
    q=J.trial(i,b.trial(Z[:,j:j+1],W[:,j:j+1],[recs[j]],()))
    err=abs(q['gain']-g[j])/max(1.,g[j]);ve=abs(J.loss-q['loss']-v[j])/max(1.,J.loss)
    maxerr=max(maxerr,err);maxval=max(maxval,ve)
    if max(err,ve)>1e-7:raise ArithmeticError(('gain audit',err,ve))
    J.accept(q);changed=True
    hist.append(dict(region=int(ids[i]),family=KINDS[recs[j][8]],gain=float(g[j]),val_gain=float(v[j]),loss=float(q['loss']),learned=sum(r[0] not in ('raw','rank') for r in recs[j][1])))
    break
  if not changed:break
 return dict(history=hist,stats=stats,max_gain_error=maxerr,max_val_error=maxval)
