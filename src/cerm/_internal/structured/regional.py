"""Independent local dictionaries and exact root/local joint Schur refit.
Research prototype: disjoint support, numeric regression only.
All row access occurs during compilation; refit uses retained moments.
"""
import math, time, sys
from pathlib import Path
import numpy as np
from scipy.linalg import cholesky,cho_solve
from sklearn.model_selection import train_test_split
from .fast_tree import FastPartition
from .growth import prepare,GrowingGram,Recipes,hats,lattice,sym
from .lazy import LazyGram
from .signal_tree import SignalPartition

def subset(C,ix):return tuple(z[ix] for z in C)
def localcoords(C):return (C[0],C[1],np.clip(C[2],-1.25,1.25),C[3])
def chol(A):return cholesky(sym(A),lower=True,check_finite=False)
def inv(L,b):return cho_solve((L,True),b,check_finite=False)
def root_pen(k,lam):
 p=np.full(k,lam);p[0]=max(1e-9,lam*1e-6);return p

def eval_rec(C,r):
 R,Q,raw,U=C;k=r[0]
 if k=='parenthat':
  from .parent_mutation import value
  return value(C,r)
 if k=='hatshape':
  from .fast_hat import value
  return value(C,r)
 if k=='perturbspan':
  from .stochastic_space import eval_space
  return eval_space(C,r)
 if k=='perturb':
  from .perturb import value
  return value(C,r)
 if k=='vspan':
  from .span_solver import eval_span
  return eval_span(C,r)
 if k=='vproduct':
  from .product_solver import eval_product
  return eval_product(C,r)
 if k=='vshape':
  from .discovery import eval_atom
  return eval_atom(C,r)
 if k=='shape':
  from .richer import eval_shape
  return eval_shape(C,r)
 if k=='one':return np.ones(len(R))
 if k=='raw':return raw[:,r[1]]
 if k=='rank':return Q[:,r[1]]
 if k=='hinge':return np.maximum(R[:,r[1]]-r[2],0)
 if k=='rawhinge':return np.maximum(raw[:,r[1]]-r[2],0)
 if k=='rawquad':return raw[:,r[1]]*raw[:,r[2]]
 if k=='quad':return Q[:,r[1]]*Q[:,r[2]]
 if k=='tensor':
  _,mode,i,j,k,c,mu,sd=r;Z=(R,U)[mode]
  x=np.clip(Z[:,i],0,1)*(k-1);y=np.clip(Z[:,j],0,1)*(k-1)
  a=np.minimum(x.astype(int),k-2);b=np.minimum(y.astype(int),k-2);s=x-a;t=y-b
  f=(1-s)*(1-t)*c[a*k+b]+(1-s)*t*c[a*k+b+1]+s*(1-t)*c[(a+1)*k+b]+s*t*c[(a+1)*k+b+1]
  return np.clip((f-mu)/sd,-8,8)
 raise ValueError(k)
def matrix(C,recs):
 return np.column_stack([eval_rec(C,r) for r in recs]) if recs else np.empty((len(C[0]),0))
def bounds(recs):
 return np.array([r[-1] if r[0] in ('shape','vshape','vproduct','vspan','perturb','perturbspan','hatshape','parenthat') else 8 if r[0]=='tensor' else 1.5625 if r[0]=='rawquad' else 1.25 if r[0]=='raw' else 1.25+abs(r[2]) if r[0]=='rawhinge' else 1 for r in recs])

def pool(C,y,rich=True):
 R,Q,raw,U=C;d=R.shape[1]
 # Candidate recipes only; no full-region feature matrix.
 groups=[]
 for j in range(d):
  groups.extend([[('raw',j)],[('rank',j)],[('hinge',j,t) for t in (.25,.5,.75)],[('rawhinge',j,t) for t in (-.5,0,.5)]])
 for i in range(d):
  for j in range(i,d):
   groups.extend([[('rawquad',i,j)],[('quad',i,j)]])
 if rich:
  # Only strongest two local interaction proposals get a fitted tensor.
  r=y-y.mean();scores=[]
  bins=np.minimum((R*5).astype(int),4)
  for i in range(d):
   for j in range(i+1,d):
    ids=bins[:,i]*5+bins[:,j]
    h=np.bincount(ids,weights=r,minlength=25);n=np.bincount(ids,minlength=25)
    scores.append((float(np.sum(h*h/(n+3.))),i,j))
  for _,i,j in sorted(scores,reverse=True)[:2]:
   for mode in (0,1):
    k=5;Z=(R,U)[mode];B=lattice(Z[:,i],Z[:,j],k)
    c=inv(chol(B.T@B+.75*np.eye(k*k)),B.T@r)
    f=B@c;sd=float(f.std())
    if sd>1e-6:groups.append([('tensor',mode,i,j,k,c,float(f.mean()),sd)])
 return groups

def stats(F,Z,y):
 # Root moments are kept once; only cross and local blocks here.
 return (F.T@Z,Z.T@Z,Z.T@y)
def sums(a,b):return tuple(x+y for x,y in zip(a,b))

def grow(C,V,r,v,seed,max_steps=6,pilot_cap=256,lam=.5,rich=True):
 n=len(r);d=C[0].shape[1]
 ix=np.sort(np.random.default_rng(seed).choice(n,min(n,pilot_cap),replace=False))
 P=subset(C,ix);py=r[ix];groups=pool(P,py,rich)
 # All candidate columns evaluated only on bounded local pilot.
 Ps=[matrix(P,g) for g in groups]
 base=[('one',)];A=matrix(C,base);B=matrix(V,base);cap=min(25,1+3*d)
 G=GrowingGram(A,r,lam,cap,intercept=False)
 L=LazyGram(matrix(P,base),py,Ps,max(.03,lam*len(ix)/n),intercept=False)
 base_loss=float(v@v);best_loss=base_loss;best=0;best_coef=np.empty(0);active=list(base)
 vals=B@G.beta
 if float(np.sum((v-vals)**2))<best_loss-1e-6*max(base_loss,1.) and abs(G.beta)@bounds(active)<=6.:
  best_loss=float(np.sum((v-vals)**2));best=1;best_coef=G.beta.copy()
 available=set(range(len(groups)));attempts=0;materialized=n;misses=0
 # Keep a nested path on local training rows. Validation chooses a prefix,
 # not individual coefficients. At most max_steps candidate trials.
 for _ in range(max_steps):
  scores=L.scores(available,cap)
  if not scores:break
  gain,j=max(scores,key=lambda u:(u[0]/math.sqrt(len(groups[u[1]])),-u[1]))
  if gain<.00025*max(float(py@py),1.):break
  rec=groups[j];Z=matrix(C,rec);W=matrix(V,rec);materialized+=n*len(rec);attempts+=1
  t=G.trial(Z);available.remove(j)
  if t['gain']<1e-7*max(float(r@r),1.):continue
  G.accept(t);L.accept(j);B=np.column_stack([B,W]);active.extend(rec)
  vl=float(np.sum((v-B@G.beta)**2))
  # Bound coefficient l1 * function ranges to avoid catastrophic extrapolation.
  if vl<best_loss-.0005*max(base_loss,1e-9) and abs(G.beta)@bounds(active)<=6.:
   best_loss=vl;best=len(active);best_coef=G.beta.copy();misses=0
  else:
   misses+=1
   if misses>=2:break
 return active[:best],G.A[:,:best].copy(),B[:,:best].copy(),best_coef,dict(n=n,pilot=len(ix),pool_width=1+sum(len(g) for g in groups),width=best,attempts=attempts,gram_pairs=G.work,feature_values=materialized,base_loss=base_loss,local_loss=best_loss)

def schur(root,regions,lam,local_lam,mode='joint'):
 H,h,c=root;H0=H+np.diag(root_pen(len(h),lam))
 M=H0.copy();b=h.copy();solves=[]
 for C,D,e in regions:
  L=chol(D+local_lam*np.eye(len(e)));P=inv(L,C.T);q=inv(L,e)
  M-=C@P;b-=C@q;solves.append((P,q))
 z=inv(chol(M if mode=='joint' else H0),b if mode=='joint' else h)
 return z,[q-P@z for P,q in solves]
def moment_loss(root,regions,z,coeff):
 H,h,c=root
 loss=c-2*h@z+z@H@z
 for (C,D,e),u in zip(regions,coeff):
  loss+=2*z@C@u-2*e@u+u@D@u
 return float(loss)

class Regional:
 def __init__(self,random_state=0,depth=2,steps=6,rich=True,pilot=256,local_lam=.5):
  self.random_state=random_state;self.depth=depth;self.steps=steps;self.rich=rich;self.pilot=pilot;self.local_lam=local_lam
 def fit(self,X,y):
  t=time.perf_counter();a,b=train_test_split(np.arange(len(X)),test_size=.2,random_state=self.random_state+97)
  self.center=float(y[a].mean());self.scale=max(float(y[a].std()),1e-12);Y=(y-self.center)/self.scale
  self.grammar,R,F,tr0,_,lam,z,growth=prepare(X,Y,a,b,self.random_state,mode='lazy')
  coords=localcoords(self.grammar.coords(X));r=Y[a]-F[a]@z;v=Y[b]-F[b]@z
  root_done=time.perf_counter()
  # Disjoint regions. No other local regions can affect a local fit
  # conditional on the shared root.
  self.tree=SignalPartition(subset(coords,a),r,matrix,depth=self.depth,min_leaf=max(40,2*X.shape[1]),seed=self.random_state)
  ra=self.tree.route(R[a]);rb=self.tree.route(R[b]);local=[];train=[];val=[];diags=[]
  for i,ta in ra.items():
   tb=rb[i]
   if len(ta)<40 or len(tb)<8:continue
   rec,A,B,u,diag=grow(subset(coords,a[ta]),subset(coords,b[tb]),r[ta],v[tb],self.random_state+137*i+1341,self.steps,self.pilot,self.local_lam,self.rich)
   diag['node']=i;diags.append(diag)
   if not len(rec):continue
   train.append(stats(F[a[ta]],A,Y[a[ta]]));val.append(stats(F[b[tb]],B,Y[b[tb]]));local.append((i,rec))
  va0=(F[b].T@F[b],F[b].T@Y[b],float(Y[b]@Y[b]))
  compiled=time.perf_counter()
  # All subsequent operations consume moments only.
  del X,y,F,R,Y,coords,r,v
  # Choose root-only vs fixed-root conditional local vs exact joint.
  choices=[(moment_loss(va0,[],z,[]),'root',z,[])]
  for mode in ('fixed','joint'):
   zz,uu=schur(tr0,train,lam,self.local_lam,mode)
   if all(abs(u)@bounds(rec)<=6. for (_,rec),u in zip(local,uu)):
    choices.append((moment_loss(va0,val,zz,uu),mode,zz,uu))
  score,mode,zz,uu=min(choices,key=lambda x:x[0])
  total=sums(tr0,va0);T=[sums(a,b) for a,b in zip(train,val)]
  if mode=='root':local=[];T=[]
  # Final refit using all outer-training rows' moments; no row revisit.
  # Drop numerically unsafe local blocks and repeat in the selected mode.
  removed=0
  while True:
   z,uu=schur(total,T,lam,self.local_lam,'fixed' if mode=='root' else mode)
   keep=[j for j,((i,rec),u) in enumerate(zip(local,uu)) if abs(u)@bounds(rec)<=6.]
   if len(keep)==len(local):break
   removed+=len(local)-len(keep);local=[local[j] for j in keep];T=[T[j] for j in keep]
  self.root=z;self.local={i:(rec,u) for (i,rec),u in zip(local,uu)}
  self.diagnostics=dict(s=len(z),local_width=sum(len(rec) for rec,u in self.local.values()),local_regions=len(self.local),regions=len(ra),mode=mode,removed=removed,root_s=root_done-t,compiler_s=compiled-t,search_s=0.,refit_s=time.perf_counter()-compiled,root_growth=growth,locals=diags,validation_ratio=score/choices[0][0],splits=self.tree.signals)
  return self
 def predict(self,X):
  C=self.grammar.coords(X);R=C[0];F=self.grammar.matrix(C,self.grammar.active);p=F@self.root;C=localcoords(C)
  for i,ix in self.tree.route(R).items():
   if i in self.local:
    rec,u=self.local[i];p[ix]+=matrix(subset(C,ix),rec)@u
  return self.center+self.scale*p
