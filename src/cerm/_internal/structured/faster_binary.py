from .losses import LOGISTIC
import time
from .logistic import *
from .fast_logistic import fit,hessian,extend
class FasterBinary(Binary):
 def __init__(self,seed=0,steps=2,budget=32,mode="pcg",shortlist=6,approx=0,warm=True,compiler="reference"):
  super().__init__(seed,steps,budget);self.mode=mode;self.shortlist=shortlist;self.approx=approx;self.stats={};self.warm=warm;self.compiler=compiler
 def fit(self,X,y):
  t_compile=time.process_time();y=np.asarray(y,float);assert set(np.unique(y))=={0.,1.}
  if self.compiler.startswith('native'):
   from .class_init import compiler
   _,axes,steps,split=self.compiler.split(':')
   m=compiler(X,y,self.seed,int(axes),int(steps),split)
  else:
   m=RegionalJoint(random_state=self.seed,discovery='none');m.cache_design=True;m.classification_compile=self.compiler=='fast';m.fit(X,y)
  self.compile_cpu=time.process_time()-t_compile
  self.m=m;a,b=m.audit['a'],m.audit['b'];A,B=m.cached_split
  C=localcoords(m.cached_coords);Ca=subset(C,a);Cb=subset(C,b)
  ra=m.tree.route(m.cached_coords[0][a]);rb=m.tree.route(m.cached_coords[0][b])
  self.spec=list(m.snapshot['spec']);self.nbase=A.shape[1];self.extra=[];self.history=[]
  # Same regularization path for frozen control and perturb model.
  best=None;start=None;results={}
  for lam in ((2.,.5,.1) if self.warm else (.1,.5,2.)):
   pen=np.full(A.shape[1],lam);pen[0]=1e-6
   c=m.initial_head.copy() if lam==.5 and hasattr(m,"initial_head") else fit(A,y[a],pen,start,mode=self.mode,stats=self.stats);v=loss(y[b],B@c)
   results[lam]=(v,lam,c,pen)
   if self.warm:start=c
  best=min([results[l] for l in (.1,.5,2.)],key=lambda x:x[0])
  before,lam,c,pen=best;self.lam=lam;initial=before
  self.base_done=time.process_time()
  # Grow only in regions with enough training and held-out points;
  # global shared support is fallback for small datasets.
  regions=[(i,ix,rb[i]) for i,ix in ra.items() if len(ix)>=32 and len(rb[i])>=8]
  if not regions:regions=[(-1,np.arange(len(a)),np.arange(len(b)))]
  cached={i:Views(subset(Ca,ia)) for i,ia,ib in regions}
  for step in range(self.steps):
   changed=False
   for i,ia,ib in regions:
    pool,self.context=fast_shapes(A,y[a],c,pen,Ca,ia,self.seed+18301+step*173+i*719,self.budget,lam,cached[i])
    if not pool:continue
    H,w,r=self.context
    best=None
    candidates=[]
    for g,rec in pool[:6]:
     if g<1e-7:continue
     z=np.zeros(len(a));v=np.zeros(len(b))
     z[ia]=value(subset(Ca,ia),rec);v[ib]=value(subset(Cb,ib),rec)
     cross=A.T@(w*z);d=float((w*z)@z+lam);Q=inv(H,cross);den=d-cross@Q;alpha=float(z@r)/max(den,1e-12)
     # Warm-start line search at a safe scale, then converge new head.
     z0=np.r_[c-Q*alpha,alpha];AA=np.column_stack([A,z]);BB=np.column_stack([B,v]);pp=np.r_[pen,lam]
     if objective(AA,y[a],z0,pp)>objective(A,y[a],c,pen):z0=np.r_[c,0.]
     L=extend(H,cross,d)
     if self.approx>0:
      # One or two fixed-preconditioner Newton steps; actual validation
      # loss ranks candidates. Selected survivors receive full fit.
      cc=fit(AA,y[a],pp,z0,maxiter=self.approx,pre=L,mode=self.mode,stats=self.stats)
      vv=loss(y[b],BB@cc);candidates.append((vv,AA,BB,cc,pp,rec,g,L))
     else:candidates.append((loss(y[b],BB@z0) if self.approx<0 else 0.,AA,BB,z0,pp,rec,g,L))
    if self.approx:candidates.sort(key=lambda x:x[0])
    for _,AA,BB,z0,pp,rec,g,L in candidates[:self.shortlist]:
     cc=fit(AA,y[a],pp,z0,pre=L,mode=self.mode,stats=self.stats);vv=loss(y[b],BB@cc)
     if vv<before-.001*max(initial,1e-12) and (best is None or vv<best[0]):best=(vv,AA,BB,cc,pp,rec,g)
    if best is not None:
     v,A,B,c,pen,rec,g=best
     self.history.append(dict(step=step,region=int(i),width=rec[6],newton_gain=g,validation_gain=before-v))
     self.extra.append((int(i),rec));before=v;changed=True
   if not changed:break
  if self.compiler!='reference':
   # All final columns are already materialized on complementary
   # inner train/validation subsets. Restore the original row order.
   T=np.empty((len(X),A.shape[1]));T[a]=A;T[b]=B;A=T
  else:A=self.transform(X)
  self.pen=pen;self.beta=fit(A,y,pen,c,mode=self.mode,stats=self.stats)
  del m.cached_coords,m.cached_split
  self.classes_=np.array([0,1]);return self
 def transform(self,X):
  m=self.m;A=design(m,X,self.spec);coords=m.grammar.coords(X);C=localcoords(coords);route=m.tree.route(coords[0]);out=[A]
  for i,rec in self.extra:
   ix=np.arange(len(X)) if i==-1 else route.get(i,np.empty(0,int))
   z=np.zeros(len(X))
   if len(ix):z[ix]=value(subset(C,ix),rec)
   out.append(z[:,None])
  return np.column_stack(out)
 def predict_proba(self,X):
  p=np.clip(LOGISTIC.response(self.transform(X)@self.beta),1e-7,1-1e-7)
  return np.column_stack([1-p,p])
 def predict(self,X):return (self.predict_proba(X)[:,1]>=.5).astype(int)


def fast_shapes(A,y,b,pen,C,ix,seed,budget,lam,cache):
 f=A@b;r,w=LOGISTIC.newton_terms(y,f);w=np.maximum(w,1e-12)
 H=chol(sym(A.T@(w[:,None]*A))+np.diag(pen))
 # Current active gradient is nonzero only by numerical optimizer tolerance.
 # Include it in the quadratic profiled gradient to make score exact for
 # arbitrary current b as well.
 g=A.T@r-pen*b;u=inv(H,g)
 out=[]
 views=cache.select(r[ix]);rng=np.random.default_rng(seed)
 ks=[k for k in (9,17,33) if k<=max(9,len(ix)//6)]
 sw=np.sqrt(w[ix]);AW=np.ascontiguousarray(A[ix]*sw[:,None]);rw=r[ix]/sw
 for U,recs,mu,sd,_ in views:
  for d in directions(U,r[ix],rng,budget//2,True):
   scale=max(float(np.std(U@d)),.1);t=coordinate_t(U,d,scale);K=max(ks)
   raw=raw_mom(AW,rw,sw,t,K);mean=raw[3]/raw[-1][0]
   cross,D,h,_=center_mom(raw,mean)
   S=sym(D-cross.T@inv(H,cross));h=h-cross.T@u
   for k in ks:
    if k==K:M=S;q=h;z=mean
    else:
     R=restriction(K,k);M=sym(R.T@S@R);q=R.T@h;z=mean@R
    R=penalty(k);c=inv(chol(sym(M+lam*R)),q);gain=.5*float(q@c)
    a=np.sqrt(max(float(c@R@c),1e-30));c/=a
    bd=float(max(abs(c.min()-z@c),abs(c.max()-z@c)))
    out.append((gain,('hatshape',recs,mu,sd,d,scale,k,z,c,bd)))
 return sorted(out,key=lambda x:x[0],reverse=True),(H,w,r)
