from .losses import LOGISTIC
import time, numpy as np
from .faster_binary import FasterBinary
from .logistic import *
from .fast_logistic import extend,hessian
from .adaptive_logistic import fit
from .faster_binary import fast_shapes
from .regional import chol,inv
class AdaptiveBinary(FasterBinary):
 def __init__(self,s,mode='adaptive',path=True,final=True,cache=True,shortlist=2,gram=False,batch=False,sample=0):
  super().__init__(s,mode=mode,shortlist=shortlist,approx=-1,compiler='fast')
  self.path=path;self.final=final;self.cache=cache;self.gram=gram;self.batch=batch;self.sample=sample
 def fit(self,X,y):
  t_compile=time.process_time();y=np.asarray(y,float);assert set(np.unique(y))=={0.,1.}
  if self.compiler.startswith('native'):
   from .class_init import compiler
   _,axes,steps,split=self.compiler.split(':')
   m=compiler(X,y,self.seed,int(axes),int(steps),split)
  else:
   m=RegionalJoint(random_state=self.seed,discovery='none');m.cache_design=True;m.classification_compile=self.compiler=='fast';m.cache_initial_gram=self.gram;m.fit(X,y)
  self.compile_cpu=time.process_time()-t_compile
  self.m=m;a,b=m.audit['a'],m.audit['b'];A,B=m.cached_split
  C=localcoords(m.cached_coords);Ca=subset(C,a);Cb=subset(C,b)
  ra=m.tree.route(m.cached_coords[0][a]);rb=m.tree.route(m.cached_coords[0][b])
  self.spec=list(m.snapshot['spec']);self.nbase=A.shape[1];self.extra=[];self.history=[]
  # Same regularization path for frozen control and perturb model.
  best=None;start=None;results={};prev=None;self.head_cpu=0.;self.shape_cpu=0.;self.candidate_cpu=0.;self.final_cpu=0.;t0=time.process_time()
  inner_pre=None
  if getattr(self,'path_screen',None):
   from .path_screen import select
   selected=select(A,B,y[a],y[b],m.cached_gram,self.stats,self.mode,self.path_screen)
   best=selected[:4];inner_pre=selected[4]
  else:
   for lam in ((2.,.5,.1) if self.warm else (.1,.5,2.)):
    pen=np.full(A.shape[1],lam);pen[0]=1e-6
    pre=None;state={}
    if self.gram and start is None:
     p0=np.clip(np.mean(y[a]),1e-5,1-1e-5)
     H0=max(float(p0*(1-p0)),1e-12)*m.cached_gram+np.diag(pen)
     pre=chol(H0)

    if self.path and prev is not None and prev.get('H') is not None:
     H0=prev['H'].copy();H0.flat[::len(pen)+1]+=pen-prev['pen'];pre=chol(H0)
    c=fit(A,y[a],pen,start,pre=pre,mode=self.mode,stats=self.stats,state=state,sample=self.sample);v=loss(y[b],B@c)
    # Propagate old-point curvature across the penalty path even when
    # no full rebuild was needed at the current penalty.
    if state['H'] is None and prev is not None and prev.get('H') is not None:
     H0=prev['H'].copy();H0.flat[::len(pen)+1]+=pen-prev['pen'];state['H']=H0
    if self.gram and start is None and state['H'] is None:state['H']=H0
    prev=state
    results[lam]=(v,lam,c,pen)
    if self.warm:start=c
   best=min([results[l] for l in (.1,.5,2.)],key=lambda x:x[0])
  before,lam,c,pen=best;self.lam=lam;initial=before
  self.base_done=time.process_time();self.head_cpu=self.base_done-t0
  # Grow only in regions with enough training and held-out points;
  # global shared support is fallback for small datasets.
  regions=[(i,ix,rb[i]) for i,ix in ra.items() if len(ix)>=32 and len(rb[i])>=8]
  if not regions:regions=[(-1,np.arange(len(a)),np.arange(len(b)))]
  cached={i:Views(subset(Ca,ia)) for i,ia,ib in regions} if self.steps else {}
  last=None;last_context=None
  for step in range(self.steps):
   changed=False
   for i,ia,ib in regions:
    t0=time.process_time()
    reuse=last_context if self.cache and last is c else None
    if self.batch:
     from .batched_shapes import shapes as fn
    else:fn=fast_shapes_shared
    pool,self.context=fn(A,y[a],c,pen,Ca,ia,self.seed+18301+step*173+i*719,self.budget,lam,cached[i],reuse)
    last=c;last_context=self.context
    self.shape_cpu+=time.process_time()-t0
    t0=time.process_time()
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
      cc=fit(AA,y[a],pp,z0,maxiter=self.approx,pre=L,mode=self.mode,stats=self.stats,sample=self.sample)
      vv=loss(y[b],BB@cc);candidates.append((vv,AA,BB,cc,pp,rec,g,L))
     else:candidates.append((loss(y[b],BB@z0) if self.approx<0 else 0.,AA,BB,z0,pp,rec,g,L))
    if self.approx:candidates.sort(key=lambda x:x[0])
    for _,AA,BB,z0,pp,rec,g,L in candidates[:self.shortlist]:
     cc=fit(AA,y[a],pp,z0,pre=L,mode=self.mode,stats=self.stats,sample=self.sample);vv=loss(y[b],BB@cc)
     if vv<before-.001*max(initial,1e-12) and (best is None or vv<best[0]):best=(vv,AA,BB,cc,pp,rec,g)
    if best is not None:
     v,A,B,c,pen,rec,g=best
     self.history.append(dict(step=step,region=int(i),width=rec[6],newton_gain=g,validation_gain=before-v))
     self.extra.append((int(i),rec));before=v;changed=True
    self.candidate_cpu+=time.process_time()-t0
   if not changed:break
  if hasattr(self,'select_correction'):
   self.select_correction(X,y,a,b,A,B,c,pen,m.cached_coords)
  t0=time.process_time();pre=None
  if self.final:
   if inner_pre is not None and len(inner_pre)==A.shape[1]:
    from .reuse207 import final_preconditioner
    pre=final_preconditioner(A,B,y[b],c,pen,inner_pre)
   # The full training set is the union of the inner sets. Reuse
   # the exact inner Hessian (if already cached), add validation
   # curvature at the same current logits, or approximate it by
   # scaling the cached factor for preconditioning only.
   if last is c and last_context is not None:
    H0=last_context[0];pre=H0*np.sqrt(len(X)/len(a))
   elif last_context is not None and len(last_context[0])==A.shape[1]-1:
    H0=last_context[0];pre=np.zeros((A.shape[1],A.shape[1]));pre[:-1,:-1]=H0*np.sqrt(len(X)/len(a));pre[-1,-1]=np.sqrt(max(lam,float(np.sum(A[:,-1]**2)*.1)))
  if self.compiler!='reference':
   # All final columns are already materialized on complementary
   # inner train/validation subsets. Restore the original row order.
   T=np.empty((len(X),A.shape[1]));T[a]=A;T[b]=B;A=T
  else:A=self.transform(X)
  self.pen=pen;self.beta=fit(A,y,pen,c,pre=pre,mode=self.mode,stats=self.stats,sample=self.sample)
  self.final_cpu=time.process_time()-t0
  if hasattr(self,'finish_correction'):
   self.finish_correction(X,y,A,m.cached_coords)
  del m.cached_coords,m.cached_split
  if hasattr(m,"cached_gram"):del m.cached_gram
  self.classes_=np.array([0,1]);return self

def fast_shapes_shared(A,y,b,pen,C,ix,seed,budget,lam,cache,context=None):
 if context is None:
  f=A@b;r,w=LOGISTIC.newton_terms(y,f);w=np.maximum(w,1e-12)
  H=chol(sym(A.T@(w[:,None]*A))+np.diag(pen))
 else:H,w,r=context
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
