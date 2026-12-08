"""Region-dependent independent Gram growth with exact global response."""
import time, math
import numpy as np
from scipy.linalg import solve_triangular
from sklearn.model_selection import train_test_split
from .regional import Regional,subset,localcoords,matrix,bounds,pool,stats,sums,schur,moment_loss,root_pen,chol,inv,sym,prepare,FastPartition,SignalPartition

def empty(s):
 return (np.empty((s,0)),np.empty((0,0)),np.empty(0))

def append(old,new,B):
 C,D,e=old;U,V,f=new
 return np.column_stack([C,U]),np.block([[D,B],[B.T,V]]),np.r_[e,f]

class Block:
 def __init__(self,F,y,V,v,lam,coords=None,vcoords=None,seed=0,pilot_cap=256,rich=True):
  self.F=F;self.y=y;self.V=V;self.v=v;self.lam=lam
  self.A=np.empty((len(y),0));self.B=np.empty((len(v),0))
  self.tr=empty(F.shape[1]);self.va=empty(F.shape[1]);self.L=np.empty((0,0))
  self.P=np.empty((0,F.shape[1]));self.q=np.empty(0)
  self.recs=[];self.used=set();self.attempts=0;self.work=0;self.feature_values=0
  self.coords=coords;self.vcoords=vcoords
  self.pidx=np.sort(np.random.default_rng(seed).choice(len(y),min(pilot_cap,len(y)),replace=False))
  self.pc=None;self.extra=False;self.shortlist=2;self.shape_fits=0;self.rejected_bound=0;self.rejected_val=0;self.stops=[]
 def setup(self,z,u,rich=True):
  self.pc=subset(self.coords,self.pidx);r=self.y[self.pidx]-self.F[self.pidx]@z-self.A[self.pidx]@u
  groups=[[('one',)]]+pool(self.pc,r,rich)
  if self.extra:
   from .richer import extra_pool
   gg,self.shape_fits=extra_pool(self.coords,self.y-self.F@z-self.A@u)
   groups.extend(gg)
  self.rec=[];self.groups=[]
  for g in groups:
   i=len(self.rec);self.rec.extend(g);self.groups.append(tuple(range(i,len(self.rec))))
  mp={x:j for j,x in enumerate(self.rec) if x[0] in ('raw','rawquad','one')}
  d=self.coords[0].shape[1]
  for i in range(d):
   for j in range(i+1,d):
    self.groups.append(tuple(sorted([mp[('one',)],mp[('rawquad',i,i)],mp[('rawquad',i,j)],mp[('rawquad',j,j)]])))
  self.PP=matrix(self.pc,self.rec);self.norm=np.sum(self.PP*self.PP,axis=0)+.1
  q=max(map(len,self.groups));sentinel=len(self.rec)
  self.ix=np.full((len(self.groups),q),sentinel,dtype=np.int32)
  for i,g in enumerate(self.groups):self.ix[i,:len(g)]=g
 def candidates(self,z,u,blocked,cap,rich=True):
  if self.pc is None:self.setup(z,u,rich)
  r=self.y[self.pidx]-self.F[self.pidx]@z-self.A[self.pidx]@u
  v=self.PP.T@r;score=v*v/self.norm
  # Score padded groups in bulk. Only the best two unique admissible
  # groups are returned. Lexicographic tie ordering matches the oracle.
  allowed=np.ones(len(self.rec)+1,dtype=bool);allowed[-1]=False
  if self.used:allowed[list(self.used)]=False
  active=allowed[self.ix];q=active.sum(1)
  score0=np.r_[score,0.]
  values=np.sum(score0[self.ix]*active,axis=1)/np.sqrt(np.maximum(q,1))
  values[(q==0)|(q+len(self.used)>cap)]=-np.inf
  order=np.argsort(-values,kind='stable')
  out=[];seen=set();i=0
  while i<len(order) and len(out)<self.shortlist:
   v=values[order[i]]
   if not np.isfinite(v):break
   j=i+1
   while j<len(order) and values[order[j]]==v:j+=1
   ties=sorted((tuple(int(t) for t in self.ix[k][active[k]]) for k in order[i:j]),reverse=True)
   for ix in ties:
    if ix in blocked or ix in seen:continue
    seen.add(ix);out.append((float(v),ix))
    if len(out)==self.shortlist:break
   i=j
  return out

 def trial(self,Z,W,recs,ix):
  self.attempts+=1;q=Z.shape[1];k=self.A.shape[1];s=self.F.shape[1]
  self.work+=(s+k)*q+q*(q+1)//2
  self.feature_values+=len(Z)*q
  cross=self.A.T@Z
  t=stats(self.F,Z,self.y);v=stats(self.V,W,self.v)
  B=self.B.T@W
  U=inv(self.L,cross) if k else cross
  C=t[0]-self.tr[0]@U
  D=sym(t[1]+self.lam*np.eye(q)-cross.T@U)
  e=t[2]-cross.T@self.q
  L=chol(D)
  return dict(Z=Z,W=W,recs=recs,ix=ix,C=C,D=D,e=e,L=L,U=U,cross=cross,tr=append(self.tr,t,cross),va=append(self.va,v,B))
 def commit(self,t):
  self.A=np.column_stack([self.A,t['Z']]);self.B=np.column_stack([self.B,t['W']])
  self.tr=t['tr'];self.va=t['va'];self.recs.extend(t['recs']);self.used.update(t['ix'])
  k=self.L.shape[0];q=len(t['e'])
  W=solve_triangular(self.L,t['cross'],lower=True,check_finite=False) if k else np.empty((0,q))
  L=np.zeros((k+q,k+q));L[:k,:k]=self.L;L[k:,:k]=W.T;L[k:,k:]=t['L'];self.L=L
  self.P=inv(L,self.tr[0].T);self.q=inv(L,self.tr[2])

class Joint:
 def __init__(self,tr,va,blocks,lam):
  self.tr=tr;self.va=va;self.blocks=blocks;self.lam=lam
  self.M=tr[0]+np.diag(root_pen(len(tr[1]),lam));self.h=tr[1].copy()
  self.L=chol(self.M);self.z=inv(self.L,self.h)
  self.u=[b.q-b.P@self.z for b in blocks]
  self.loss=moment_loss(va,[b.va for b in blocks],self.z,self.u)
 def trial(self,i,t):
  C,D,e=t['C'],t['D'],t['e']
  Q=inv(self.L,C);S=chol(D-C.T@Q);r=e-C.T@self.z
  a=inv(S,r);z=self.z-Q@a
  us=[b.q-b.P@z for b in self.blocks];us[i]=np.r_[us[i]-t['U']@a,a]
  vals=[b.va for b in self.blocks];vals[i]=t['va']
  score=moment_loss(self.va,vals,z,us)
  return dict(t=t,i=i,z=z,u=us,loss=score,gain=float(r@a))
 def accept(self,t):
  i=t['i'];q=t['t'];C=q['C'];L=q['L']
  self.M=sym(self.M-C@inv(L,C.T));self.h-=C@inv(L,q['e'])
  self.blocks[i].commit(q);self.L=chol(self.M)
  self.z=inv(self.L,self.h);self.u=[b.q-b.P@self.z for b in self.blocks]
  self.loss=moment_loss(self.va,[b.va for b in self.blocks],self.z,self.u)
  if not np.isclose(self.loss,t['loss'],rtol=1e-7,atol=1e-8):raise ArithmeticError('joint response mismatch')

class RegionalJoint(Regional):
 def __init__(self,random_state=0,depth=1,steps=5,rich=True,pilot=256,local_lam=.5,cap=16,extra=False,shortlist=2,patience=2,discovery="none",discover_steps=3):
  super().__init__(random_state,depth,steps,rich,pilot,local_lam);self.cap=cap;self.extra=extra;self.shortlist=shortlist;self.patience=patience;self.discovery=discovery;self.discover_steps=discover_steps
 def fit(self,X,y):
  t=time.perf_counter()
  a,b=train_test_split(np.arange(len(X)),test_size=.2,random_state=self.random_state+97)
  if getattr(self,'classification_compile',False) and len(np.unique(y[a]))<2:
   a,b=train_test_split(np.arange(len(X)),test_size=.2,random_state=self.random_state+97,stratify=y)
  if getattr(self,'classification_compile',False) and len(np.unique(y[a]))<2:
   # In very rare-class data sklearn's approximate allocation may
   # still omit a class. Move one validation row into training.
   missing=np.setdiff1d(np.unique(y),np.unique(y[a]))
   for label in missing:
    j=b[np.flatnonzero(y[b]==label)[0]]
    a=np.r_[a,j];b=b[b!=j]

  self.center=float(y[a].mean());self.scale=max(float(y[a].std()),1e-12);Y=(y-self.center)/self.scale
  from .reuse207 import enabled
  fast_reg=enabled() and not getattr(self,'classification_compile',False)
  compiler=prepare
  if fast_reg:
   from .growth_fast import prepare as compiler
  if getattr(self,'classification_compile',False):
   from .initial_fast import prepare as compiler
  self.grammar,R,F,tr0,_,lam,z,growth,coords=compiler(X,Y,a,b,self.random_state,mode='lazy',return_coords=True)
  C=localcoords(coords);
  if getattr(self,"cache_design",False):self.cached_coords=coords
  del coords;r=Y[a]-F[a]@z
  root_done=time.perf_counter()
  partition=SignalPartition;mat=matrix
  if fast_reg or getattr(self,'classification_compile',False):
   from .signal_fast import SignalPartition as partition
   from .fast_initial_stats import matrix as fastmat
   from .regional import eval_rec
   mat=lambda C,recs:fastmat(C,recs,eval_rec)
  T=partition(subset(C,a),r,mat,depth=self.depth,min_leaf=max(40,2*X.shape[1]),seed=self.random_state)
  sig=T.signals.get(0,{})
  if sig.get('full_gain',0.)<.025*float(r@r):
   self.tree=FastPartition(R[a],depth=self.depth,min_leaf=max(40,2*X.shape[1]),residual=r);kind='mean'
  else:self.tree=T;kind='conditional'
  ra=self.tree.route(R[a]);rb=self.tree.route(R[b]);blocks=[];ids=[]
  for i,ta in ra.items():
   tb=rb[i]
   if len(ta)<40 or len(tb)<8:continue
   block=Block
   if fast_reg or getattr(self,'classification_compile',False):
    from .fast_block import FastBlock as block
   blocks.append(block(F[a[ta]],Y[a[ta]],F[b[tb]],Y[b[tb]],self.local_lam,subset(C,a[ta]),subset(C,b[tb]),self.random_state+1361+137*i,self.pilot,self.rich));ids.append(i)
   blocks[-1].extra=self.extra;blocks[-1].shortlist=self.shortlist
  va0=(F[b].T@F[b],F[b].T@Y[b],float(Y[b]@Y[b]))
  J=Joint(tr0,va0,blocks,lam);initial=J.loss
  part_done=time.perf_counter()
  blocked=[set() for b0 in blocks];miss=[0 for b0 in blocks];hist=[]
  for step in range(self.steps):
   changed=False
   for i,b0 in enumerate(blocks):
    if miss[i]>=self.patience or len(b0.used)>=self.cap:continue
    cand=b0.candidates(J.z,J.u[i],blocked[i],self.cap,self.rich)
    best=None
    for score,ix in cand[:self.shortlist]:
     if score<1e-6:continue
     rec=[b0.rec[j] for j in ix]
     Z=matrix(b0.coords,rec);V=matrix(b0.vcoords,rec)
     tr=b0.trial(Z,V,rec,ix);trial=J.trial(i,tr)
     blocked[i].add(ix)
     valid=all(abs(u)@bounds((bb.recs+rec) if k==i else bb.recs)<=6. for k,(bb,u) in enumerate(zip(blocks,trial['u'])))
     if not valid:b0.rejected_bound+=1
     elif trial['loss']>=J.loss-.00015*max(initial,1e-9):b0.rejected_val+=1
     if valid and trial['gain']>1e-7 and trial['loss']<J.loss-.00015*max(initial,1e-9):
      if best is None or trial['loss']<best['loss']:best=trial
    if best is not None:
     J.accept(best);changed=True;miss[i]=0
     hist.append(dict(region=ids[i],width=len(b0.recs),loss=float(J.loss),gain=best['gain'],added=[r[0] for r in best['t']['recs']]))
    else:miss[i]+=1
   if not changed and (self.patience<=2 or all(m>=self.patience or len(bb.used)>=self.cap for m,bb in zip(miss,blocks))):break
  discover={}
  if self.discovery!="none":
   if self.discovery.startswith(("rspan","spline","splevo","splhyb","hat","parent")):
    from .stochastic_space import grow
   elif self.discovery.startswith(("rand","evo","compose256","hybrid")):
    from .perturb import grow
   elif self.discovery.startswith("path"):
    from .path_solver import grow
   elif self.discovery.startswith("span"):
    from .span_solver import grow
   elif self.discovery.startswith("product"):
    from .product_solver import grow
   else:
    from .discovery import grow
   discover=grow(J,blocks,ids,self.grammar.active,self.discovery,self.discover_steps,initial,self.cap+3)
  # Capture held-out predictions prior to refit; inner val used in selection.
  ip=F[a]@J.z;vp=F[b]@J.z
  for i,bb,u in zip(ids,blocks,J.u):
   ip[ra[i]]+=bb.A@u;vp[rb[i]]+=bb.B@u
  self.audit=dict(a=a,b=b,inner_train=self.center+self.scale*ip,inner_val=self.center+self.scale*vp,lam=lam,inner_root_train=self.center+self.scale*(F[a]@z),inner_root_val=self.center+self.scale*(F[b]@z))
  self.snapshot=dict(spec=[(i,list(bb.recs)) for i,bb in zip(ids,blocks) if bb.recs],beta=np.r_[J.z,*[u for bb,u in zip(blocks,J.u) if bb.recs]])
  if getattr(self,"cache_design",False):
   from .cached import split_design
   self.cached_split=split_design(F,blocks,ids,ra,rb,a,b)
  if getattr(self,'classification_compile',False):
   if getattr(self,'cache_initial_gram',False):
    # Root moments and disjoint regional cross/Gram blocks already
    # computed in compilation. No row-wise Gram recomputation.
    k=len(tr0[1]);q=k+sum(len(bb.recs) for bb in blocks)
    G=np.zeros((q,q));G[:k,:k]=tr0[0];off=k
    for bb in blocks:
     width=len(bb.recs)
     if not width:continue
     G[:k,off:off+width]=bb.tr[0];G[off:off+width,:k]=bb.tr[0].T
     G[off:off+width,off:off+width]=bb.tr[1];off+=width
    self.cached_gram=G
   self.diagnostics=dict(root_s=root_done-t,partition_s=part_done-root_done,local_growth_s=time.perf_counter()-part_done,root_growth=growth,compiled_only=True)
   return self
  H0,h0,c0=sums(tr0,va0)
  self.audit_root=inv(chol(H0+np.diag(root_pen(len(h0),lam))),h0)
  compiled=time.perf_counter()
  local=[(i,b0.recs) for i,b0 in zip(ids,blocks) if b0.recs]
  total=sums(tr0,va0);S=[sums(b0.tr,b0.va) for b0 in blocks if b0.recs]
  local_diag=[dict(node=i,n=len(b0.y),width=len(b0.recs),attempts=b0.attempts,gram_pairs=b0.work,feature_values=b0.feature_values,pool_width=len(b0.rec) if b0.pc is not None else 0,shape_fits=b0.shape_fits,shapes=sum(rec[0]=="shape" for rec in b0.recs),rejected_bound=b0.rejected_bound,rejected_val=b0.rejected_val,cap_hit=len(b0.used)>=self.cap) for i,b0 in zip(ids,blocks)]
  validation_ratio=J.loss/max(initial,1e-30)
  del X,y,F,R,C,Y,J,blocks,r
  removed=0
  while True:
   z,u=schur(total,S,lam,self.local_lam,'joint')
   keep=[j for j,((i,rec),v) in enumerate(zip(local,u)) if abs(v)@bounds(rec)<=6.]
   if len(keep)==len(local):break
   removed+=len(local)-len(keep);local=[local[j] for j in keep];S=[S[j] for j in keep]
  self.root=z;self.local={i:(rec,v) for (i,rec),v in zip(local,u)}
  self.diagnostics=dict(s=len(z),local_width=sum(len(rec) for rec,v in self.local.values()),local_regions=len(self.local),regions=len(ra),mode='joint',partition=kind,signal=sig,removed=removed,root_s=root_done-t,partition_s=part_done-root_done,local_growth_s=compiled-part_done,compiler_s=compiled-t,search_s=0.,refit_s=time.perf_counter()-compiled,root_growth=growth,locals=local_diag,history=hist,validation_ratio=float(validation_ratio),discovery=discover)
  return self
