"""Stage146-150 accuracy-first ablations on frozen Stage137 basis.
Independent outer test; inner validation selects extra structure.
No compression. Candidate families explicitly controlled.
"""
import numpy as np
from scipy.spatial import cKDTree
from scipy.linalg import eigh
from .regional import chol,inv,subset,localcoords,matrix,bounds
from .growth import hats,lattice
from .joint import RegionalJoint
from .losses import SQUARED
from .optimizers import fit_coefficients,solve_moments

def design(m,X,spec):
 C=m.grammar.coords(X);R=C[0];F=m.grammar.matrix(C,m.grammar.active);C=localcoords(C)
 out=[F];route=m.tree.route(R)
 for i,rec in spec:
  A=np.zeros((len(X),len(rec)));ix=route.get(i,np.empty(0,int))
  A[ix]=matrix(subset(C,ix),rec);out.append(A)
 return np.column_stack(out)

def fit(A,y,p,extra=None):
 if extra is None:return fit_coefficients(SQUARED,A,y,p)
 H=A.T@A+np.diag(p);h=A.T@y
 H=H+extra[0];h=h+extra[1]
 return solve_moments(H,h,np.zeros_like(p))

def safe(z,s,spec):
 k=s
 for _,r in spec:
  q=len(r)
  if abs(z[k:k+q])@bounds(r)>6.:return False
  k+=q
 return np.isfinite(z).all()

def improvement(e,p):
 gain=e*e-(e-p)**2
 # Fixed mild multiple-candidate guard; outer test remains independent.
 return float(gain.mean()-.5*gain.std()/np.sqrt(len(e))-.001*np.mean(e*e))

def amp_choose(e,p):
 a=float(np.clip((e@p)/max(p@p,1e-30),0.,1.5));q=a*p
 return improvement(e,q),a,q

def metric_pair(m,X,V,A,B,beta,mode):
 C=m.grammar.coords(X);D=m.grammar.coords(V)
 raw=np.clip(C[2],-1.5,1.5);vr=np.clip(D[2],-1.5,1.5)
 Q=C[1];W=D[1]
 if mode=='raw':return raw,vr
 if mode=='rank':return Q,W
 # Learned functions, normalized by observed variation; downweight
 # cancellation among redundant basis functions through ridge-whitening.
 mu=A[:,1:].mean(0);sd=A[:,1:].std(0)
 score=abs(beta[1:])*sd
 ix=np.argsort(-score,kind='stable')[:min(8,len(score))]
 ix=ix[sd[ix]>1e-8]
 if len(ix)==0:return raw,vr
 Z=np.clip((A[:,1:][:,ix]-mu[ix])/sd[ix],-4,4)
 T=np.clip((B[:,1:][:,ix]-mu[ix])/sd[ix],-4,4)
 w=score[ix];w=np.sqrt(w/max(w.sum(),1e-20))
 # Give input geometry and learned function geometry equal total weight.
 return np.c_[raw/np.sqrt(raw.shape[1]),Z*w],np.c_[vr/np.sqrt(raw.shape[1]),T*w]

def neighbor_predictions(A,B,r,ks=(16,32,64),linear=True,quad=True,neighbors=None):
 n,d=A.shape;ks=sorted(set(min(k,n) for k in ks if min(k,n)>2))
 if not ks:return {}
 ds,ix=cKDTree(A).query(B,k=max(ks),workers=1) if neighbors is None else neighbors
 ans={}
 for k in ks:
  vals=np.empty(len(B));lin=np.empty(len(B));pol=np.empty(len(B))
  for lo in range(0,len(B),128):
   hi=min(lo+128,len(B));I=ix[lo:hi,:k];dist=ds[lo:hi,:k]
   h=np.maximum(dist[:,-1],1e-8);w=np.exp(-2*(dist/h[:,None])**2);w/=w.sum(1,keepdims=True)
   y=r[I];ym=np.sum(w*y,axis=1);vals[lo:hi]=ym
   if not linear:continue
   Z=(A[I]-B[lo:hi,None,:])/h[:,None,None]
   def solve_local(Z,ridge):
    mu=np.einsum('nk,nkd->nd',w,Z)
    T=Z-mu[:,None,:]
    H=np.einsum('nki,nkj,nk->nij',T,T,w)
    H+=ridge*np.eye(Z.shape[2])
    b=np.einsum('nki,nk,nk->ni',T,y-ym[:,None],w)
    c=np.linalg.solve(H,b[...,None])[...,0]
    return ym-np.sum(mu*c,axis=1)
   lin[lo:hi]=solve_local(Z,.05)
   if quad and d<=8 and k>=32:
    i,j=np.triu_indices(d);P=Z[:,:,i]*Z[:,:,j]
    pol[lo:hi]=solve_local(np.concatenate([Z,P],axis=2),.12)
  cap=3*max(float(np.std(r)),1e-12)
  ans[(k,'mean')]=np.clip(vals,-cap,cap)
  if linear:ans[(k,'linear')]=np.clip(lin,-cap,cap)
  if linear and quad and d<=8 and k>=32:ans[(k,'quadratic')]=np.clip(pol,-cap,cap)
 return ans

def local_select(m,X,V,A,B,beta,r,e,learned):
 best=(0.,None,None)
 for mode in (('raw','rank','learned') if learned else ('raw','rank')):
  U,W=metric_pair(m,X,V,A,B,beta,mode)
  for (k,kind),p in neighbor_predictions(U,W,r).items():
   g,amp,q=amp_choose(e,p)
   if g>best[0]:best=(g,(mode,k,kind,amp),q)
 return best

def local_predict(m,X,V,A,B,beta,r,rec):
 if rec is None:return np.zeros(len(V))
 mode,k,kind,amp=rec;U,W=metric_pair(m,X,V,A,B,beta,mode)
 return amp*neighbor_predictions(U,W,r,(k,),linear=kind!='mean',quad=kind=='quadratic')[(k,kind)]

def graph_moments(U,A,y,k=6):
 n=len(A);d,i=cKDTree(U).query(U,k=min(k+1,n),workers=1)
 left=np.repeat(np.arange(n),d.shape[1]);right=i.ravel()
 dist=d.ravel();h=np.repeat(np.maximum(d[:,-1],1e-12),d.shape[1])
 ok=left!=right;left=left[ok];right=right[ok]
 w=np.exp(-2*(dist[ok]/h[ok])**2);w*=n/max(w.sum(),1e-30)
 Z=A[left]-A[right];r=y[left]-y[right]
 return Z.T@(w[:,None]*Z),Z.T@(w*r)

def diff_select(m,X,A,B,beta,y,v,s,spec,p):
 best=(0.,None,None)
 e=v-B@beta
 for mode in ('raw','rank'):
  U,_=metric_pair(m,X,X[:1],A,A[:1],beta,mode)
  H,h=graph_moments(U,A,y)
  for eta in (.25,1.,4.,16.):
   z=fit(A,y,p,(eta*H,eta*h))
   if not safe(z,s,spec):continue
   q=B@(z-beta);g=improvement(e,q)
   if g>best[0]:best=(g,(mode,eta),q)
 return best

def diff_fit(m,X,A,beta,y,p,rec):
 mode,eta=rec;U,_=metric_pair(m,X,X[:1],A,A[:1],beta,mode)
 H,h=graph_moments(U,A,y);return fit(A,y,p,(eta*H,eta*h))

def dirs(U,r):
 # Supervised quadratic moment, SIR, and sparse pair directions.
 X=U-U.mean(0);n,d=X.shape;C=X.T@X/n
 ev,V=eigh(C);W=(V/np.sqrt(np.maximum(ev,.03)))@V.T;Z=X@W
 ev,V=eigh((Z.T@(Z*r[:,None]))/n)
 pool=[W@V[:,j] for j in np.argsort(-abs(ev))[:min(5,d)]]
 q=np.unique(np.quantile(r,np.linspace(0,1,9)));b=np.searchsorted(q[1:-1],r,side='right')
 M=np.zeros((d,d))
 for k in np.unique(b):
  z=Z[b==k].mean(0);M+=np.mean(b==k)*np.outer(z,z)
 ev,V=eigh(M);pool.extend(W@V[:,j] for j in np.argsort(-ev)[:min(4,d)])
 M=X.T@(X*r[:,None]);pairs=sorted([(abs(M[i,j]),i,j) for i in range(d) for j in range(i+1,d)],reverse=True)
 for _,i,j in pairs[:3]:
  for sg in (-1,1):
   z=np.zeros(d);z[i]=1;z[j]=sg;pool.append(z)
 pool.extend(np.eye(d))
 out=[]
 for w in pool:
  w=w/max(np.linalg.norm(w),1e-12)
  if any(abs(w@v[1])>.995 for v in out):continue
  t=U@w;kn=np.unique(np.quantile(t,np.linspace(0,1,17)))
  if len(kn)<3:continue
  ids=np.searchsorted(kn[1:-1],t,side='right');cnt=np.bincount(ids,minlength=16);b=np.bincount(ids,weights=r,minlength=16)
  score=float(np.sum(b*b/(cnt+5.)))
  out.append((score,w))
 return [w for sc,w in sorted(out,key=lambda a:a[0],reverse=True)[:6]]

def proj_input(m,X,mode):
 C=m.grammar.coords(X)
 return C[1] if mode=='rank' else np.clip(C[2],-1.5,1.5)

def proj_make(U,ws,k):
 knots=[np.unique(np.quantile(U@w,np.linspace(0,1,k))) for w in ws]
 if any(len(q)<3 for q in knots):return None
 return (ws,knots,k)

def proj_eval(U,rec):
 ws,kn,k=rec
 t=[np.interp(U@w,q,np.linspace(0,1,len(q))) for w,q in zip(ws,kn)]
 return hats(t[0],k) if len(ws)==1 else lattice(t[0],t[1],k)

def proj_pen(k,dim):
 E=np.diff(np.eye(k),n=2,axis=0);P=E.T@E
 if dim==2:P=np.kron(P,np.eye(k))+np.kron(np.eye(k),P)
 return .5*np.eye(P.shape[0])+2*P

def proj_select(m,X,V,A,B,beta,y,v,p,s,spec,tensor):
 e=v-B@beta;best=(0.,None,None)
 L=chol(A.T@A+np.diag(p));h=A.T@y;z=inv(L,h);r=y-A@z
 for mode in ('raw','rank'):
  U=proj_input(m,X,mode);W=proj_input(m,V,mode);ds=dirs(U,r)
  groups=[([w],17) for w in ds]
  if tensor:
   groups.extend(([ds[i],ds[j]],7) for i in range(len(ds)) for j in range(i+1,len(ds)) if abs(ds[i]@ds[j])<.8)
  for ws,k in groups:
   rec=proj_make(U,ws,k)
   if rec is None:continue
   Z=proj_eval(U,rec);Q=proj_eval(W,rec);C=A.T@Z;P=inv(L,C)
   for strength in (1.,):
    R=proj_pen(k,len(ws))*strength
    S=Z.T@Z+R-C.T@P
    a=inv(chol(S),Z.T@r);b=z-P@a
    if not safe(b,s,spec) or max(abs(a))>6.:continue
    q=B@(b-beta)+Q@a;g=improvement(e,q)
    if g>best[0]:best=(g,(mode,rec,strength),q)
 return best

def proj_fit(m,X,V,A,B,y,p,rec,s,spec):
 mode,rr,strength=rec
 Z=proj_eval(proj_input(m,X,mode),rr);W=proj_eval(proj_input(m,V,mode),rr)
 D=np.column_stack([A,Z]);T=np.column_stack([B,W]);pen=np.r_[p,np.zeros(Z.shape[1])]
 R=np.zeros((D.shape[1],D.shape[1]));R[A.shape[1]:,A.shape[1]:]=proj_pen(rr[2],len(rr[0]))*strength
 z=fit(D,y,pen,(R,np.zeros(len(pen))))
 if not safe(z[:A.shape[1]],s,spec) or max(abs(z[A.shape[1]:]))>6.:return None
 return T@z

def shrink_pen(A,y,p,seed):
 # Split coefficient estimation in a regularized, empirically whitened
 # space. Use fixed selected basis; not a full cross-fit of structure.
 H=A.T@A+np.diag(p);ev,V=eigh(H);W=V/np.sqrt(np.maximum(ev,1e-12))
 Z=A@W
 rng=np.random.default_rng(seed);I=rng.permutation(len(y));ii,jj=np.array_split(I,2)
 # Two independent coefficient estimates conditional on fixed design.
 # Ridge in whitened coordinates stabilizes nearly null directions.
 a=fit(Z[ii],y[ii],np.full(Z.shape[1],.05));b=fit(Z[jj],y[jj],np.full(Z.shape[1],.05))
 noise=(a-b)**2/4;signal=np.maximum(a*b,0.)
 # Protect intercept-like directions using projection of constant.
 alpha=np.clip(noise/(signal+noise+1e-10),0.,.95)
 alpha*=1-np.clip((Z.mean(0)**2)/np.maximum(np.mean(Z*Z,axis=0),1e-12),0,1)
 R=(V*np.sqrt(np.maximum(ev,1e-12)))@np.diag(alpha)@(V*np.sqrt(np.maximum(ev,1e-12))).T
 return (R+R.T)*.5

def shrink_select(A,B,beta,y,v,p,s,spec,seed):
 R=shrink_pen(A,y,p,seed);e=v-B@beta;best=(0.,None,None)
 for strength in (.05,.25,1.):
  z=fit(A,y,p,(strength*R,np.zeros(len(p))))
  if not safe(z,s,spec):continue
  q=B@(z-beta);g=improvement(e,q)
  if g>best[0]:best=(g,strength,q)
 return best

def evaluate(m,X,y,V):
 # m fitted once. All arms share identical frozen structure and splits.
 d=m.snapshot;a,b=d['a'],d['b'];A,B,beta,p,s,spec=[d[k] for k in ('A','B','beta','pen','s','spec')]
 yy=(y-m.center)/m.scale;ya,yb=yy[a],yy[b];r=ya-A@beta;e=yb-B@beta
 F=design(m,X,spec);T=design(m,V,spec);full=fit(F,yy,p)
 base=m.predict(V);raw_base=m.predict(X);full_r=(y-raw_base)/m.scale
 # Final correction uses actual base model (including any safety drops).
 actual_spec=[(i,rec) for i,(rec,u) in m.local.items()]
 FA=design(m,X,actual_spec);FB=design(m,V,actual_spec);full_beta=np.r_[m.root,*[u for rec,u in m.local.values()]]
 import time
 result={};diag={};times={};selections={}
 for key in ('146','147','148a','148','149','150'):
  t=time.process_time()
  if key in ('146','147'):best=local_select(m,X[a],X[b],A,B,beta,r,e,key=='147')
  elif key in ('148a','148'):best=proj_select(m,X[a],X[b],A,B,beta,ya,yb,p,s,spec,key=='148')
  elif key=='149':best=diff_select(m,X[a],A,B,beta,ya,yb,s,spec,p)
  else:best=shrink_select(A,B,beta,ya,yb,p,s,spec,m.random_state+15001)
  score,rec,q=best;pred=base.copy();used=False
  if rec is not None:
   if key in ('146','147'):
    pred=base+m.scale*local_predict(m,X,V,FA,FB,full_beta,full_r,rec);used=True
   elif key in ('148a','148'):
    z=proj_fit(m,X,V,F,T,yy,p,rec,s,spec)
    if z is not None:pred=m.center+m.scale*z;used=True
   elif key=='149':
    z=diff_fit(m,X,F,full,yy,p,rec)
    if safe(z,s,spec):pred=m.center+m.scale*(T@z);used=True
   else:
    R=shrink_pen(F,yy,p,m.random_state+15001)
    z=fit(F,yy,p,(rec*R,np.zeros(len(p))))
    if safe(z,s,spec):pred=m.center+m.scale*(T@z);used=True
  times[key]=time.process_time()-t;result[key]=pred;selections[key]=best
  if key in ('148a','148'):description=None if rec is None else [rec[0],len(rec[1][0]),rec[1][2]]
  elif isinstance(rec,tuple):description=list(rec)
  else:description=rec
  diag[key]=dict(used=used,choice=description,inner_gain=score)
 # A single adaptive model, selected by original inner loss, NOT outer score.
 # If selected route rejected in final safety guard, fall back to base.
 winner=max(selections,key=lambda k:selections[k][0])
 if selections[winner][0]<=0:winner='base'
 result['151']=base if winner=='base' else result[winner]
 diag['151']=dict(winner=winner,used=winner!='base' and diag[winner]['used'])
 times['151']=sum(times.values())
 return result,diag,times
