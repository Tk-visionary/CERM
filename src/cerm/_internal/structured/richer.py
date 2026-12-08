"""Full-region residual shape proposals; one fitted shape per scalar atom.
Train only. Original full validation and joint Schur acceptance unchanged.
No claim that one fitted scalar has one statistical degree of freedom.
"""
import numpy as np
from scipy.linalg import eigh
from .growth import hats,lattice
from .regional import chol,inv

def project(C,mode,w):
 U=C[1] if mode==0 else C[2]
 return U@w

def eval_shape(C,r):
 _,mode,ws,kn,k,c,mu,sd,bd=r
 U=[np.interp(project(C,mode,w),q,np.linspace(0,1,len(q))) for w,q in zip(ws,kn)]
 a=np.clip(U[0],0,1)*(k-1);i=np.minimum(a.astype(int),k-2);s=a-i
 if len(U)==1:f=c[i]*(1-s)+c[i+1]*s
 else:
  b=np.clip(U[1],0,1)*(k-1);j=np.minimum(b.astype(int),k-2);t=b-j
  f=(1-s)*(1-t)*c[i*k+j]+(1-s)*t*c[i*k+j+1]+s*(1-t)*c[(i+1)*k+j]+s*t*c[(i+1)*k+j+1]
 return np.clip((f-mu)/sd,-8,8)

def fit_shape(C,r,mode,ws,k):
 ts=[project(C,mode,w) for w in ws];kn=[np.unique(np.quantile(t,np.linspace(0,1,17))) for t in ts]
 if any(len(q)<3 for q in kn):return None
 u=[np.interp(t,q,np.linspace(0,1,len(q))) for t,q in zip(ts,kn)]
 B=hats(u[0],k) if len(u)==1 else lattice(u[0],u[1],k)
 E=np.diff(np.eye(k),n=2,axis=0);P=E.T@E
 if len(u)==2:P=np.kron(P,np.eye(k))+np.kron(np.eye(k),P)
 lam=max(.15,.001*len(r))
 c=inv(chol(B.T@B+lam*(.2*np.eye(B.shape[1])+2*P)),B.T@r)
 f=B@c;mu=float(f.mean());sd=float(f.std())
 if sd<1e-7:return None
 bd=min(8.,float(np.max(abs(c-mu))/sd))
 rec=('shape',mode,tuple(ws),tuple(kn),k,c,mu,sd,bd)
 v=np.clip((f-mu)/sd,-8,8)
 score=float((r@v)**2/(v@v+.5))
 return score,rec

def extra_pool(C,r):
 n,d=C[0].shape;E=np.eye(d)
 if n<40:return [],0
 out=[];attempts=0
 for mode in (0,1):
  U=C[1] if mode==0 else C[2]
  for j in range(d):
   for k in (9,17,33):
    if k>max(9,n//6):continue
    q=fit_shape(C,r,mode,[E[j]],k);attempts+=1
    if q is not None:out.append(q)
  # Rank the strongest pairwise conditional residual means, full rows.
  B=np.empty((n,d),dtype=int)
  for j in range(d):
   q=np.unique(np.quantile(U[:,j],np.linspace(0,1,7)))
   B[:,j]=np.searchsorted(q[1:-1],U[:,j],side='right')
  pairs=[]
  for i in range(d):
   for j in range(i+1,d):
    ids=B[:,i]*6+B[:,j];c=np.bincount(ids,minlength=36);h=np.bincount(ids,weights=r,minlength=36)
    pairs.append((float(np.sum(h*h/(c+4))),i,j))
  for _,i,j in sorted(pairs,reverse=True)[:4]:
   for k in (5,9,13):
    if k*k>max(25,n//3):continue
    q=fit_shape(C,r,mode,[E[i],E[j]],k);attempts+=1
    if q is not None:out.append(q)
  # Supervised oblique directions from signed residual covariance.
  X=U-U.mean(0);H=X.T@X/n;v,V=eigh(H);W=(V/np.sqrt(np.maximum(v,.03)))@V.T
  T=X@W;v,V=eigh((T.T@(T*r[:,None]))/n)
  for j in np.argsort(-abs(v))[:min(3,d)]:
   w=W@V[:,j];w/=max(np.linalg.norm(w),1e-12)
   for k in (9,17,33):
    if k>max(9,n//6):continue
    q=fit_shape(C,r,mode,[w],k);attempts+=1
    if q is not None:out.append(q)
 # Retain up to 16 new fitted directions, avoid highly redundant shapes.
 out.sort(key=lambda z:z[0],reverse=True);chosen=[];vec=[]
 for score,rec in out:
  z=eval_shape(C,rec);z-=z.mean();z/=max(np.linalg.norm(z),1e-30)
  if any(abs(z@v)>.98 for v in vec):continue
  chosen.append([rec]);vec.append(z)
  if len(chosen)>=16:break
 return chosen,attempts
