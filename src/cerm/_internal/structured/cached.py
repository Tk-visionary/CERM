"""Reuse already computed base-design columns and split-half bin moments.
Only the low-order candidate bank changes relative to original Stage171."""
import numpy as np
from .accuracy import design
from .regional import localcoords,matrix
from .adaptive_views import variogram

def screen(U,r,seed):
 n,d=U.shape;I=np.random.default_rng(seed).permutation(n);folds=np.array_split(I,2)
 from .fused_native import fold_scores
 scores=fold_scores(U,r,I)
 if scores is None:
  a=np.clip((U+1.5)/3,0,1)
  bins={k:np.minimum((a*k).astype(int),k-1) for k in (5,8,9,16,32)}
  rr=[r[ix] for ix in folds];groups=[(i,) for i in range(d)]+[(i,j) for i in range(d) for j in range(i+1,d)]
  scores=[]
  for ax in groups:
   best=-np.inf
   for k in ((8,16,32) if len(ax)==1 else (5,9)):
    b=bins[k];ids=b[:,ax[0]] if len(ax)==1 else k*b[:,ax[0]]+b[:,ax[1]]
    size=k**len(ax);z=[ids[ix] for ix in folds]
    c=[np.bincount(t,minlength=size) for t in z];h=[np.bincount(t,weights=y,minlength=size) for t,y in zip(z,rr)]
    p=h[0]/(c[0]+3.);q=h[1]/(c[1]+3.)
    total=np.sum(2*h[1]*p-c[1]*p*p)+np.sum(2*h[0]*q-c[0]*q*q)
    best=max(best,total/n)
   scores.append((best,ax))
 # Tie tolerance on the cutoff; use literal original score for
 # nearly tied candidates, including structurally identical columns.
 one=sorted([x for x in scores if len(x[1])==1],reverse=True)
 two=sorted([x for x in scores if len(x[1])==2],reverse=True)
 if any(k>0 and len(z)>k and abs(z[k-1][0]-z[k][0])<=1e-12*max(1.,abs(z[k-1][0])) for z,k in ((one,min(d,6)),(two,min(5,len(two))))):
  from .adaptive_views import screen as old
  return old(U,r,seed)
 return [ax for _,ax in one[:6]]+[ax for _,ax in two[:5]]

def split_design(F,blocks,ids,ra,rb,a,b):
 active=[(i,bb) for i,bb in zip(ids,blocks) if bb.recs]
 A=np.zeros((len(a),F.shape[1]+sum(len(bb.recs) for _,bb in active)))
 B=np.zeros((len(b),A.shape[1]));A[:,:F.shape[1]]=F[a];B[:,:F.shape[1]]=F[b]
 j=F.shape[1]
 for i,bb in active:
  k=j+len(bb.recs);A[ra[i],j:k]=bb.A;B[rb[i],j:k]=bb.B;j=k
 return A,B

def final_design(m,X,spec,coords):
 # Full design and original prediction using the same per-block arrays.
 F=m.grammar.matrix(coords,m.grammar.active);p=F@m.root
 C=localcoords(coords);route=m.tree.route(coords[0]);parts=[F]
 for i,rec in spec:
  ix=route.get(i,np.empty(0,int));Z=matrix(tuple(c[ix] for c in C),rec)
  p[ix]+=Z@m.local[i][1]
  A=np.zeros((len(X),len(rec)));A[ix]=Z;parts.append(A)
 return np.column_stack(parts),m.center+m.scale*p

def learned(raw,vr,A,B,beta):
 mu=A[:,1:].mean(0);sd=A[:,1:].std(0);score=abs(beta[1:])*sd
 ix=np.argsort(-score,kind='stable')[:min(8,len(score))];ix=ix[sd[ix]>1e-8]
 if len(ix)==0:return raw,vr
 Z=np.clip((A[:,1:][:,ix]-mu[ix])/sd[ix],-4,4);T=np.clip((B[:,1:][:,ix]-mu[ix])/sd[ix],-4,4)
 w=np.sqrt(score[ix]/max(score[ix].sum(),1e-20));return np.c_[raw/np.sqrt(raw.shape[1]),Z*w],np.c_[vr/np.sqrt(raw.shape[1]),T*w]

def geometry(m,X,A,beta,r,recipe,coords):
 raw=np.clip(coords[2],-1.5,1.5);rank=coords[1]
 views={'raw':raw,'rank':rank};out=[]
 for (key,k,kind),w in recipe:
  if w<=0:continue
  if key[0]=='learned':
   if 'learned' not in views:views['learned']=learned(raw,raw[:1],A,A[:1],beta)[0]
  U=views[key[0]]
  if len(key)>1:
   if key[1]=='subset':U=U[:,key[2]]
   elif key[1]=='variogram':U=U*variogram(U,r)
   else:raise ValueError(key)
  out.append((key,k,kind,w,U))
 return out
