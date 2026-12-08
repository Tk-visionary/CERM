"""Train-only selection of sparse views; all retained candidates
evaluated on every validation row. Metric geometry uses all donor
rows; optional variogram origin sampling only.
"""
import numpy as np
from scipy.spatial import cKDTree
from scipy.optimize import nnls
from .cached import learned,screen
from .fast_neighbors import predictions
from .accuracy import amp_choose

def variogram(U,r,seed,cap):
 n,d=U.shape
 if n<16:return np.ones(d)
 ids=np.arange(n) if n<=cap else np.sort(np.random.default_rng(seed+17903).choice(n,cap,replace=False))
 ds,ix=cKDTree(U).query(U[ids],k=min(9,n),workers=1)
 I=np.repeat(ids,ix.shape[1]-1);J=ix[:,1:].ravel()
 X=(U[I]-U[J])**2;y=(r[I]-r[J])**2
 scale=np.maximum(X.mean(0),1e-8);X=X/scale;y=np.minimum(y,np.quantile(y,.95));y/=max(y.mean(),1e-12)
 D=np.column_stack([np.ones(len(y)),X]);pen=np.diag(np.r_[.001,np.full(d,.03*len(y))])
 beta=nnls(np.vstack([D,np.sqrt(pen)]),np.r_[y,np.zeros(d+1)])[0][1:]
 return np.sqrt(np.clip(.35+.65*beta/max(beta.mean(),1e-12),.35,4.))

def geometries(m,A,B,beta,r,coords,keep,cap,scales=None):
 C,D=coords;raw=(np.clip(C[2],-1.5,1.5),np.clip(D[2],-1.5,1.5));rank=(C[1],D[1])
 geos=[(('raw',),*raw),(('rank',),*rank),(('learned',),*learned(*raw,A,B,beta))]
 for mode,(U,W) in [('raw',raw),('rank',rank)]:
  ax=screen(U,r,m.random_state+15201)
  one=[x for x in ax if len(x)==1][:keep];two=[x for x in ax if len(x)==2][:keep]
  geos.extend(((mode,'subset',x),U[:,x],W[:,x]) for x in one+two)
  w=variogram(U,r,m.random_state,cap);geos.append(((mode,'variogram'),U*w,W*w))
  if scales is not None:scales[mode]=w
 return geos

def bank(m,A,B,beta,r,e,coords,keep,cap,eps):
 from .view_race207 import policy,shortlist
 scales={}
 geos=geometries(m,A,B,beta,r,coords,keep,cap,scales)
 if policy()=="adaptive":
  result=shortlist(geos,r,e,eps,m.random_state)
  if result is not None:
   best,pool,diag=result
   m.view_race_207=diag
   return best,pool
 from .neighbors208 import query_family,predict_family
 neighbors,diag=query_family(geos,scales,min(len(r),64),eps)
 cached,diag2=predict_family(geos,scales,r,eps);diag.update(diag2)
 m.neighbor_share_208=diag
 pool=[]
 for key,U,W in geos:
  opts=cached.pop(key,None)
  if opts is None:
   ne=neighbors.pop(key,None)
   if ne is None:ne=cKDTree(U).query(W,k=min(len(U),64),eps=eps if U.shape[1]>2 else 0.,workers=1)
   opts=predictions(U,W,r,(8,16,32,64),True,False,neighbors=ne)
  from .batch_score import score
  for g,t,p,a in score(e,opts):
   pool.append((g,(key,*t),p,a))
 pool.sort(key=lambda z:z[0],reverse=True)
 null=(0.,None,np.zeros(len(e)),0.)
 return max([null,*pool],key=lambda z:z[0]),pool

def final_geometry(m,A,beta,r,C,recipe,cap):
 raw=np.clip(C[2],-1.5,1.5);rank=C[1];views={'raw':raw,'rank':rank}
 out=[];transforms=[]
 for (key,k,kind),w in recipe:
  if w<=0:continue
  if key[0]=='learned':
   if 'learned' not in views:views['learned']=learned(raw,raw[:1],A,A[:1],beta)[0]
  U=views[key[0]];scale=None
  if len(key)>1:
   if key[1]=='subset':U=U[:,key[2]]
   else:scale=variogram(U,r,m.random_state,cap);U=U*scale
  out.append((key,k,kind,w,U));transforms.append(scale)
 return out,transforms

def eval_geometry(m,X,V,A,B,beta,geo,transforms):
 from .joint_smoother import operator
 C=m.grammar.coords(X);D=m.grammar.coords(V);raw=np.clip(C[2],-1.5,1.5);vr=np.clip(D[2],-1.5,1.5)
 views={'raw':vr,'rank':D[1]};ops=[]
 for (key,k,kind,w,U),scale in zip(geo,transforms):
  if key[0]=='learned' and 'learned' not in views:views['learned']=learned(raw,vr,A,B,beta)[1]
  W=views[key[0]]
  if len(key)>1:
   if key[1]=='subset':W=W[:,key[2]]
   else:W=W*scale
  ops.append((w,operator(U,W,k,kind)))
 return ops
