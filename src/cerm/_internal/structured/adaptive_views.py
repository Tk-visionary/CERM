"""Query-specific local distributions: sparse coordinates and mixtures.
Learn only from inner training residuals and choose on inner validation.
Original outer test labels never enter selection or fitting.
"""
import time
import numpy as np
from scipy.spatial import cKDTree
from scipy.optimize import nnls
from .accuracy import design,metric_pair,neighbor_predictions,improvement,amp_choose

def raw_rank(m,X):
 C=m.grammar.coords(X)
 return np.clip(C[2],-1.5,1.5),C[1]

def screen(U,r,seed):
 n,d=U.shape;r=np.asarray(r);rng=np.random.default_rng(seed)
 I=rng.permutation(n);folds=np.array_split(I,2)
 groups=[(i,) for i in range(d)]+[(i,j) for i in range(d) for j in range(i+1,d)]
 # Fixed split-half score: fit binned residual means on one half,
 # evaluate on the other. No candidate-specific targets from validation.
 a=np.clip((U+1.5)/3.,0,1)
 scores=[]
 for ax in groups:
  best=-np.inf
  for k in ((8,16,32) if len(ax)==1 else (5,9)):
   b=np.minimum((a[:,ax]*k).astype(int),k-1)
   ids=b[:,0] if len(ax)==1 else k*b[:,0]+b[:,1]
   total=0.
   for tr,va in (folds,folds[::-1]):
    c=np.bincount(ids[tr],minlength=k**len(ax))
    h=np.bincount(ids[tr],weights=r[tr],minlength=k**len(ax))
    pred=(h/(c+3.))[ids[va]]
    total+=np.sum(2*r[va]*pred-pred*pred)
   best=max(best,total/n)
  scores.append((best,ax))
 one=sorted([a for a in scores if len(a[1])==1],reverse=True)
 two=sorted([a for a in scores if len(a[1])==2],reverse=True)
 return [ax for _,ax in one[:min(d,6)]]+[ax for _,ax in two[:min(5,len(two))]]

def variogram(U,r):
 n,d=U.shape
 if n<16:return np.ones(d)
 # Estimate a diagonal residual variogram from near pairs; robustly
 # clip the squared differences to limit extreme residual influence.
 ds,ix=cKDTree(U).query(U,k=min(9,n),workers=1)
 I=np.repeat(np.arange(n),ix.shape[1]-1);J=ix[:,1:].ravel()
 X=(U[I]-U[J])**2;y=(r[I]-r[J])**2
 scale=np.maximum(X.mean(0),1e-8);X=X/scale
 y=np.minimum(y,np.quantile(y,.95))
 y/=max(y.mean(),1e-12)
 D=np.column_stack([np.ones(len(y)),X])
 pen=np.diag(np.r_[.001,np.full(d,.03*len(y))])
 beta=nnls(np.row_stack([D,np.sqrt(pen)]),np.r_[y,np.zeros(d+1)])[0][1:]
 # Retain all directions, bounded anisotropy.
 a=beta/max(beta.mean(),1e-12)
 return np.sqrt(np.clip(.35+.65*a,.35,4.))

def views(m,X,V,A,B,beta,r,seed):
 raw,rank=raw_rank(m,X)
 # Existing baseline metric and additional sparse families.
 keys=[('raw',),('rank',),('learned',)]
 for mode,U in [('raw',raw),('rank',rank)]:
  keys.extend((mode,'subset',ax) for ax in screen(U,r,seed))
  keys.append((mode,'variogram'))
 return keys

def metric(m,X,V,A,B,beta,r,key):
 U,W=metric_pair(m,X,V,A,B,beta,key[0])
 if len(key)==1:return U,W
 if key[1]=='subset':return U[:,key[2]],W[:,key[2]]
 if key[1]=='scaled':return U[:,key[2]]*np.array(key[3]),W[:,key[2]]*np.array(key[3])
 w=variogram(U,r);return U*w,W*w

def family_candidates(m,X,V,A,B,beta,r,e,seed):
 keys=views(m,X,V,A,B,beta,r,seed);pool=[];old=[];n=len(X)
 for key in keys:
  U,W=metric(m,X,V,A,B,beta,r,key)
  # Exact old candidate family is contained in the expanded family.
  opts=neighbor_predictions(U,W,r,(8,16,32,64),linear=True,quad=True)
  for (k,kind),p in opts.items():
   g,amp,q=amp_choose(e,p)
   rec=(key,k,kind)
   pool.append((g,rec,p,amp))
   if len(key)==1 and k in set(min(n,i) for i in (16,32,64)):old.append((g,rec,p,amp))
 # Add null as a possible selected model.
 null=(0.,None,np.zeros(len(e)),0.)
 pool.sort(key=lambda z:z[0],reverse=True);old.sort(key=lambda z:z[0],reverse=True)
 return max([null,*old],key=lambda z:z[0]),max([null,*pool],key=lambda z:z[0]),pool

def fit_weights(P,e):
 # Mild ridge, nonnegative amplitudes; no unstable cancellation.
 if P.shape[1]==0:return np.empty(0)
 H=np.sqrt(.05*max(float(e@e),1e-20))*np.eye(P.shape[1])
 w=nnls(np.row_stack([P,H]),np.r_[e,np.zeros(P.shape[1])])[0]
 if w.sum()>1.5:w*=1.5/w.sum()
 return w

def choose_mix(pool,e,seed,best):
 # At most one candidate per metric, top 6 metrics; greedy small stack.
 # Test weights on opposite halves of inner validation. Pool ranking
 # already used full inner validation, so this is not an honest outer CV.
 cand=[];seen=set()
 for g,rec,p,amp in pool:
  if g<=0:break
  if rec[0] in seen:continue
  seen.add(rec[0]);cand.append((rec,p))
  if len(cand)==6:break
 if not cand or best[1] is None:return [(best[1],best[3])] if best[1] else [],best[0],False
 P=np.column_stack([z[1] for z in cand]);I=np.random.default_rng(seed).permutation(len(e));folds=np.array_split(I,2)
 def cv(ids):
  pred=np.empty(len(e))
  for a,b in (folds,folds[::-1]):
   w=fit_weights(P[a][:,ids],e[a]);pred[b]=P[b][:,ids]@w
  return improvement(e,pred)
 order=[];unused=list(range(len(cand)));score=-np.inf
 for _ in range(min(3,len(cand))):
  j=max(unused,key=lambda j:cv(order+[j]));v=cv(order+[j])
  if v<score+.0005*np.mean(e*e):break
  order.append(j);unused.remove(j);score=v
 # Conservative gate: cross-fitted stack must beat best single
 # in-sample validation gain by .1% of baseline MSE.
 if len(order)<2 or score<=best[0]+.001*np.mean(e*e):
  return [(best[1],best[3])],best[0],False
 w=fit_weights(P[:,order],e)
 return [(cand[j][0],float(z)) for j,z in zip(order,w) if z>1e-6],score,True

def setup_final(m,X,y,recipe):
 spec=[(i,rec) for i,(rec,u) in m.local.items()]
 A=design(m,X,spec);beta=np.r_[m.root,*[u for rec,u in m.local.values()]]
 r=(y-m.predict(X))/m.scale
 states=[]
 for rec,w in recipe:
  if rec is None:continue
  key,k,kind=rec
  U,_=metric(m,X,X[:1],A,A[:1],beta,r,key)
  # Cache actual training geometry (tree reconstruction by legacy
  # prediction function is counted as prediction cost).
  states.append((key,k,kind,w,U))
 return spec,A,beta,r,states

def predict(m,X,V,st):
 spec,A,beta,r,states=st
 B=design(m,V,spec);p=m.predict(V)
 for key,k,kind,w,U in states:
  _,W=metric(m,X,V,A,B,beta,r,key)
  q=neighbor_predictions(U,W,r,(k,),linear=kind!='mean',quad=kind=='quadratic')[(min(k,len(U)),kind)]
  p+=m.scale*w*q
 return p

def evaluate_views(m,X,y,V):
 d=m.snapshot;a,b=d['a'],d['b'];A,B,beta=[d[k] for k in ('A','B','beta')]
 Y=(y-m.center)/m.scale;r=Y[a]-A@beta;e=Y[b]-B@beta
 t=time.process_time()
 old,best,pool=family_candidates(m,X[a],X[b],A,B,beta,r,e,m.random_state+15201)
 select=time.process_time()-t
 t=time.process_time();mix,score,is_mix=choose_mix(pool,e,m.random_state+15231,best);mix_time=time.process_time()-t
 recipes={'147replay':[(old[1],old[3])] if old[1] else [],'152single':[(best[1],best[3])] if best[1] else [],'152mix':mix}
 out={}
 for k,rec in recipes.items():
  t=time.process_time();st=setup_final(m,X,y,rec);prep=time.process_time()-t
  t=time.process_time();p=predict(m,X,V,st);pred_time=time.process_time()-t
  out[k]=dict(p=p,fit_extra=select+prep+(mix_time if k=='152mix' else 0.),predict=pred_time,choice=rec,used=bool(rec),mix=is_mix if k=='152mix' else False,inner_gain=old[0] if k=='147replay' else best[0] if k=='152single' else score)
 return out
