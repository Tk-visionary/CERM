"""Conditional function synthesis with a regularization path.
One conditional Gram per family, exact validation responses, only
winning scalar atom materialized for Joint.trial. No validation labels
enter basis construction or direction fitting at fixed penalty.
"""
import numpy as np
from scipy.linalg import block_diag,eigh,solve_triangular
from .regional import chol,inv,sym,bounds
from .discovery import local_problem
from .span_solver import families,mat,shape_bound,eval_span

def outside_val(J,b,i):
 K=J.va[0].copy();v=J.va[1]-J.va[0]@J.z
 for j,bb in enumerate(J.blocks):
  C,D,h=bb.va;P=bb.P;u=J.u[j]
  K-=C@P+P.T@C.T-P.T@D@P
  v-=C@u+P.T@(h-C.T@J.z-D@u)
 E=b.V-b.B@b.P;e=b.v-b.V@J.z-b.B@J.u[i]
 return sym(K-E.T@E),v-E.T@e,e

def path(D,h,R,lams):
 L=chol(R)
 T=solve_triangular(L,D,lower=True,check_finite=False)
 T=solve_triangular(L,T.T,lower=True,check_finite=False).T
 v,V=eigh(sym(T));v=np.maximum(v,0.)
 q=V.T@solve_triangular(L,h,lower=True,check_finite=False)
 a=V@(q[:,None]/(v[:,None]+np.array(lams)))
 return solve_triangular(L.T,a,lower=False,check_finite=False),v

def candidates(J,b,i,X,r,L,vs,B,specs,Rs,lams,initial):
 Z=np.column_stack(B);W=np.column_stack([mat(b.vcoords,s) for s in specs])
 R=block_diag(*Rs);C=X.T@Z;Q=inv(L,C);h=Z.T@r
 D=sym(Z.T@Z-C.T@Q)
 s=b.F.shape[1];K,v,e=vs
 T=W-np.column_stack([b.V,b.B])@Q
 if len(lams)==1:
  coeff=inv(chol(D+lams[0]*R),h)[:,None];ev=None
 else:coeff,ev=path(D,h,R,lams)
 out=[]
 for j,lam in enumerate(lams):
  a=coeff[:,j];q=Q@a;delta=T@a;z=J.z-q[:s]
  val=float(J.loss-2*(e@delta-v@q[:s])+delta@delta+q[:s]@K@q[:s])
  if val>=J.loss-.0003*max(initial,1e-9):continue
  amp=np.sqrt(max(float(lam*a@R@a/b.lam),1e-30))
  cs=[];k=0
  for m in B:cs.append(a[k:k+m.shape[1]]/amp);k+=m.shape[1]
  bd=float(sum(shape_bound(sp,c) for sp,c in zip(specs,cs)))
  ok=True
  for l,bb in enumerate(J.blocks):
   u=J.u[l]-q[s:] if l==i else J.u[l]+bb.P@q[:s]
   bound=abs(u)@bounds(bb.recs)
   if l==i:bound+=amp*bd
   if bound>6.:ok=False;break
  if not ok:continue
  rec=('vspan',tuple(specs),tuple(cs),bd)
  gain=float(h@a)
  if gain<=1e-9:continue
  df=float(np.sum(ev/(ev+lam))) if ev is not None else None
  out.append((val,rec,gain,float(lam),df))
 return out,len(coeff),len(lams)

def grow(J,blocks,ids,root_recs,mode,steps,initial,cap):
 history=[];stats=[];maxerr=0.;maxgain=0.
 for step in range(steps):
  changed=False
  for i,b in enumerate(blocks):
   if len(b.recs)>=cap:continue
   X,r,P=local_problem(J,b,i);L=chol(X.T@X+P);vs=outside_val(J,b,i)
   lams=[b.lam] if mode=='pathfixed' else [b.lam*.1,b.lam,b.lam*10,b.lam*100]
   bank=[];width=0;tries=0
   for name,(B,sp,R) in families(b.coords,r,root_recs,b.recs,16311+step*137+i,False,mode=='pathkernel'):
    if not B:continue
    z,w,q=candidates(J,b,i,X,r,L,vs,B,sp,R,lams,initial);tries+=q;width=max(width,w)
    bank.extend((val,rec,gain,lam,df,name,w) for val,rec,gain,lam,df in z)
   stats.append(dict(region=int(ids[i]),step=step,attempts=tries,maxwidth=width))
   if not bank:continue
   val,rec,gain,lam,df,name,w=min(bank,key=lambda z:z[0])
   q=J.trial(i,b.trial(eval_span(b.coords,rec)[:,None],eval_span(b.vcoords,rec)[:,None],[rec],()))
   err=abs(q['loss']-val)/max(1.,abs(val));ge=abs(q['gain']-gain)/max(1.,gain)
   maxerr=max(maxerr,err);maxgain=max(maxgain,ge)
   if max(err,ge)>1e-7:raise ArithmeticError(('path mismatch',err,ge))
   if not all(abs(u)@bounds(bb.recs+[rec] if j==i else bb.recs)<=6. for j,(bb,u) in enumerate(zip(blocks,q['u']))):continue
   J.accept(q);changed=True
   history.append(dict(region=int(ids[i]),family=name,width=w,penalty=lam,edf=df,gain=q['gain'],loss=q['loss']))
  if not changed:break
 return dict(history=history,stats=stats,max_gain_error=maxgain,max_val_error=maxerr)
