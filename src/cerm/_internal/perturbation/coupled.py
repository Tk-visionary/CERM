from .moments import gram,cross


import numpy as np


from scipy import sparse as sp


from scipy.linalg import cholesky,solve_triangular,cho_solve


from . import parent as P


from . import region as R


from . import basis as E


from . import screen as S


from . import fine as J


def slopes(G,r,splits):
 Z=2*G.rank-1;ids=R.membership(G.rank,splits);out=[]
 for j in np.unique(ids):
    x=Z[ids==j];y=r[ids==j];m=x.mean(0);u=x-m
    score=(u.T@y)**2/(np.sum(u*u,axis=0)+2)
    sel=np.argsort(-score,kind='stable')[:min(3,G.d)] if len(x)>=24 else []
    out.append((int(j),[int(k) for k in sel]))
 return out


def regional(G,Q,splits,choices):
 ids=R.membership(G.rank,splits);qid=R.membership(Q[1],splits)
 Z=2*G.rank-1;V=2*Q[1]-1
 rows=[];cols=[];vals=[];r2=[];c2=[];v2=[];end=0
 for j,sel in choices:
    a=np.flatnonzero(ids==j);b=np.flatnonzero(qid==j)
    sel=np.asarray(sel,dtype=int)
    m=Z[a][:,sel].mean(0) if len(a) else np.full(len(sel),0.)
    for k in range(1+len(sel)):
      if k==0:x=np.ones(len(a));v=np.ones(len(b))
      else:x=Z[a,sel[k-1]]-m[k-1];v=V[b,sel[k-1]]-m[k-1]
      rows.append(a);cols.append(np.full(len(a),end));vals.append(x)
      r2.append(b);c2.append(np.full(len(b),end));v2.append(v);end+=1
 def make(r,c,v,n):
    return sp.csr_matrix((np.concatenate(v),(np.concatenate(r),np.concatenate(c))),shape=(n,end))
 return make(rows,cols,vals,len(Z)),make(r2,c2,v2,len(V))


def select(G,y,V,v,seed,return_state=False):
 loss,mode,alpha,A,B,L,c,p,r=P.parent(G,y,V,v)
 choices,stats=S.screen(G,r,seed)
 spaces=[(int(z[1]),tuple(z[2])) for z in choices[:2]]
 splits,st=R.tree(G,r,seed,maximum=16) if G.d<=32 else ([],{})
 sel=slopes(G,r,splits)
 Q=G.transform(V);R0,R1=regional(G,Q,splits,sel)
 C,D,Phi,ends=J.pair(G,Q,spaces,3 if spaces else 0,R0,R1)
 gram0,cross0,h=J.stats(A,C,Phi,r)
 T=solve_triangular(L,cross0,lower=True,check_finite=False)
 K0=gram0-T.T@T;K0=(K0+K0.T)*.5
 best=(0.,dict(mode=mode,alpha=alpha,spaces=[],level=0,lam=1.,splits=[],slopes=[],regional=False),p,r)
 state=None
 logs=[]
 nr=R0.shape[1];cuts=[0]+list(ends)
 for lam in (1.,10.):
  for use in (False,True):
    start=0 if use else nr;K=K0[start:,start:].copy()
    if not len(K):continue
    pen=np.full(len(K),lam)
    if use:pen[:nr]=2.
    K.flat[::len(K)+1]+=pen
    F=cholesky(K,lower=True,check_finite=False);u=solve_triangular(F,h[start:],lower=True,check_finite=False)
    for level,cut in enumerate(cuts):
      end=nr+cut;k=end-start
      if k<=0:continue
      z=solve_triangular(F[:k,:k].T,u[:k],lower=False,check_finite=False)
      dc=solve_triangular(L.T,T[:,start:end]@z,lower=False,check_finite=False)
      w=Phi[:,start:end]@z;delta=D@w-B@dc;score=E.gain(delta,v-p)
      logs.append(dict(level=level,regional=use,lam=lam,gain=score,columns=k))
      if score>best[0]:
        rec=dict(mode=mode,alpha=alpha,spaces=spaces,level=level,lam=lam,splits=splits if use else [],slopes=sel if use else [],regional=use)
        best=(score,rec,p+delta,r-C@w+A@dc)
        if return_state:
          state=dict(A=A,B=B,L=L,c=c,base_pred=p,base_resid=r,C=C,D=D,Phi=Phi[:,start:end],T=T[:,start:end],F=F[:k,:k],z=z,dc=dc,coef=c-dc,nr=nr if use else 0,Q=Q)
 stats.update(regional_tree=st,logs=logs)
 if return_state:
  if state is None:
    state=dict(A=A,B=B,L=L,c=c,base_pred=p,base_resid=r,C=sp.csr_matrix((G.n,0)),D=sp.csr_matrix((len(V),0)),T=np.zeros((A.shape[1],0)),F=np.zeros((0,0)),z=np.empty(0),dc=np.zeros_like(c),coef=c.copy(),nr=0,Q=Q)
  if 'Phi' not in state:state['Phi']=sp.csr_matrix((0,0))
  return best[1],best[2],best[3],choices,stats,state
 return best[1],best[2],best[3],choices,stats
