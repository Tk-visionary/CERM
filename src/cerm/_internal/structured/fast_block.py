from .regional import *
from .joint import Block
from .fast_initial_stats import pairs,matrix as fastmat
def pool(C,y,rich=True):
 R,Q,raw,U=C;d=R.shape[1]
 # Candidate recipes only; no full-region feature matrix.
 groups=[]
 for j in range(d):
  groups.extend([[('raw',j)],[('rank',j)],[('hinge',j,t) for t in (.25,.5,.75)],[('rawhinge',j,t) for t in (-.5,0,.5)]])
 for i in range(d):
  for j in range(i,d):
   groups.extend([[('rawquad',i,j)],[('quad',i,j)]])
 if rich:
  # Only strongest two local interaction proposals get a fitted tensor.
  r=y-y.mean();scores=pairs(R,r)
  for _,i,j in sorted(scores,reverse=True)[:2]:
   for mode in (0,1):
    k=5;Z=(R,U)[mode];B=lattice(Z[:,i],Z[:,j],k)
    c=inv(chol(B.T@B+.75*np.eye(k*k)),B.T@r)
    f=B@c;sd=float(f.std())
    if sd>1e-6:groups.append([('tensor',mode,i,j,k,c,float(f.mean()),sd)])
 return groups

class FastBlock(Block):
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
  self.PP=fastmat(self.pc,self.rec,eval_rec);self.norm=np.sum(self.PP*self.PP,axis=0)+.1
  q=max(map(len,self.groups));sentinel=len(self.rec)
  self.ix=np.full((len(self.groups),q),sentinel,dtype=np.int32)
  for i,g in enumerate(self.groups):self.ix[i,:len(g)]=g
