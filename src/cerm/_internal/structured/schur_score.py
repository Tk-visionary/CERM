"""Exact conditional inverse using already factorized regional ridge
and root Schur complement. Retains original candidate objective."""
import numpy as np
from .regional import inv,bounds
from .path_solver import outside_val
from .perturb import Score as Original

class Score(Original):
 def __init__(self,J,b,i):
  self.J=J;self.b=b;self.i=i
  self.X=np.column_stack([b.F,b.A])
  self.r=b.y-b.F@J.z-b.A@J.u[i]
  self.V=np.column_stack([b.V,b.B])
  self.K,self.v,self.e=outside_val(J,b,i)
  self.s=b.F.shape[1];self.lam=b.lam
  self.bd=[bounds(bb.recs) for bb in J.blocks]
 def solve(self,C):
  b=self.b;cr=C[:self.s];cl=C[self.s:]
  if not len(cl):return inv(self.J.L,cr)
  v=inv(b.L,cl)
  z=inv(self.J.L,cr-b.tr[0]@v)
  return np.concatenate([z,v-b.P@z],axis=0)
 def train(self,Z):
  C=self.X.T@Z;Q=self.solve(C);h=Z.T@self.r
  S=np.sum(Z*Z,axis=0)-np.sum(C*Q,axis=0)+self.lam
  if np.any(S<=0):raise ArithmeticError('nonpositive conditional curvature')
  a=h/S;return h*a,Q,a
 def valid(self,rec,Q,a):
  J=self.J;root=Q[:self.s]*a
  for j,b in enumerate(J.blocks):
   u=J.u[j]-Q[self.s:]*a if j==self.i else J.u[j]+b.P@root
   v=abs(u)@self.bd[j]
   if j==self.i:v+=abs(a)*rec[-1]
   if v>6.:return False
  return True
