import ctypes as C


from pathlib import Path


import heapq


import numpy as np


from . import basis as R


B=16


from .native import Library
lib=Library("region_hist.c")


I=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')


U=np.ctypeslib.ndpointer(dtype=np.uint8,flags='C_CONTIGUOUS')


F=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')


lib.hist.argtypes=[C.c_int]*4+[I,U,F,F,F];lib.hist.restype=None


lib.hist.argtypes=[C.c_int]*4+[I,U,F,F,F];lib.hist.restype=None


def hist(Z,Ix,r,ids):
 n,d=Z.shape;H=np.zeros((d,B,2+3*d))
 lib.hist(n,d,B,len(ids),np.ascontiguousarray(ids,np.int32),Ix,Z,r,H)
 return H


def merit(H,d,lam=2.):
 n=H[...,0];h=H[...,1];den=np.maximum(n,1.)
 m=H[...,2:2+d];v=np.maximum(H[...,2+d:2+2*d]-m*m/den[...,None],0.)
 c=H[...,2+2*d:]-m*h[...,None]/den[...,None]
 return h*h/(n+2.)+np.max(c*c/(v+lam),axis=-1)


def candidate(H,minchild,noise):
 d=len(H);P=np.cumsum(H,axis=1);T=P[:,-1:,:];L=P[:,:-1];Rr=T-L
 gain=merit(L,d)+merit(Rr,d)-merit(T,d)
 ok=(L[...,0]>=minchild)&(Rr[...,0]>=minchild)
 gain=np.where(ok,gain,-np.inf)
 j,k=np.unravel_index(np.argmax(gain),gain.shape)
 if not np.isfinite(gain[j,k]) or gain[j,k]<=max(1e-16,2.*noise):return None
 return float(gain[j,k]),int(j),int(k+1)


def tree(G,r,seed,maximum=24):
 n,d=G.rank.shape;Z=np.ascontiguousarray(2*G.rank-1);I=np.ascontiguousarray(np.minimum((G.rank*B).astype(np.int32),B-1),np.uint8)
 r=np.ascontiguousarray(r);rng=np.random.default_rng(seed+9500);ids=np.sort(rng.choice(n,min(4096,n),replace=False)).astype(np.int32)
 noise=float(np.mean(r*r));minchild=24
 H=hist(Z,I,r,ids);nodes=[(ids,H)];heap=[];splits=[];scans=[len(ids)]
 def push(a):
  q=candidate(nodes[a][1],minchild,noise)
  if q:heapq.heappush(heap,(-q[0],a,q[1],q[2]))
 push(0)
 while heap and len(splits)<maximum-1:
  _,a,j,k=heapq.heappop(heap);ix,H=nodes[a];ok=I[ix,j]<k;left=ix[ok];right=ix[~ok]
  # exact sibling difference from disjoint row partition.
  if len(left)<=len(right):
   hl=hist(Z,I,r,left);hr=H-hl;scans.append(len(left))
  else:
   hr=hist(Z,I,r,right);hl=H-hr;scans.append(len(right))
  l=len(nodes);h=l+1;nodes.extend(((left,hl),(right,hr)));splits.append((a,j,k,l,h));push(l);push(h)
 return splits,dict(pilot_rows=len(ids),scanned_rows=sum(scans),splits=len(splits))


def membership(Z,splits):
 n=len(Z);labels=np.zeros(n,np.int32)
 for a,j,k,l,h in splits:
  ix=np.flatnonzero(labels==a);labels[ix]=np.where(Z[ix,j]*B<k,l,h)
 return labels
