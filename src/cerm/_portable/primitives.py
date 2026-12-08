"""Frozen evaluation primitives from the structured engine.

Format v1 preserves the mathematical formulas and ordering of the
training-time evaluator. No discovery, compiler, fitting or C kernels.
"""
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix



def root_eval(coords,rec):
        R,Q,raw,U=coords
        kind=rec[0]
        if kind=='one':return np.ones(len(R))
        if kind=='raw':return raw[:,rec[1]]
        if kind=='rank':return Q[:,rec[1]]
        if kind=='hinge':return np.maximum(R[:,rec[1]]-rec[2],0.)
        if kind=='quad':return Q[:,rec[1]]*Q[:,rec[2]]
        if kind=='tensor':
            _,mode,i,j,k,c,mu,sd=rec;Z=(R,U)[mode]
            # Sparse lattice evaluation: only four nonzero coefficients.
            t=np.clip(Z[:,i],0,1)*(k-1);u=np.clip(Z[:,j],0,1)*(k-1)
            a=np.minimum(t.astype(int),k-2);b=np.minimum(u.astype(int),k-2);s=t-a;v=u-b
            f=(1-s)*(1-v)*c[a*k+b]+(1-s)*v*c[a*k+b+1]+s*(1-v)*c[(a+1)*k+b]+s*v*c[(a+1)*k+b+1]
            return np.clip((f-mu)/sd,-8,8)
        if kind=='proj':
            _,mode,w,kn,c,mu,sd=rec
            Z=(Q,raw)[mode];u=np.interp(Z@w,kn,np.linspace(0,1,len(kn)))
            t=u*(len(c)-1);i=np.minimum(t.astype(int),len(c)-2);a=t-i
            f=(1-a)*c[i]+a*c[i+1]
            return np.clip((f-mu)/sd,-8,8)
        raise ValueError(kind)

def subset(C,ix):return tuple(z[ix] for z in C)

def localcoords(C):return (C[0],C[1],np.clip(C[2],-1.25,1.25),C[3])

def coordinate(C,rec):
 if rec[0]=='root_atom':return root_eval(C,rec[1])
 return eval_rec(C,rec)

def coordinate_t(U,w,scale):
 return np.clip((U@w/scale+3.)/6.,0.,1.)

def hat_value(C,rec):
 _,recs,mu,sd,w,scale,k,mean,c,bd=rec
 U=np.clip((np.column_stack([coordinate(C,r) for r in recs])-mu)/sd,-3.,3.)
 t=coordinate_t(U,w,scale)
 return np.interp(t,np.linspace(0.,1.,k),c)-mean@c

def parent_val(C,p):
 rec,mu,sd=p
 return np.clip((coordinate(C,rec)-mu)/sd,-3.,3.)

def parent_value(C,rec):
 _,p,recs,mu,sd,w,scale,k,mean,c,bd=rec
 phi=parent_val(C,p)
 U=np.clip((np.column_stack([coordinate(C,r) for r in recs])-mu)/sd,-3.,3.)
 t=coordinate_t(U,w,scale)
 return phi*(np.interp(t,np.linspace(0,1,k),c)-mean@c)

def smooth(t,k):
 centers=np.linspace(-2.5,2.5,k);h=(centers[1]-centers[0])*.85
 # Omit common -t^2 term for stable softmax.
 a=t[:,None]*centers/(h*h)-centers*centers/(2*h*h)
 a-=a.max(1,keepdims=True);B=np.exp(a);B/=B.sum(1,keepdims=True)
 deriv=B*(centers-B@centers[:,None])/(h*h)
 return B,deriv

def coords_matrix(C,recs):
 return np.column_stack([coordinate(C,q) for q in recs])

def eval_atom(C,rec):
 _,recs,mu,sd,w,k,c,bd=rec
 U=np.clip((coords_matrix(C,recs)-mu)/sd,-3.,3.)
 return smooth(U@w,k)[0]@c

def perturb_raw(U,W,D,B,E,k):
 t=U@W+B;v=U@D+E
 F=np.empty_like(t)
 for j in range(len(KINDS)):
  ix=np.flatnonzero(k==j);x=t[:,ix];y=v[:,ix]
  if j==0:F[:,ix]=np.sin(x)
  elif j==1:F[:,ix]=np.tanh(x)
  elif j==2:F[:,ix]=np.exp(-.5*x*x)
  elif j==3:F[:,ix]=np.tanh(x)*np.tanh(y)
  else:F[:,ix]=np.sin(x)*np.exp(-.5*y*y)
 return F

def perturb_value(C,rec):
 _,recs,mu,sd,w,d,b,e,k,m,s,bd=rec
 U=np.clip((np.column_stack([coordinate(C,r) for r in recs])-mu)/sd,-3.,3.)
 return (perturb_raw(U,w[:,None],d[:,None],np.array([b]),np.array([e]),np.array([k]))[:,0]-m)/s

def eval_space(C,rec):
 _,atoms,c,bd=rec
 return sum(a*perturb_value(C,r) for a,r in zip(c,atoms))

def base_u(C,desc):
 rec,mu,sd=desc
 return np.clip((coordinate(C,rec)-mu)/sd,-3,3)

def uni(C,spec):
 _,desc,k,mean=spec
 return smooth(base_u(C,desc),k)[0]-mean

def span_tensor(C,spec):
 _,d1,d2,k,mean=spec
 a=smooth(base_u(C,d1),k)[0];b=smooth(base_u(C,d2),k)[0]
 return (a[:,:,None]*b[:,None,:]).reshape(len(a),k*k)-mean

def kernel(C,spec):
 _,desc,centers,h,mean=spec
 U=np.column_stack([base_u(C,q) for q in desc])
 dist=np.maximum(np.sum(U*U,1)[:,None]+np.sum(centers*centers,1)-2*U@centers.T,0.)
 Q=np.exp(-.5*dist/(h*h))
 return Q-mean

def span_mat(C,spec):
 if spec[0]=='u':return uni(C,spec)
 if spec[0]=='t':return span_tensor(C,spec)
 return kernel(C,spec)

def eval_span(C,rec):
 _,specs,cs,bd=rec
 out=np.zeros(len(C[0]))
 for sp,c in zip(specs,cs):out+=span_mat(C,sp)@c
 return out

def product_basis(C,desc,k):
 rec,mu,sd,mean=desc
 u=np.clip((coordinate(C,rec)-mu)/sd,-3,3)
 return smooth(u,k)[0]-mean

def eval_product(C,rec):
 _,d1,d2,k,c,d,bd=rec
 return (product_basis(C,d1,k)@c)*(product_basis(C,d2,k)@d)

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

def weights(Z,w,ridge):
 mu=(w[:,None,:]@Z)[:,0,:];T=Z-mu[:,None,:]
 H=T.transpose(0,2,1)@(T*w[:,:,None])+ridge*np.eye(T.shape[2])
 q=np.linalg.solve(H,mu[:,:,None])
 return w*(1-(T@q)[:,:,0])

def operator(U,V,k,kind,loo=False):
 n,d=U.shape;k=min(k,n-1 if loo else n)
 if k<3:return csr_matrix((len(V),n))
 ds,ix=cKDTree(U).query(V,k=k+int(loo),workers=1)
 if loo:
  assert len(U)==len(V)
  # Remove actual self index, not merely the first zero-distance row.
  mask=ix!=np.arange(n)[:,None]
  order=np.argsort(~mask,axis=1,kind='stable')[:,:k]
  ds=np.take_along_axis(ds,order,axis=1);ix=np.take_along_axis(ix,order,axis=1)
  assert np.all(ix!=np.arange(n)[:,None])
 vals=np.empty_like(ds)
 for lo in range(0,len(V),128):
  hi=min(lo+128,len(V));I=ix[lo:hi];D=ds[lo:hi]
  h=np.maximum(D[:,-1],1e-8);w=np.exp(-2*(D/h[:,None])**2);w/=w.sum(1,keepdims=True)
  if kind=='mean':vals[lo:hi]=w;continue
  Z=(U[I]-V[lo:hi,None,:])/h[:,None,None];ridge=.05
  if kind=='quadratic':
   i,j=np.triu_indices(d);Z=np.concatenate([Z,Z[:,:,i]*Z[:,:,j]],axis=2);ridge=.12
  vals[lo:hi]=weights(Z,w,ridge)
 return csr_matrix((vals.ravel(),(np.repeat(np.arange(len(V)),k),ix.ravel())),shape=(len(V),n))

def hist_coord(C,f,mode,scale):
 if mode=='rank':return np.clip(C[0],0,1)
 if mode=='raw':return np.clip((C[2]+1.5)/3,0,1)
 if mode=='logit':return (.5+.5*np.tanh(f/scale))[:,None]
 raise ValueError(mode)

def hist_bins(U,ax,k):
 Z=np.minimum((np.clip(U[:,ax],0,1)*k).astype(np.int32),k-1)
 return Z[:,0] if len(ax)==1 else k*Z[:,0]+Z[:,1]

KINDS = ('sin','tanh','rbf','product','window')

def eval_rec(C,r):
 R,Q,raw,U=C;k=r[0]
 if k=='parenthat':return parent_value(C,r)
 if k=='hatshape':return hat_value(C,r)
 if k=='perturbspan':return eval_space(C,r)
 if k=='perturb':return perturb_value(C,r)
 if k=='vspan':return eval_span(C,r)
 if k=='vproduct':return eval_product(C,r)
 if k=='vshape':return eval_atom(C,r)
 if k=='shape':return eval_shape(C,r)
 if k=='one':return np.ones(len(R))
 if k=='raw':return raw[:,r[1]]
 if k=='rank':return Q[:,r[1]]
 if k=='hinge':return np.maximum(R[:,r[1]]-r[2],0)
 if k=='rawhinge':return np.maximum(raw[:,r[1]]-r[2],0)
 if k=='rawquad':return raw[:,r[1]]*raw[:,r[2]]
 if k=='quad':return Q[:,r[1]]*Q[:,r[2]]
 if k=='tensor':
  _,mode,i,j,k,c,mu,sd=r;Z=(R,U)[mode]
  x=np.clip(Z[:,i],0,1)*(k-1);y=np.clip(Z[:,j],0,1)*(k-1)
  a=np.minimum(x.astype(int),k-2);b=np.minimum(y.astype(int),k-2);s=x-a;t=y-b
  f=(1-s)*(1-t)*c[a*k+b]+(1-s)*t*c[a*k+b+1]+s*(1-t)*c[(a+1)*k+b]+s*t*c[(a+1)*k+b+1]
  return np.clip((f-mu)/sd,-8,8)
 raise ValueError(k)

def matrix(C,recs):
 return np.column_stack([eval_rec(C,r) for r in recs]) if recs else np.empty((len(C[0]),0))
