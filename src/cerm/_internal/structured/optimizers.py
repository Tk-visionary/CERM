"""Loss-independent coefficient solvers for the structured CERM engine.

The scalar dense path uses diagonal ridge and a constant/intercept first
column. Quadratic moments and disjoint regional blocks use direct solves
without reconstructing row designs. Adaptive Newton uses current loss
terms, exact full-row Hessian actions, reusable SPD preconditioners and
Armijo descent. Shape search, penalties and validation remain caller policy.
"""
import numpy as np
from scipy.linalg.blas import dsyrk
from .linear_algebra import chol,inv,sym
from .losses import SquaredLoss, SmoothScalarLoss

def hessian(A,w,pen):
 from .reuse207 import native_gram
 H=native_gram(A,w,pen)
 if H is not None:return H
 # SYRK uses only lower triangle; mirror for scipy Cholesky.
 from .fused_native import weighted_design
 T=weighted_design(A,w)
 if T is None:T=np.asfortranarray(A*np.sqrt(w)[:,None])
 H=dsyrk(1.,T,trans=1,lower=1)
 H=H+np.tril(H,-1).T
 H.flat[::len(pen)+1]+=pen
 return H

def pcg(A,w,pen,g,L,limit=16,rtol=1e-8):
 from .reuse207 import native_pcg
 native=native_pcg(A,w,pen,g,L,limit,rtol)
 if native is not None:return native
 x=np.zeros_like(g);r=g.copy()
 z=inv(L,r);d=z.copy();rz=float(r@z)
 tol=max(1e-11,rtol*np.linalg.norm(g))
 if np.linalg.norm(r)<=tol:return x,0,True
 for j in range(limit):
  v=A.T@(w*(A@d))+pen*d
  den=float(d@v)
  if den<=0 or not np.isfinite(den):break
  a=rz/den;x+=a*d;r-=a*v
  if np.linalg.norm(r)<=tol:return x,j+1,True
  z=inv(L,r);rz1=float(r@z)
  if rz1<=0 or not np.isfinite(rz1):break
  d=z+(rz1/rz)*d;rz=rz1
 return x,limit,False

def fit_direct(loss: SmoothScalarLoss,A,y,pen,b=None,maxiter=35,pre=None,mode='syrk',stats=None):
 A=np.ascontiguousarray(A);b=np.zeros(A.shape[1]) if b is None else np.array(b,copy=True)
 if not np.any(b):
  b[0]=loss.initial_intercept(y)
 f=A@b;v=penalized_value(loss,y,f,b,pen)
 if stats is None:stats={}
 stats.setdefault('direct',0);stats.setdefault('pcg',0);stats.setdefault('matvec',0);stats.setdefault('fallback',0)
 L=pre
 for _ in range(maxiter):
  r,w=loss.newton_terms(y,f);w=np.maximum(w,1e-12);g=A.T@r-pen*b
  if np.max(abs(g))<1e-7:break
  if mode=='pcg' and L is not None and A.shape[1]>=24:
   z,nn,ok=pcg(A,w,pen,g,L,limit=16)
   stats['pcg']+=1;stats['matvec']+=nn
   if not ok:
    L=chol(hessian(A,w,pen));z=inv(L,g);stats['fallback']+=1;stats['direct']+=1
  else:
   L=chol(hessian(A,w,pen));z=inv(L,g);stats['direct']+=1
  df=A@z;s=1.;gd=float(g@z)
  while s>1e-7:
   c=b+s*z;ff=f+s*df;v0=penalized_value(loss,y,ff,c,pen)
   if v0<=v-1e-4*s*gd+1e-12:break
   s*=.5
  if s<=1e-7:break
  b=c;f=ff;v=v0
  if np.max(abs(s*z))<1e-8:break
 return b


def fit_newton(loss: SmoothScalarLoss,A,y,pen,b=None,maxiter=35,pre=None,mode='adaptive',stats=None,state=None,sample=0):
 A=np.ascontiguousarray(A);b=np.zeros(A.shape[1]) if b is None else np.array(b,copy=True)
 if not np.any(b):
  b[0]=loss.initial_intercept(y)
 f=A@b;v=penalized_value(loss,y,f,b,pen)
 if stats is None:stats={}
 for k in ('direct','pcg','matvec','fallback','iterations','line_trials','reused'):stats.setdefault(k,0)
 L=pre;oldg=None;lastH=None
 if L is not None:stats['reused']+=1
 for it in range(maxiter):
  r,w=loss.newton_terms(y,f);w=np.maximum(w,1e-12);g=A.T@r-pen*b
  gm=float(np.max(abs(g)));gn=float(np.linalg.norm(g))
  if gm<1e-7:break
  stats['iterations']+=1
  if L is not None and A.shape[1]>=12:
   # Forcing terms tighten at small gradient. Relative residual is
   # directly checked by PCG. No fixed approximation at convergence.
   if mode=='strict':eta=1e-8;limit=16
   elif mode=='loose':eta=min(.15,max(1e-8,.08*np.sqrt(gm)));limit=12
   elif mode=='forcing':eta=min(.25,max(1e-8,.1*np.sqrt(gm)));limit=12
   elif mode=='fixed2':eta=.03 if gm>1e-5 else 1e-8;limit=12
   elif mode=='eisen':eta=min(.25,max(1e-8,.4*(gn/oldg)**1.5 if oldg is not None else .05,.025*np.sqrt(gm)));limit=12
   else:eta=min(.08,max(1e-8,.025*np.sqrt(gm)));limit=12
   z,nn,ok=pcg(A,w,pen,g,L,limit=limit,rtol=eta)
   stats['pcg']+=1;stats['matvec']+=nn
   if not ok and sample and len(y)>max(2*sample,4*A.shape[1]):
    # deterministic uniform row subset; sampling affects only
    # preconditioning, never objective or exact matrix-vector product.
    ids=np.random.default_rng(18801+it).choice(len(y),sample,replace=False)
    Hs=hessian(A[ids],w[ids]*(len(y)/sample),pen);L=chol(Hs)
    z,nn,ok=pcg(A,w,pen,g,L,limit=16,rtol=eta)
    stats['matvec']+=nn;stats['sample_refresh']=stats.get('sample_refresh',0)+1
    # This is approximate curvature, not exact H. Keep previous H
    # only for a valid preconditioner across the regularization path.
    lastH=Hs
   if not ok:
    lastH=hessian(A,w,pen);L=chol(lastH);z=inv(L,g);stats['fallback']+=1;stats['direct']+=1
  else:
   lastH=hessian(A,w,pen);L=chol(lastH);z=inv(L,g);stats['direct']+=1
  df=A@z;s=1.;gd=float(g@z)
  while s>1e-7:
   c=b+s*z;ff=f+s*df;v0=penalized_value(loss,y,ff,c,pen);stats['line_trials']+=1
   if v0<=v-1e-4*s*gd+1e-12:break
   s*=.5
  if s<=1e-7:break
  b=c;f=ff;v=v0;oldg=gn
  if np.max(abs(s*z))<1e-8:break
 # Check final gradient; if inexact iterations have stalled, use
 # the original exact/direct solver rather than silently accept.
 if np.max(abs(A.T@loss.newton_terms(y,A@b)[0]-pen*b))>=1e-7:
  b=fit_direct(loss,A,y,pen,b,mode='syrk',stats=stats)
  stats['polish']=stats.get('polish',0)+1
 if state is not None:
  state['L']=L
  state['H']=lastH
  state['pen']=pen.copy()
 return b

def extend(L,C,D):
 from scipy.linalg import solve_triangular
 t=solve_triangular(L,C,lower=True,check_finite=False)
 s=np.sqrt(max(float(D-t@t),1e-16))
 out=np.zeros((len(L)+1,len(L)+1));out[:-1,:-1]=L;out[-1,:-1]=t;out[-1,-1]=s
 return out


def penalized_value(loss, y, f, beta, pen):
    """Evaluate the scalar loss plus diagonal L2 penalty at raw scores."""
    return loss.value(y,f)+.5*float((pen*beta)@beta)


def solve_moments(G,h,pen):
    """Minimize .5 beta'G beta - h'beta + .5 beta'diag(pen) beta."""
    return inv(chol(G+np.diag(pen)),h)


def solve_mixed_moments(H,h,G,g,pen,eta):
    """Blend two quadratic criteria; preserve Stage182 sampled-LOO math."""
    return solve_moments((1-eta)*H+eta*G,(1-eta)*h+eta*g,pen)


def solve_partitioned(root,regions,root_pen,local_lam,mode="joint"):
    """Eliminate disjoint regional coefficient blocks without dense assembly."""
    if mode not in ("joint","fixed"):
        raise ValueError("Unknown regional solve mode")
    H,h,_=root
    H0=H+np.diag(root_pen)
    M=H0.copy();b=h.copy();solves=[]
    for C,D,e in regions:
        L=chol(D+local_lam*np.eye(len(e)));P=inv(L,C.T);q=inv(L,e)
        M-=C@P;b-=C@q;solves.append((P,q))
    z=inv(chol(M if mode=="joint" else H0),b if mode=="joint" else h)
    return z,[q-P@z for P,q in solves]


def fit_coefficients(loss: SmoothScalarLoss,A,y,pen,b=None,*,solver="auto",
                     maxiter=35,pre=None,mode="adaptive",stats=None,state=None,sample=0):
    """Common scalar smooth-loss entry point.

    Inputs are already validated finite arrays with a first intercept column
    for Newton initialization. pen is the diagonal L2 penalty, nonnegative
    with sufficient regularization for a positive definite active Hessian.
    The caller owns basis growth, loss domain checking and regularization.
    Returned coefficients have no link transform applied. The solver is
    not a universal convergence certificate; iteration limits still apply.
    """
    if y.ndim != 1:
        raise ValueError("Scalar coefficient solver requires a one-dimensional target")
    if solver not in ("auto","quadratic","newton","direct"):
        raise ValueError("Unknown coefficient solver")
    if solver=="auto":
        solver="quadratic" if isinstance(loss,SquaredLoss) else "newton"
    if solver=="quadratic":
        if not isinstance(loss,SquaredLoss):
            raise ValueError("Quadratic solve requires squared loss")
        return solve_moments(A.T@A,A.T@y,pen)
    if solver=="direct":
        return fit_direct(loss,A,y,pen,b,maxiter=maxiter,pre=pre,mode=mode,stats=stats)
    return fit_newton(loss,A,y,pen,b,maxiter=maxiter,pre=pre,mode=mode,stats=stats,
                      state=state,sample=sample)
