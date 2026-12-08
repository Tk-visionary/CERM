"""Exact support-factor operator and pilot-preconditioned quadratic solve.

A fixed accepted dictionary has many globally supported columns. Only
compatible piecewise-linear/bilinear columns are represented by shared
local interpolation factors. No cross-family sparsity is assumed.
"""
from collections import defaultdict
import time
import numpy as np
from scipy.linalg import solve_triangular,svd
from .linear_algebra import chol
from .guarded_basis import penalty
from .moment_ledger import complement_blocks
from .moment_discovery import CompiledDictionary


def support_plan(recs,d):
    groups=defaultdict(list)
    for i,r in enumerate(recs):
        kind=r[0]
        if kind in ("rank","hinge","raw"):
            groups[("axis",2 if kind=="raw" else 1,r[1])].append(i)
        elif kind=="proj":
            _,mode,w,kn,c,mu,sd=r
            j=np.flatnonzero(w)
            if (len(j)==1 and w[j[0]]==1 and np.shape(w)==(d,)
                    and mode in (0,1) and sd>0 and np.max(abs((c-mu)/sd))<=8):
                groups[("axis",1+mode,int(j[0]))].append(i)
        elif kind=="tensor":
            _,mode,a,b,k,c,mu,sd=r
            if mode in (0,1) and sd>0 and np.max(abs((c-mu)/sd))<=8:
                groups[("pair",0 if mode==0 else 3,a,b)].append(i)
        elif kind=="quad" and r[1]!=r[2]:
            groups[("pair",0,r[1],r[2])].append(i)
    out=[];used=set()
    for key,cols in groups.items():
        kind,coord,*axes=key
        if kind=="axis":
            # Union of all breakpoints represents coarse and finer
            # functions exactly; no new coefficient/penalty directions.
            if len(cols)<2:continue
            nodes=[np.array([-2.,2.] if coord==2 else [-1.,1.])]
            for i in cols:
                r=recs[i]
                if r[0]=="hinge":nodes.append(np.array([2*r[2]-1]))
                elif r[0]=="proj":nodes.append(np.asarray(r[3]))
            grid=np.unique(np.concatenate(nodes))
            if len(grid)>256:continue
            values=[]
            for i in cols:
                r=recs[i]
                if r[0] in ("rank","raw"):z=grid
                elif r[0]=="hinge":z=np.maximum((grid+1)*.5-r[2],0.)
                else:z=(np.interp(grid,r[3],r[4])-r[5])/r[6]
                values.append(z)
        else:
            if len(cols)<3:continue
            nodes=[np.linspace(0,1,recs[i][4]) for i in cols if recs[i][0]=="tensor"]
            if not nodes:continue
            grid=np.unique(np.concatenate(nodes))
            if len(grid)>64:continue
            values=[]
            for i in cols:
                r=recs[i]
                if r[0]=="quad":
                    v=2*grid-1;z=(v[:,None]*v[None,:]).ravel()
                else:
                    old=np.linspace(0,1,r[4]);c=r[5].reshape(r[4],r[4])
                    # Tensor-product prolongation to the shared finer grid.
                    a=np.stack([np.interp(grid,old,v) for v in c],axis=0)
                    z=(np.stack([np.interp(grid,old,v) for v in a.T],axis=1).ravel()-r[6])/r[7]
                values.append(z)
        out.append((key,np.array(cols),grid,np.ascontiguousarray(np.column_stack(values))))
        used.update(cols)
    return out,np.array([i for i in range(len(recs)) if i not in used],dtype=int)


def cell_coordinate(x,grid):
    x=np.clip(x,grid[0],grid[-1])
    i=np.clip(np.searchsorted(grid,x,side="right")-1,0,len(grid)-2)
    a=(x-grid[i])/(grid[i+1]-grid[i])
    return i,a


def local_support(key,grid,C):
    _,coord,*axes=key
    i,s=cell_coordinate(C[coord][:,axes[0]],grid)
    if key[0]=="axis":return ((i,1-s),(i+1,s))
    j,t=cell_coordinate(C[coord][:,axes[1]],grid)
    k=len(grid);i=i*k+j
    return ((i,(1-s)*(1-t)),(i+1,(1-s)*t),(i+k,s*(1-t)),(i+k+1,s*t))



def whitened_cg(apply,H,L,*,max_iter=32,tol=2e-12):
    """Independent simultaneous CG in pilot-whitened coefficient space.

    Test an explicit, freshly recomputed residual before accepting.
    On breakdown or exhausted budget return None, not an approximate fit.
    """
    rhs=solve_triangular(L,H,lower=True,check_finite=False)
    def unwhite(z):return solve_triangular(L.T,z,lower=False,check_finite=False)
    def op(z):return solve_triangular(L,apply(unwhite(z)),lower=True,check_finite=False)
    z=rhs.copy()
    threshold=tol*np.maximum(np.linalg.norm(rhs,axis=0),1.)
    r=rhs-op(z);direction=r.copy();rr=np.sum(r*r,axis=0)
    for it in range(max_iter+1):
        done=np.sqrt(rr)<=threshold
        if np.all(done):
            true=rhs-op(z)
            if np.all(np.linalg.norm(true,axis=0)<=threshold*2):
                return unwhite(z),it,float(np.max(np.linalg.norm(true,axis=0)/np.maximum(np.linalg.norm(rhs,axis=0),1.)))
            r=true;rr=np.sum(r*r,axis=0);direction=r.copy()
            done=np.sqrt(rr)<=threshold
        if it==max_iter:break
        direction[:,done]=0.
        V=op(direction);den=np.sum(direction*V,axis=0)
        if np.any(~done & ((den<=0)|~np.isfinite(den))):break
        alpha=np.divide(rr,den,out=np.zeros_like(rr),where=~done)
        z+=direction*alpha;r-=V*alpha
        new=np.sum(r*r,axis=0)
        if not np.isfinite(new).all():break
        direction=r+direction*np.divide(new,rr,out=np.zeros_like(rr),where=(rr>0)&~done)
        rr=new
    return None,it,float("inf")


def overlap_plan(recs,d):
    """Map accepted columns to shared knot atoms, including dense singletons."""
    from scipy.sparse import coo_matrix
    plan,other=support_plan(recs,d)
    a=0;row=[];col=[];val=[];projection=[]
    # Include dense remainder as singleton atoms. No false zero
    # assumption for a globally supported primitive/clipped function.
    for j in other:
        row.append(a);col.append(int(j));val.append(1.);a+=1
        projection.append((np.array([j]),np.ones((1,1))))
    specs=[]
    for key,cols,grid,coef in plan:
        m=len(coef)
        ii,jj=np.nonzero(coef)
        row.extend((a+ii).tolist());col.extend(cols[jj].tolist());val.extend(coef[ii,jj].tolist())
        specs.append((key,cols,grid,coef,a))
        a+=m
        if len(cols)>m:
            # Thin right basis: keep all m singular directions,
            # even zero singular values. No numerical rank threshold.
            _,_,V=svd(coef,full_matrices=False,check_finite=False)
            projection.append((cols,V.T))
        else:projection.append((cols,np.eye(len(cols))))
    C=coo_matrix((val,(row,col)),shape=(a,len(recs))).tocsr()
    row=[];col=[];val=[];r=0
    for cols,V in projection:
        ii,jj=np.nonzero(V)
        row.extend(cols[ii].tolist());col.extend((r+jj).tolist());val.extend(V[ii,jj].tolist())
        r+=V.shape[1]
    T=coo_matrix((val,(row,col)),shape=(len(recs),r)).tocsr()
    s=len(other)+sum(4 if key[0]=="pair" else 2 for key,*_ in specs)
    return specs,other,C,T,s


class OverlapMoments:
    """One-pass sparse knot-overlap moments on the disjoint complement.

    B is the local support design, C maps accepted coefficients to
    knot values. A=B C exactly in real arithmetic. Keep B^T B and
    B^T Y, never the population-by-accepted design or original Gram.
    Cross-family blocks are not assumed sparse; cap atom dimension
    and workspace before allocating.
    """
    def __init__(self,basis,X,Y,ids,plan=None,*,block=4096,cap_bytes=192*1024**2):
        from scipy.sparse import csr_matrix
        g=basis.grammar;recs=g.active
        specs,other,C,T,s=overlap_plan(recs,g.d) if plan is None else plan
        self.C=C;self.T=T;self.s=s;self.n=len(X)-len(ids)
        self.p=C.shape[1];self.a=C.shape[0];self.k=Y.shape[1]
        if s<1 or block<1 or self.n<0 or block*s>=2**31:
            raise ValueError("invalid overlap dimensions")
        # Worst-case sparse square plus temporary block support. Use
        # a conservative bound on the two sparse matrices in addition.
        estimate=36*self.a*self.a+32*block*max(s,1)+16*self.a*self.k
        if self.a>2048 or estimate>cap_bytes:
            raise MemoryError("overlap moment budget")
        self.M=csr_matrix((self.a,self.a),dtype=float)
        self.H=np.zeros((self.a,self.k))
        renderer=CompiledDictionary([recs[i] for i in other],g.d,g.eval)
        count=0
        for xb,yb in complement_blocks(X,Y,ids,block):
            C0=g.coords(xb);n=len(xb)
            ix=np.empty((n,s),np.int32);v=np.empty((n,s));q=len(other)
            if q:
                ix[:,:q]=np.arange(q);v[:,:q]=renderer(C0)
            for key,cols,grid,coef,off in specs:
                for u,w in local_support(key,grid,C0):
                    ix[:,q]=off+u;v[:,q]=w;q+=1
            B=csr_matrix((v.ravel(),ix.ravel(),np.arange(0,(n+1)*s,s,dtype=np.int32)),shape=(n,self.a))
            B.eliminate_zeros()
            self.M=self.M+B.T@B
            self.H+=B.T@yb;count+=n
        if count!=self.n:raise ValueError("overlap row mismatch")
        self.M.sum_duplicates();self.M.eliminate_zeros()
        self.rhs=C.T@self.H
        self.bytes=sum(z.data.nbytes+z.indices.nbytes+z.indptr.nbytes for z in (self.C,self.T,self.M))+self.H.nbytes+self.rhs.nbytes

    def normal(self,beta):
        return self.C.T@(self.M@(self.C@beta))


def solve_overlap(basis,X,Y,ids,ledger,*,adaptive=False,direct=False,max_iter=40,cap_bytes=192*1024**2):
    """Solve using exact support overlaps without rescanning complement rows."""
    t=time.process_time()
    if len(ids)!=ledger.rows or not len(ids):
        raise ValueError("pilot ledger row mismatch")
    p=len(basis.grammar.active)
    if adaptive and (p<96 or len(X)-len(ids)<4096):
        return None,dict(matrixfree216="overlap_gate",operator_columns=p)
    try:plan=overlap_plan(basis.grammar.active,basis.grammar.d)
    except (MemoryError,np.linalg.LinAlgError):
        return None,dict(matrixfree216="plan_failure",operator_columns=p)
    _,_,C,T,s=plan;p=C.shape[1];r=T.shape[1];a=C.shape[0]
    # Conservative gate: sparse products have much larger per-entry
    # constants than optimized dense GEMM. Use only genuinely rich
    # shared-support dictionaries, not small/global banks.
    diag=dict(overlap_atoms=a,overlap_support=s,overlap_reduced_width=r,
              operator_columns=p)
    if adaptive and (s>.25*p or a>2*p):
        diag["matrixfree216"]="overlap_gate";return None,diag
    try:O=OverlapMoments(basis,X,Y,ids,plan,cap_bytes=cap_bytes)
    except MemoryError:
        diag["matrixfree216"]="cache_budget";return None,diag
    G,H0=ledger.start(p,O.k);H=H0+O.rhs;pen=penalty(p)
    # Orthogonal right compression preserves the ridge penalty since
    # all grouped columns have identical penalties; intercept is a
    # singleton. Null directions cannot improve the objective.
    G0=(T.T@(T.T@G).T).T
    H1=T.T@H
    P1=(T.T@T.multiply(pen[:,None])).toarray()
    D=C@T
    setup=time.process_time()-t
    def apply(b):return D.T@(O.M@(D@b))+G0@b+P1@b
    direct=(direct and r<p) or (adaptive and r<=.75*p)
    try:
        if direct:
            # A smaller dense system, not the original p-by-p Gram.
            from .linear_algebra import inv
            z=inv(chol(D.T@(O.M@D).toarray()+G0+P1),H1)
            it=0;err=0.
        else:
            L=chol(G0*(len(X)/len(ids))+P1)
            z,it,err=whitened_cg(apply,H1,L,max_iter=max_iter)
    except (np.linalg.LinAlgError,MemoryError):
        diag["matrixfree216"]="solver_failure"
        return None,diag
    diag.update(matrixfree216="converged" if z is not None else "iteration_budget",
                operator_rows=O.n,operator_bytes=O.bytes,dense_equivalent_bytes=O.n*p*8,
                overlap_nnz=int(O.M.nnz),overlap_density=float(O.M.nnz/(a*a)),iterations216=it,operator_setup_cpu=setup,
                operator_solve_cpu=time.process_time()-t-setup,iterative_solver="overlap_direct" if direct else "overlap_cg")
    if z is None:return None,diag
    beta=np.ascontiguousarray(T@z)
    gm=float(np.max(abs(O.normal(beta)+G@beta+pen[:,None]*beta-H)))
    scale=float(np.max(abs(H)))
    diag["whitened_residual216"]=err
    if not np.isfinite(beta).all() or not np.isfinite(gm) or gm>1e-7+1e-9*scale:
        diag["matrixfree216"]="certificate_failure";return None,diag
    return (beta,gm,scale),diag
