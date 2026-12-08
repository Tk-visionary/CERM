"""Structural validation for the fixed portable v1 instruction set."""
import numpy as np


def require(condition,message):
    if not condition:
        raise ValueError("Invalid portable state: "+message)


def exact_keys(d,keys):
    require(isinstance(d,dict) and set(d)==set(keys.split()),"unexpected/missing fields")


def array(a,ndim=None):
    require(isinstance(a,np.ndarray) and a.dtype.kind in "fiu" and
            (ndim is None or a.ndim==ndim),"invalid numeric array")
    return a


def number(x):
    require(type(x) in (float,int) and np.isfinite(x),"invalid scalar")
    return x


def positive(x):
    require(number(x)>0,"expected positive scalar")


def integer(x,lo,hi):
    require(type(x) is int and lo<=x<=hi,"invalid integer/index")
    return x


def vec(x,n=None,positive_only=False):
    a=array(x,1)
    require(n is None or len(a)==n,"invalid vector length")
    if positive_only:
        require(np.all(a>0),"invalid scale vector")
    return a


def knots(x):
    a=vec(x)
    require(2<=len(a)<=4096 and np.all(np.diff(a)>0),"invalid interpolation knots")


def recipe(r,d,root=False,depth=0):
    require(depth<=24 and isinstance(r,tuple) and len(r)>0 and isinstance(r[0],str),"invalid recipe")
    tag=r[0]
    sizes={"one":1,"raw":2,"rank":2,"hinge":3,"quad":3,"rawhinge":3,"rawquad":3,
           "tensor":8,"proj":7,"hatshape":10,"parenthat":11,"shape":9,"vshape":8,
           "perturb":12,"perturbspan":4,"vspan":4,"vproduct":7,"root_atom":2}
    require(tag in sizes and len(r)==sizes[tag],"unknown recipe or arity")
    if root:
        require(tag in ("one","raw","rank","hinge","quad","tensor","proj"),"invalid root recipe")
    def axis(x):
        integer(x,0,d-1)
    def child(q):
        recipe(q,d,depth=depth+1)
    def descriptor(t,length=3):
        require(isinstance(t,tuple) and len(t)==length,"invalid descriptor")
        child(t[0]);number(t[1]);positive(t[2])
    def directions(rs,mu,sd,w):
        require(isinstance(rs,tuple) and 1<=len(rs)<=256,"invalid direction width")
        for q in rs:child(q)
        vec(mu,len(rs));vec(sd,len(rs),True);vec(w,len(rs))
    if tag=="one":
        return
    if tag in ("raw","rank","hinge","rawhinge","quad","rawquad"):
        axis(r[1])
        if tag.endswith("quad"):axis(r[2])
        if tag.endswith("hinge"):number(r[2])
    elif tag=="root_atom":
        recipe(r[1],d,True,depth+1)
    elif tag=="tensor":
        _,mode,i,j,k,c,mu,sd=r
        integer(mode,0,1);axis(i);axis(j);integer(k,2,64);vec(c,k*k);number(mu);positive(sd)
    elif tag=="proj":
        _,mode,w,kn,c,mu,sd=r
        integer(mode,0,1);vec(w,d);knots(kn);integer(len(vec(c)),2,4096);number(mu);positive(sd)
    elif tag in ("hatshape","parenthat"):
        if tag=="parenthat":
            descriptor(r[1])
            r=(tag,*r[2:])
        _,rs,mu,sd,w,scale,k,mean,c,bd=r
        directions(rs,mu,sd,w);positive(scale);integer(k,2,128);vec(mean,k);vec(c,k);number(bd)
    elif tag=="shape":
        _,mode,ws,kn,k,c,mu,sd,bd=r
        integer(mode,0,1);integer(k,2,64)
        require(len(ws)==len(kn) and len(ws) in (1,2),"invalid projected lattice")
        for w,x in zip(ws,kn):vec(w,d);knots(x)
        vec(c,k**len(ws));number(mu);positive(sd);number(bd)
    elif tag=="vshape":
        _,rs,mu,sd,w,k,c,bd=r
        directions(rs,mu,sd,w);integer(k,2,128);vec(c,k);number(bd)
    elif tag=="perturb":
        _,rs,mu,sd,w,v,b,e,k,m,s,bd=r
        directions(rs,mu,sd,w);vec(v,len(rs));integer(k,0,4)
        number(b);number(e);number(m);positive(s);number(bd)
    elif tag=="perturbspan":
        _,atoms,c,bd=r
        integer(len(atoms),1,256);vec(c,len(atoms));number(bd)
        for a in atoms:
            require(a[0]=="perturb","invalid perturbation atom");child(a)
    elif tag=="vproduct":
        _,a,b,k,c,v,bd=r
        integer(k,2,128);descriptor(a,4);descriptor(b,4)
        vec(a[3],k);vec(b[3],k);vec(c,k);vec(v,k);number(bd)
    elif tag=="vspan":
        _,specs,cs,bd=r
        require(len(specs)==len(cs) and 1<=len(specs)<=256,"invalid span")
        for sp,c in zip(specs,cs):
            if sp[0]=="u":
                _,a,k,mean=sp
                descriptor(a);integer(k,2,128);n=k
            elif sp[0]=="t":
                _,a,b,k,mean=sp
                descriptor(a);descriptor(b);integer(k,2,64);n=k*k
            elif sp[0]=="k":
                _,rs,centers,h,mean=sp
                require(1<=len(rs)<=256,"invalid kernel descriptors")
                for q in rs:descriptor(q)
                z=array(centers,2);n=len(z)
                require(z.shape[1]==len(rs) and 1<=n<=4096,"invalid kernel centers")
                positive(h)
            else:
                raise ValueError("Invalid span instruction")
            vec(mean,n);vec(c,n)
        number(bd)


def check_ecdf(d):
    exact_keys(d,"values mass")
    x=vec(d["values"]);w=vec(d["mass"],len(x)+1)
    require(len(x)>0 and np.all(np.diff(x)>=0) and w[0]==0 and w[-1]==1 and
            np.all(np.diff(w)>=0),"invalid empirical CDF")


def check_distribution(s,k,d):
    require(isinstance(s,dict),"invalid distribution")
    vector=s.get("kind")=="vector"
    require(vector or s.get("kind")=="scalar","unknown distribution kind")
    if vector:
        exact_keys(s,"kind n_outputs axis prediction_column cuts mix group_cdf scale cal_residuals cal_groups cal_weight global_ecdf local_ecdf")
        require(s["n_outputs"]==k,"distribution output mismatch")
        if s["axis"]==-1:integer(s["prediction_column"],0,k-1)
        else:require(s["prediction_column"] is None,"unexpected output axis")
    else:
        exact_keys(s,"kind axis cuts mix groups global_residuals group_cdf scale cal_residuals cal_groups")
        require(k==1,"scalar distribution on vector model")
    integer(s["axis"],-2,d-1)
    cuts=vec(s["cuts"]);ng=len(cuts)+1
    require(ng<=8 and np.all(np.diff(cuts)>0) and (s["axis"]!=-2 or ng==1),"invalid residual strata")
    mix=vec(s["mix"],ng)
    require(np.all((mix>=0)&(mix<=1)),"invalid mixture weight")
    scale=array(s["scale"])
    require(scale.shape==((ng,k) if vector else (ng,)) and np.all(scale>0),"invalid residual scale")
    r=array(s["cal_residuals"],2 if vector else 1)
    g=vec(s["cal_groups"],len(r))
    require(len(r)>=20 and g.dtype.kind=="i" and np.all((g>=0)&(g<ng)) and
            (not vector or r.shape[1]==k),"invalid calibration scores")
    def cdf(x,n):
        a=vec(x,n)
        require(len(a)>0 and np.all(np.diff(a)>=-1e-14) and a[0]>=0 and a[-1]==1,"invalid mixture CDF")
    require(len(s["group_cdf"])==ng,"invalid group CDF count")
    if vector:
        w=s["cal_weight"]
        if w is not None:require(np.all(vec(w,len(r))>=0),"invalid calibration weight")
        require(len(s["global_ecdf"])==k and len(s["local_ecdf"])==ng,"invalid ECDF shape")
        for e in s["global_ecdf"]:check_ecdf(e)
        for row,cs in zip(s["local_ecdf"],s["group_cdf"]):
            require(len(row)==len(cs)==k,"invalid ECDF outputs")
            for j,(e,c) in enumerate(zip(row,cs)):
                check_ecdf(e);cdf(c,len(s["global_ecdf"][j]["values"]))
    else:
        G=vec(s["global_residuals"])
        require(len(G)>0 and np.all(np.diff(G)>=0) and len(s["groups"])==ng,"invalid reference residuals")
        for x,c in zip(s["groups"],s["group_cdf"]):
            require(len(vec(x))>0 and np.all(np.diff(x)>=0),"invalid stratum residuals")
            cdf(c,len(G))
