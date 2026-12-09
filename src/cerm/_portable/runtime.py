"""Data-only evaluator. Imports no sklearn, fitted training or native code."""
import numpy as np
import pandas as pd
from scipy.special import expit, softmax
from threadpoolctl import threadpool_limits

from .._internal.structured.input_adapter import InputAdapter
from .._internal.structured.known_predictor import LOG_LINK, known_term, apply_identity
from .._internal.structured.residual_distribution import ResidualDistribution
from .._internal.structured.vector_distribution import VectorResidualDistribution, WeightedECDF
from .distribution import DistributionInference
from .primitives import root_eval, matrix, localcoords, subset, eval_rec, operator, hist_coord, hist_bins


from .validation import require, exact_keys, array, recipe, check_distribution, vec, positive, integer, number


def fixed_instance(cls,state,keys):
    # cls comes only from a literal local allowlist, never from file data.
    exact_keys(state,keys)
    obj=object.__new__(cls)
    for key in keys.split():
        setattr(obj,key,state[key])
    return obj


def restore_distribution(state):
    kind=state.get("kind")
    d={k:v for k,v in state.items() if k!="kind"}
    if kind=="scalar":
        return fixed_instance(ResidualDistribution,d,"axis cuts mix groups global_residuals group_cdf scale cal_residuals cal_groups")
    require(kind=="vector","unknown distribution kind")
    require("global_ecdf" in d and "local_ecdf" in d,"missing ECDF")
    def ecdf(s):
        return fixed_instance(WeightedECDF,s,"values mass")
    d["global_ecdf"]=[ecdf(x) for x in d["global_ecdf"]]
    d["local_ecdf"]=[[ecdf(x) for x in row] for row in d["local_ecdf"]]
    return fixed_instance(VectorResidualDistribution,d,"n_outputs axis prediction_column cuts mix group_cdf scale cal_residuals cal_groups cal_weight global_ecdf local_ecdf")


class FrozenDesign:
    def __init__(self,state):
        exact_keys(state,"grammar splits local extra")
        self.g=state["grammar"]
        exact_keys(self.g,"lo scale cdfs rawknots active")
        self.d=len(array(self.g["lo"],1))
        require(1<=self.d<=64 and array(self.g["scale"],1).shape==(self.d,) and
                np.all(self.g["scale"]>0),"invalid design width/scale")
        for name in ("cdfs","rawknots"):
            require(len(self.g[name])==self.d,"invalid coordinate count")
            for x,p in self.g[name]:
                require(array(x,1).shape==array(p,1).shape and 1<=len(x)<=33 and
                        np.all(np.diff(x)>0),"invalid coordinate knots")
        self.splits={}
        for i,j,t,a,b in state["splits"]:
            require(type(i) is int and 0<=i<=2046 and type(j) is int and 0<=j<self.d
                    and a==2*i+1 and b==2*i+2 and i not in self.splits,
                    "invalid split tree")
            self.splits[i]=(j,t,a,b)
        require(all(i==0 or (i-1)//2 in self.splits for i in self.splits),"disconnected split")
        self.local=state["local"]
        self.extra=state["extra"]
        self.width=len(self.g["active"])+sum(len(rec) for _,rec in self.local)+len(self.extra)
        require(1<=self.width<=4096,"invalid coefficient width")
        # Validate all instructions, including unvisited regional leaves,
        # without executing arbitrary fitted instructions during loading.
        for r in self.g["active"]:recipe(r,self.d,root=True)
        leaves=set(self.route(np.zeros((1,self.d))))
        for i,recs in self.local:
            require(i in leaves,"local recipe refers to non-leaf")
            for r in recs:recipe(r,self.d)
        for i,r in self.extra:
            require(i==-1 or i in leaves,"extra recipe refers to non-leaf")
            recipe(r,self.d)

    def coords(self,X):
        g=self.g
        R=np.column_stack([np.interp(X[:,j],x,p) for j,(x,p) in enumerate(g["cdfs"])])
        U=np.column_stack([np.interp(X[:,j],x,p) for j,(x,p) in enumerate(g["rawknots"])])
        return R,2*R-1,2*np.clip((X-g["lo"])/g["scale"],-.5,1.5)-1,U

    def route(self,R):
        out={}
        def walk(i,ix):
            if i not in self.splits:
                out[i]=ix
                return
            j,t,a,b=self.splits[i]
            ok=R[ix,j]<=t
            walk(a,ix[ok]);walk(b,ix[~ok])
        walk(0,np.arange(len(R)))
        return out

    def design(self,C):
        F=np.column_stack([root_eval(C,r) for r in self.g["active"]])
        route=self.route(C[0])
        local=localcoords(C)
        out=[F]
        for i,recs in self.local:
            require(i in route,"local recipe refers to non-leaf")
            ix=route[i]
            z=np.zeros((len(F),len(recs)))
            # Validate/evaluate even empty local regions via a single row
            # during load validation; runtime skips empty regions.
            if len(ix):z[ix]=matrix(subset(local,ix),recs)
            out.append(z)
        for i,rec in self.extra:
            require(i==-1 or i in route,"extra recipe refers to non-leaf")
            ix=np.arange(len(F)) if i==-1 else route[i]
            z=np.zeros(len(F))
            if len(ix):
                z[ix]=eval_rec(subset(local,ix),rec)
            out.append(z[:,None])
        return np.column_stack(out)


class PortableBase:
    def __init__(self,s):
        self._state=s
        self._input=s["input"]
        inp=self._input
        self.n_features_in_=inp["raw_width"]
        require(type(self.n_features_in_) is int and 1<=self.n_features_in_<=1_000_000,"invalid raw width")
        self._names=inp["names"]
        if self._names is not None:
            require(len(self._names)==self.n_features_in_,"invalid feature names")
            self.feature_names_in_=np.asarray(self._names)
        a=InputAdapter()
        a.identity=inp["identity"]
        a.width=inp["width"]
        require(type(a.identity) is bool and type(a.width) is int and 1<=a.width<=20*self.n_features_in_,"invalid input width")
        self._adapter=a
        if a.identity:
            exact_keys(inp,"identity width raw_width names reducer medians")
            a.medians=array(inp["medians"],1)
            require(len(a.medians)==a.width==self.n_features_in_,"invalid medians")
        else:
            exact_keys(inp,"identity width raw_width names reducer specs")
            a.specs=inp["specs"]
            require(len(a.specs)==self.n_features_in_,"invalid adapter specs")
            w=0
            for t in a.specs:
                if len(t)==3 and t[0]=="numeric":
                    number(t[1]);require(type(t[2]) is bool,"invalid missing indicator")
                    w+=1+int(t[2])
                else:
                    require(len(t)==2 and t[0]=="category" and len(t[1])<=16 and
                            all(type(v) in (str,bool,int,float) for v in t[1]),"invalid categorical spec")
                    require(len(set(t[1]))==len(t[1]),"duplicate category levels")
                    w+=len(t[1])+2
            require(w==a.width,"invalid expanded adapter width")
        self._reducer=inp["reducer"]
        width=a.width
        if self._reducer is not None:
            red=self._reducer
            exact_keys(red,"selected omitted mean scale projection")
            ix=array(red["selected"],1);om=array(red["omitted"],1)
            require(ix.dtype.kind=="i" and om.dtype.kind=="i" and
                    np.array_equal(np.sort(np.r_[ix,om]),np.arange(width)) and 1<=len(ix)<=48,
                    "invalid wide selection")
            p=array(red["projection"],2)
            require(p.shape[1]<=4,"invalid projection count")
            if p.size:
                require(p.shape[0]==len(om) and red["mean"].shape==red["scale"].shape==(len(om),)
                        and np.all(red["scale"]>0),"invalid projection")
            width=len(ix)+p.shape[1]
        self._engine=s["engine"]
        require(self._engine in ("constant","reference","regional","binary"),"unknown engine")
        self._design=None if self._engine=="constant" else FrozenDesign(s["design"])
        if self._design is not None:
            require(self._design.d==width,"adapted/design width mismatch")
            beta=array(s["beta"])
            require(beta.ndim in (1,2) and beta.shape[0]==self._design.width,"invalid coefficient shape")
        self._loss=s["loss"]
        keys="input task engine loss"
        if s["task"]!="regression":keys+=" classes"
        if self._engine=="constant":
            keys+=" constant";number(s["constant"])
        else:
            keys+=" design beta"
        if self._engine=="reference":
            keys+=" non_crossing quantiles"
            require(s["non_crossing"] in ("none","cumulative_max"),"invalid quantile crossing mode")
            if s["quantiles"] is not None:
                q=vec(s["quantiles"])
                require(beta.ndim==2 and beta.shape[1]==len(q) and len(q)>0 and
                        np.all((q>0)&(q<1)) and np.all(np.diff(q)>0),"invalid quantile head")
        if "multiclass_mixture" in s:
            from .multiclass_mix import validate
            require(self._engine=="reference" and s["task"]=="multiclass" and
                    s["loss"]=="softmax" and beta.ndim==2,"invalid mixture task")
            validate(s["multiclass_mixture"],width,beta.shape[1])
            keys+=" multiclass_mixture"
        if self._engine=="binary":
            keys+=" calibration hist"
            scale,bias=s["calibration"];number(scale);number(bias)
            require(beta.ndim==1 and len(s["hist"])<=2,"invalid binary head")
            for (mode,ax,k,scale,amp),q in s["hist"]:
                require(mode in ("rank","raw","logit") and len(ax) in (1,2),"invalid histogram instruction")
                for j in ax:integer(j,0,0 if mode=="logit" else width-1)
                integer(k,2,64);positive(scale);number(amp);vec(q,k**len(ax))
        if self._engine=="regional":
            keys+=" center scale views"
            number(s["center"]);positive(s["scale"])
            require(beta.ndim==1 and len(s["views"])<=3,"invalid regional head")
            if s["views"]:
                keys+=" residuals cap learned"
                residuals=vec(s["residuals"]);positive(s["cap"])
                require(len(residuals)>=3,"invalid donor count")
                l=s["learned"];learned_width=width
                if l is not None:
                    exact_keys(l,"indices mean scale weight")
                    ix=vec(l["indices"]);n=len(ix)
                    require(ix.dtype.kind=="i" and 1<=n<=8 and np.all((ix>=0)&(ix<len(beta)-1)),"invalid learned view")
                    vec(l["mean"],n);vec(l["scale"],n,True);vec(l["weight"],n)
                    learned_width+=n
                for v in s["views"]:
                    exact_keys(v,"key k kind weight donors scale")
                    key=v["key"]
                    require(key[0] in ("raw","rank","learned") and len(key) in (1,2,3),"invalid metric view")
                    n=learned_width if key[0]=="learned" else width
                    if len(key)>1:
                        if key[1]=="subset":
                            require(len(key)==3 and len(key[2]) in (1,2),"invalid metric subset")
                            for j in key[2]:integer(j,0,n-1)
                            n=len(key[2])
                        else:
                            require(key[1]=="variogram" and len(key)==2,"invalid metric modifier")
                            vec(v["scale"],n,True)
                    u=array(v["donors"],2)
                    require(u.shape==(len(residuals),n),"invalid donor geometry")
                    integer(v["k"],3,64);positive(v["weight"])
                    require(v["kind"] in ("mean","linear","quadratic") and
                            (v["kind"]!="quadratic" or n<=8),"invalid local smoother")
        if "distribution" in s:
            keys+=" distribution residual_thresholds distribution_nonnegative"
            require(s["task"]=="regression","classification distribution")
            k=beta.shape[1] if self._engine!="constant" and beta.ndim==2 else 1
            check_distribution(s["distribution"],k,a.width)
            require(type(s["distribution_nonnegative"]) is bool,"invalid distribution support")
            t=array(s["residual_thresholds"])
            require((t.ndim==1 and k==1 or t.ndim==2 and t.shape[0]==k) and t.size>0,"invalid residual grid")
        exact_keys(s,keys)

    def _adapt(self,X,*,return_full=False):
        if isinstance(X,pd.DataFrame):
            if not X.columns.is_unique:
                raise ValueError("Duplicate feature column names")
            if self._names is not None and list(X.columns)!=list(self._names):
                raise ValueError("Feature names or order differ from fitted model")
        A=np.asarray(X)
        if A.ndim!=2 or A.shape[1]!=self.n_features_in_ or not len(A):
            raise ValueError("Expected nonempty 2D input with fitted raw feature count")
        A=self._adapter.transform(A)
        require(A.shape[1]==self._adapter.width,"adapted width mismatch")
        red=self._reducer
        if red is None:
            B=A
        else:
            B=A[:,red["selected"]]
            p=red["projection"]
            if p.size:
                om=red["omitted"]
                Z=np.empty((len(A),p.shape[1]))
                step=max(1,min(1024,1_000_000//len(om)))
                for lo in range(0,len(A),step):
                    hi=min(len(A),lo+step)
                    z=np.clip((A[lo:hi,om]-red["mean"])/red["scale"],-6.,6.)
                    Z[lo:hi]=z@p
                B=np.column_stack([B,Z])
        return (B,A) if return_full else B

    def _raw(self,A):
        s=self._state
        if self._engine=="constant":
            return np.full(len(A),s["constant"])
        C=self._design.coords(A)
        B=self._design.design(C)
        f=B@s["beta"]
        if self._engine=="binary":
            scale,bias=s["calibration"]
            f=scale*f+bias
            for (mode,ax,k,scale,amp),q in s["hist"]:
                f+=amp*q[hist_bins(hist_coord(C,f,mode,scale),ax,k)]
        elif self._engine=="regional":
            if s["views"]:
                raw=np.clip(C[2],-1.5,1.5)
                views={"raw":raw,"rank":C[1]}
                l=s["learned"]
                if l is None:
                    views["learned"]=raw
                else:
                    z=np.clip((B[:,1:][:,l["indices"]]-l["mean"])/l["scale"],-4,4)
                    views["learned"]=np.c_[raw/np.sqrt(raw.shape[1]),z*l["weight"]]
                for v in s["views"]:
                    key=v["key"]
                    W=views[key[0]]
                    if len(key)>1:
                        W=W[:,key[2]] if key[1]=="subset" else W*v["scale"]
                    q=operator(v["donors"],W,v["k"],v["kind"])@s["residuals"]
                    f+=v["weight"]*np.clip(q,-s["cap"],s["cap"])
            f=s["center"]+s["scale"]*f
        return f


class PortableRegressor(DistributionInference, PortableBase):
    """Inference-only regression model, restored from data."""
    def __init__(self,s):
        super().__init__(s)
        require(s["task"]=="regression" and self._engine!="binary","regressor task/engine mismatch")
        require(self._loss in ("squared","multi_squared","huber","quantile","multi_quantile",*LOG_LINK),"unknown regression loss")
        if self._engine in ("constant","regional"):
            require(self._loss=="squared","invalid optimized regression loss")
        if self._engine=="reference":
            b=s["beta"]
            require((b.ndim==2)==(self._loss in ("multi_squared","multi_quantile")),"regression output rank mismatch")
            require((s["quantiles"] is not None)==(self._loss=="multi_quantile"),"quantile state mismatch")
        if "distribution" in s:
            self._residual_distribution_=restore_distribution(s["distribution"])
            self.residual_thresholds_=s["residual_thresholds"]
            self._distribution_nonnegative_=s["distribution_nonnegative"]

    def _predict_adapted(self,A,offset=None,exposure=None):
        f=self._raw(A)
        outputs=f.shape[1] if self._loss=="multi_squared" else None
        term=known_term(self._loss,len(A),offset,exposure,outputs=outputs)
        if self._loss in LOG_LINK:
            return np.exp(np.clip(apply_identity(f,term),-700.,700.))
        if self._loss=="multi_quantile" and self._state["non_crossing"]=="cumulative_max":
            f=np.maximum.accumulate(f,axis=1)
        return apply_identity(f,term)

    def predict(self,X,offset=None,exposure=None):
        with threadpool_limits(limits=1):
            return self._predict_adapted(self._adapt(X),offset,exposure)

    def _distribution_inputs(self,X,offset=None,exposure=None):
        if not hasattr(self,"_residual_distribution_"):
            raise ValueError("Portable model has no calibrated residual distribution")
        with threadpool_limits(limits=1):
            A,full=self._adapt(X,return_full=True)
            f=self._predict_adapted(A,offset,exposure)
        dist=self._residual_distribution_
        ff=f[:,None] if f.ndim==1 and hasattr(dist,"n_outputs") else f
        return dist,dist.group_ids(full,ff),f


class PortableClassifier(PortableBase):
    """Inference-only classifier with the original fitted labels."""
    def __init__(self,s):
        super().__init__(s)
        self._task=s["task"]
        require(self._task in ("binary","binary_reference","multiclass","multilabel"),"unknown classifier task")
        self.classes_=s["classes"]
        require(isinstance(self.classes_,np.ndarray) and self.classes_.ndim==1 and
                len(self.classes_)>=2,"invalid classes")
        require((self._task=="binary" and self._engine=="binary") or
                (self._task!="binary" and self._engine=="reference"),"classifier engine mismatch")
        b=s["beta"]
        if self._task in ("binary","binary_reference"):
            require(len(self.classes_)==2 and b.ndim==1,"invalid binary output shape")
        else:
            require(b.ndim==2 and b.shape[1]==len(self.classes_),"invalid vector class count")

    def predict_proba(self,X):
        with threadpool_limits(limits=1):
            A=self._adapt(X)
            f=self._raw(A)
            if self._task=="multiclass":
                p=softmax(f,axis=1)
                if "multiclass_mixture" in self._state:
                    from .multiclass_mix import predict
                    return predict(p,localcoords(self._design.coords(A)),
                                   self._state["multiclass_mixture"])
                return p
            p=np.clip(expit(f),1e-7,1-1e-7)
            return p if self._task=="multilabel" else np.column_stack([1-p,p])

    def predict(self,X):
        p=self.predict_proba(X)
        return (p>=.5).astype(int) if self._task=="multilabel" else self.classes_[p.argmax(axis=1)]

    def decision_function(self,X):
        if self._task=="multiclass":
            if "multiclass_mixture" in self._state:
                return np.log(np.maximum(self.predict_proba(X),1e-300))
            with threadpool_limits(limits=1):
                return self._raw(self._adapt(X))
        p=self.predict_proba(X)
        return np.log(p)-np.log1p(-p) if self._task=="multilabel" else np.log(p[:,1])-np.log(p[:,0])
