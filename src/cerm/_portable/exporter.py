"""Compile explicit inference-only data from fitted structured estimators."""
import numpy as np
from threadpoolctl import threadpool_limits

from .codec import write_state


def fields(obj,names):
    return {name:getattr(obj,name) for name in names.split()}


def adapter_state(model):
    a = model._input_adapter_
    out = fields(a,"identity width")
    out.update(raw_width=model.n_features_in_,
               names=getattr(model,"feature_names_in_",None), reducer=None)
    if a.identity:
        out["medians"]=a.medians
    else:
        out["specs"]=a.specs
    red=getattr(a,"reducer",None)
    if red is not None:
        out["reducer"]=fields(red,"selected omitted mean scale projection")
    return out


def grammar_state(g):
    return fields(g,"lo scale cdfs rawknots active")


def regional_state(engine):
    m=engine.m
    return dict(grammar=grammar_state(m.grammar),
                splits=[(i,*m.tree.splits[i],*m.tree.children[i]) for i in sorted(m.tree.splits)],
                local=engine.spec, extra=getattr(engine,"extra",[]))


def residual_state(dist):
    if hasattr(dist,"n_outputs"):
        out=fields(dist,"n_outputs axis prediction_column cuts mix group_cdf scale cal_residuals cal_groups cal_weight")
        out["kind"]="vector"
        out["global_ecdf"]=[fields(d,"values mass") for d in dist.global_ecdf]
        out["local_ecdf"]=[[fields(d,"values mass") for d in row] for row in dist.local_ecdf]
    else:
        out=fields(dist,"axis cuts mix groups global_residuals group_cdf scale cal_residuals cal_groups")
        out["kind"]="scalar"
    return out


def snapshot(model):
    """No training classes are written to the file, only selected values."""
    out=dict(input=adapter_state(model), loss=model.fit_diagnostics_["loss"])
    e=model._engine_
    task=getattr(model,"_task_",None)
    out.update(task="regression" if task is None else task)
    if task is not None:
        out["classes"]=model.classes_
    if e is None:
        out.update(engine="constant",constant=model._constant_)
    elif hasattr(e,"basis"):
        out.update(engine="reference", design=dict(grammar=grammar_state(e.basis.grammar),
                                                    splits=[],local=[],
                                                    extra=[(-1,r) for r in getattr(e.basis,"local_recipes",())]),
                   beta=e.beta, non_crossing=e.non_crossing,
                   quantiles=e.quantiles)
        if getattr(e,"mixture",None) is not None:
            out["multiclass_mixture"]=e.mixture
    elif task is not None:
        out.update(engine="binary", design=regional_state(e), beta=e.beta,
                   calibration=getattr(e,"calibration",(1.,0.)),
                   hist=list(zip(getattr(e,"hrecs",[]),getattr(e,"hcoef",[]))))
    else:
        # Compile the fixed residual smoother. Only donor coordinates and
        # final residuals are required; no training design/targets or
        # neighbor tree object are serialized.
        out.update(engine="regional",design=regional_state(e),beta=e.c,
                   center=e.m.center,scale=e.m.scale,views=[])
        if e.geo:
            r=e.Y-e.A@e.c
            out["residuals"]=r
            out["cap"]=3*max(float(r.std()),1e-12)
            learned=None
            if any(key[0]=="learned" for key,k,kind,w,U in e.geo):
                mu=e.A[:,1:].mean(0);sd=e.A[:,1:].std(0)
                score=abs(e.beta[1:])*sd
                ix=np.argsort(-score,kind="stable")[:min(8,len(score))]
                ix=ix[sd[ix]>1e-8]
                if len(ix):
                    w=np.sqrt(score[ix]/max(score[ix].sum(),1e-20))
                    learned=dict(indices=ix,mean=mu[ix],scale=sd[ix],weight=w)
            out["learned"]=learned
            out["views"]=[dict(key=key,k=k,kind=kind,weight=w,donors=U,scale=scale)
                          for (key,k,kind,w,U),scale in zip(e.geo,e.transforms)]
    dist=getattr(model,"_residual_distribution_",None)
    if dist is not None:
        out["distribution"]=residual_state(dist)
        out["residual_thresholds"]=model.residual_thresholds_
        out["distribution_nonnegative"]=model._distribution_nonnegative_
    return out


def export_model(model,path):
    with threadpool_limits(limits=1):
        state=snapshot(model)
    return write_state(path,state)
