"""Optional fused fine/coarse coordinate search and final recipe rendering."""
import numpy as np
from .moment_discovery import CompiledDictionary
from .fused_native import function,P,I,N


class NestedRenderer:
    def __init__(self,grammar):
        self.g=grammar
        self.render=CompiledDictionary(grammar.active,grammar.d,grammar.eval)
        self.fn=function("nested_render216",[P,P,P,P,P,P,P,I,I,I,I,P,P,N,N,N,P])
        self.tables=self.compile_tables()
        if self.tables is None or self.render.enc is None:self.fn=None

    def compile_tables(self):
        g=self.g
        if not 1<=g.d<=64:return None
        fx=[];fy=[];cx=[];cy=[];fs=[0];cs=[0];mapping=[]
        for (x,y),(u,v) in zip(g.cdfs,g.rawknots):
            if (not len(x) or not len(u) or x[0]!=u[0] or x[-1]!=u[-1]
                    or not np.isin(u,x).all()):
                return None
            # NumPy interpolation has a nonfinite-slope repair. Fall
            # back when the simple fused finite arithmetic is unsafe.
            for a,b in ((x,y),(u,v)):
                with np.errstate(over="ignore",divide="ignore",invalid="ignore"):
                    dx=np.diff(a);sl=np.diff(b)/dx
                if (not np.isfinite(a).all() or not np.isfinite(b).all()
                        or not np.isfinite(dx).all() or np.any(dx<=0)
                        or not np.isfinite(sl).all()):return None
            j=np.clip(np.searchsorted(u,x,side="right")-1,0,max(len(u)-2,0))
            mapping.extend((j+cs[-1]).tolist())
            fx.extend(x.tolist());fy.extend(y.tolist());cx.extend(u.tolist());cy.extend(v.tolist())
            fs.append(len(fx));cs.append(len(cx))
        if not np.isfinite(g.lo).all() or not np.isfinite(g.scale).all() or np.any(g.scale<=0):return None
        return (np.ascontiguousarray(g.lo),np.ascontiguousarray(g.scale),
                *(np.asarray(x,dtype=float) for x in (fx,fy,cx,cy)),
                *(np.asarray(x,dtype=np.int32) for x in (fs,cs,mapping)))

    def __call__(self,X):
        X=np.ascontiguousarray(X,dtype=float);g=self.g
        q=len(g.active)
        if self.fn is None or X.ndim!=2 or X.shape[1]!=g.d or max(X.size,len(X)*q)>=2**31 or not np.isfinite(X).all():
            return self.render(g.coords(X))
        out=np.empty((len(X),q))
        a,par,c=self.render.enc
        self.fn(X,*self.tables,a,par,c,len(X),g.d,q,out)
        return out
