from .moments import gram,cross


import numpy as np


from collections import defaultdict


from scipy import sparse as sp


from scipy.linalg import cholesky,solve_triangular,cho_solve


from . import basis as R


from . import reference_screen as S




def parent(G,y,V,v):
    Q=G.transform(V);best=None
    for mode in (0,1):
        A=G.additive(G.X,(G.raw,G.rank),mode);B=G.additive(V,Q,mode)
        H=gram(A);h=A.T@y
        for a in (.3,3.):
            L=H.copy();L.flat[::len(L)+1]+=a;L[0,0]-=a
            L=cholesky(L,lower=True,check_finite=False)
            c=cho_solve((L,True),h,check_finite=False);p=B@c;loss=float(np.mean((v-p)**2))
            if best is None or loss<best[0]:best=(loss,mode,a,A,B,L,c,p,y-A@c)
    return best
