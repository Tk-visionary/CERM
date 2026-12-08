"""Exact candidate gain/amplitude and guard, batched over validation rows."""
import numpy as np
def score(e,opts):
 if not opts:return []
 keys=list(opts);P=np.column_stack([opts[k] for k in keys]);n=len(e)
 a=np.clip((e@P)/np.maximum(np.sum(P*P,axis=0),1e-30),0,1.5)
 q=P*a;d=e[:,None]**2-(e[:,None]-q)**2
 g=d.mean(0)-.5*d.std(0)/np.sqrt(n)-.001*np.mean(e*e)
 return [(float(x),k,opts[k],float(w)) for x,k,w in zip(g,keys,a)]
