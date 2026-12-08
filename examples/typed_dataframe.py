import numpy as np
import pandas as pd
from cerm import CERMRegressor

rng=np.random.default_rng(42)
X=pd.DataFrame({"x":rng.normal(size=100),"group":rng.choice(["a","b",None],100)})
y=X["x"].to_numpy()+2*(X["group"]=="b").to_numpy()
X.loc[0,"x"]=np.nan
print(CERMRegressor().fit(X,y).predict(X[:4]))
