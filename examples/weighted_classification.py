import numpy as np
from sklearn.datasets import load_breast_cancer
from cerm import CERMClassifier

X,y=load_breast_cancer(return_X_y=True)
w=np.where(y==1,2.,1.)
model=CERMClassifier(random_state=42).fit(X,y,sample_weight=w)
print(model.fit_diagnostics_)
