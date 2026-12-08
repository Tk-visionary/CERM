from sklearn.datasets import make_multilabel_classification
from cerm import CERMClassifier

X,y=make_multilabel_classification(n_samples=200,n_features=8,n_classes=3,random_state=42)
model=CERMClassifier(random_state=42).fit(X[:150],y[:150])
print(model.predict_proba(X[150:]).shape)
