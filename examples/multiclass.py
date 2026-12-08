from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from cerm import CERMClassifier

X,y=load_iris(return_X_y=True)
X0,X1,y0,y1=train_test_split(X,y,random_state=42,stratify=y)
print(CERMClassifier(random_state=42).fit(X0,y0).score(X1,y1))
