from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from cerm import CERMRegressor

X,y=load_diabetes(return_X_y=True)
X0,X1,y0,y1=train_test_split(X,y,random_state=42)
model=CERMRegressor(random_state=42).fit(X0,y0)
print(model.score(X1,y1))
