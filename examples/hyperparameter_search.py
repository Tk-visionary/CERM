from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import GridSearchCV, train_test_split

from cerm import CERMClassifier

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=.25, stratify=y, random_state=42
)
search = GridSearchCV(
    CERMClassifier(random_state=42),
    {"strategy": ["fixed", "histogram", "logistic"]},
    scoring="neg_log_loss",
    cv=3,
    n_jobs=1,
).fit(X_train, y_train)
print(search.best_params_)
print(search.score(X_test, y_test))
