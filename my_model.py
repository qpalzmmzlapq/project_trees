import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as mpt

titanic = fetch_openml(name="titanic", version=1, as_frame=True)
pd.set_option("display.max_column", None)

X = titanic.data
y = titanic.target
print(X)
sex_data = np.array(X["sex"])
del X["name"]
del X["cabin"]
del X["embarked"]
del X["home.dest"]
del X["ticket"]
del X["boat"]
print(X)
new_sex_data = np.where(sex_data == "female", 0, 1)
X["sex"] = new_sex_data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, random_state=42, test_size=0.3
)
best = 0
scores = []
best_accuracy = 0
for i in range(1, 20):
    tree = DecisionTreeClassifier(max_depth=i, min_samples_leaf=4)
    tree.fit(X_train, y_train)
    scores.append(tree.score(X_test, y_test))
    if accuracy_score(y_test, tree.predict(X_test)) > best_accuracy:
        best = i
        best_accuracy = accuracy_score(y_test, tree.predict(X_test))
print(best)
tree = DecisionTreeClassifier(max_depth=best, min_samples_leaf=4)
tree.fit(X_train, y_train)
print(tree.score(X_test, y_test))
mpt.plot(np.arange(1, 20), scores)
mpt.show()
