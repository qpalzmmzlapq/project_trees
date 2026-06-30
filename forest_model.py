from sklearn.datasets import fetch_california_housing
import matplotlib.pyplot as mpt
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import numpy as np

data = fetch_california_housing(as_frame=True)
X = data.data
y = data.target
# df = pd.DataFrame(X)
# cor = df.corr(method="pearson")
# sns.heatmap(cor)
# print(cor)
# mpt.show()

scores = []
for i in range(1, 20):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )
    model = RandomForestRegressor(n_estimators=i, random_state=42)
    model.fit(X_train, y_train)
    scores.append(mean_squared_error(y_test, model.predict(X_test)))
mpt.plot(np.arange(1, 20), scores)
mpt.show()
