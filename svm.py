#Support Vector Machine (SVM) with GridSearchCV
from sklearn.metrics import accuracy_score
from sklearn import datasets
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.svm import SVC

iris = datasets.load_iris()

X = iris.data
y = iris.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

param_grid = {
    'C': [0.1, 1, 10, 50, 70, 100],
    'gamma': [1, 0.1, 0.01, 0.001],
    'kernel': ['rbf', 'linear', 'poly', 'sigmoid']
}

grid_search = GridSearchCV(
    SVC(),
    param_grid,
    refit=True,
    verbose=1,
    cv=5
)

grid_search.fit(X_train, y_train)

print(f"Best parameters: {grid_search.best_params_}")

grid_predictions = grid_search.predict(X_test)

print(f"accuracy : {accuracy_score(y_test, grid_predictions)}")
