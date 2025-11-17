import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix

data = load_iris()
x = data.data
y = data.target

model = LogisticRegression(max_iter=200)

param_grid = {
	'C': [0.001, 0.01, 0.1, 1, 10, 100],
	'penalty': ['l1', 'l2'],
	'solver': ['liblinear']
}

grid = GridSearchCV(
	estimator=model,
	param_grid=param_grid,
	cv=5,
	scoring='accuracy',
	n_jobs=-1,
	verbose=1
)

grid.fit(x, y)

print(f"\nBest Parameters: {grid.best_params_}\n")
print(f"Best CV Accuracy: {grid.best_score_:.4f}\n")

best_model = grid.best_estimator_
y_pred = best_model.predict(x)

print("Classification Report=================================================\n")
print(classification_report(y, y_pred, target_names=data.target_names))

print("\nConfusion Matrix====================================================\n")
print(confusion_matrix(y, y_pred))
