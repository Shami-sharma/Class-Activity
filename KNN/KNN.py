# How It Works
# Choose K, measure distance (Euclidean), vote.

# Code Example

from sklearn.neighbors import KNeighborsClassifier
model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_train, y_train)

# Visualization for Blog 5: KNN
# Description: A scatter plot of the Iris dataset with KNN decision boundaries, showing how proximity classifies points.

# Code:

from sklearn.datasets import load_iris
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.inspection import DecisionBoundaryDisplay
import matplotlib.pyplot as plt
import numpy as np

# Load and split data (use 2 features for 2D plot)
iris = load_iris()
X = iris.data[:, :2]  # Sepal length and width
y = iris.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Train KNN
model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_train, y_train)

# Plot decision boundaries
plt.figure(figsize=(8, 6))
DecisionBoundaryDisplay.from_estimator(model, X, alpha=0.4, response_method='predict')
plt.scatter(X[:, 0], X[:, 1], c=y, edgecolor='k', s=50)
plt.title('KNN Decision Boundaries (Iris Dataset, K=5)')
plt.xlabel('Sepal Length')
plt.ylabel('Sepal Width')
plt.show()