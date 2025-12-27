# How Decision Trees Work
# They split data on features, creating branches. Algorithms like CART use Gini impurity or entropy.

# Building and Pruning
# Code with scikit-learn:
from sklearn.tree import DecisionTreeClassifier
model = DecisionTreeClassifier(max_depth=3)
model.fit(X_train, y_train)
# Visualization for Blog 4: Decision Tree
# Description: A visual plot of the decision tree structure, showing splits on features (e.g., from the Iris dataset). This makes the "branching" concept tangible.

# Code:
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# Load and split data
iris = load_iris()
X = iris.data
y = iris.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Train tree
model = DecisionTreeClassifier(max_depth=3, random_state=42)
model.fit(X_train, y_train)

# Plot tree
plt.figure(figsize=(12, 8))
plot_tree(model, feature_names=iris.feature_names, class_names=iris.target_names, filled=True, rounded=True)
plt.title('Decision Tree Visualization (Iris Dataset)')
plt.show()