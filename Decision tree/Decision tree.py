# How Decision Trees Work
# They split data on features, creating branches. Algorithms like CART use Gini impurity or entropy.

# Building and Pruning
# Code with scikit-learn:
# Step 1: Import required libraries
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import seaborn as sns
import matplotlib.pyplot as plt

# Step 2: Load the Iris dataset
iris = load_iris()
X = iris.data       # Features
y = iris.target     # Labels

# Step 3: Split the dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# Step 4: Create the Decision Tree Classifier
model = DecisionTreeClassifier(
    max_depth=3,
    random_state=42
)

# Step 5: Train the model
model.fit(X_train, y_train)

# Step 6: Make predictions
y_pred = model.predict(X_test)

# Step 7: Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)
print("Model Accuracy:", accuracy)

# Step 8: Generate Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:\n", cm)

# Step 9: Visualize Confusion Matrix
plt.figure(figsize=(6, 4))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=iris.target_names,
    yticklabels=iris.target_names
)
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.title("Confusion Matrix - Decision Tree Classifier")
plt.show()

# Step 10: Print Classification Report
report = classification_report(
    y_test,
    y_pred,
    target_names=iris.target_names
)
print("\nClassification Report:\n")
print(report)

# Visualization for Blog 4: Decision Tree
# Description: A visual plot of the decision tree structure, showing splits on features (e.g., from the Iris dataset). This makes the "branching" concept tangible.

# Code:
# from sklearn.datasets import load_iris
# from sklearn.tree import DecisionTreeClassifier, plot_tree
# from sklearn.model_selection import train_test_split
# import matplotlib.pyplot as plt

# # Load and split data
# iris = load_iris()
# X = iris.data
# y = iris.target
# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# # Train tree
# model = DecisionTreeClassifier(max_depth=3, random_state=42)
# model.fit(X_train, y_train)

# # Plot tree
# plt.figure(figsize=(12, 8))
# plot_tree(model, feature_names=iris.feature_names, class_names=iris.target_names, filled=True, rounded=True)
# plt.title('Decision Tree Visualization (Iris Dataset)')
# plt.show()