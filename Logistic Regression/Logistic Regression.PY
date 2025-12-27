# Step-by-Step Implementation in Python
# Using scikit-learn on the Iris dataset.
# 1.Import and Load Data:
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
import seaborn as sns

iris = load_iris()
X = iris.data
y = iris.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# 2.Train the Model:
model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

# 3.Predict and Evaluate:
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)
print(f"Accuracy: {acc}")
sns.heatmap(cm, annot=True)
plt.show()

# Visualization for Blog 2: Logistic Regression
# Description: A heatmap of the confusion matrix from the Iris dataset example. It shows prediction accuracy across classes, highlighting true positives/negatives.

# Code:
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

# Load and split data
iris = load_iris()
X = iris.data
y = iris.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Train and predict
model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# Confusion matrix heatmap
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=iris.target_names, yticklabels=iris.target_names)
plt.title('Confusion Matrix: Logistic Regression on Iris Dataset')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()






