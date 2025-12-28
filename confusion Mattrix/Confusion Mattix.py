# # Implementation in Python
# Confusion Matrix & Classification Report Demo
# Step 1: Import Libraries
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import matplotlib.pyplot as plt

# Step 2: Load Dataset
iris = load_iris()
X = iris.data
y = iris.target

# Step 3: Split Dataset (70% train, 30% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# Step 4: Train Logistic Regression Model
model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

# Step 5: Make Predictions
y_pred = model.predict(X_test)

# Step 6: Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:\n", cm)

# Visualize Confusion Matrix with Heatmap
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=iris.target_names, yticklabels=iris.target_names)
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.show()

# Step 7: Classification Report
report = classification_report(y_test, y_pred, target_names=iris.target_names)
print("Classification Report:\n", report)



# from sklearn.metrics import classification_report
# print(classification_report(y_test, y_pred))

# Visualization for Blog 3: Confusion Matrix
# Description: A sample 2x2 confusion matrix table with annotations, illustrating true positives, false positives, etc. (Since it's a static table, this is a plotted version for visual impact.)

# # Code:
# import matplotlib.pyplot as plt
# import numpy as np

# # Sample confusion matrix data (e.g., for a binary classification like spam detection)
# cm = np.array([[50, 5],  # TP, FP
#                [3, 42]])  # FN, TN

# fig, ax = plt.subplots(figsize=(6, 6))
# ax.matshow(cm, cmap='Blues', alpha=0.7)
# for i in range(cm.shape[0]):
#     for j in range(cm.shape[1]):
#         ax.text(j, i, cm[i, j], ha='center', va='center', fontsize=16, color='black')

# ax.set_xticks([0, 1])
# ax.set_yticks([0, 1])
# ax.set_xticklabels(['Predicted Positive', 'Predicted Negative'])
# ax.set_yticklabels(['Actual Positive', 'Actual Negative'])
# ax.set_title('Sample Confusion Matrix (e.g., Spam Detection)')
# ax.set_xlabel('Predicted')
# ax.set_ylabel('Actual')
# plt.show()














