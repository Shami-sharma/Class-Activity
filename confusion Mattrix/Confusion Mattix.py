# Implementation in Python
# From logistic regression example:
from sklearn.metrics import classification_report
print(classification_report(y_test, y_pred))

# Visualization for Blog 3: Confusion Matrix
# Description: A sample 2x2 confusion matrix table with annotations, illustrating true positives, false positives, etc. (Since it's a static table, this is a plotted version for visual impact.)

# Code:
import matplotlib.pyplot as plt
import numpy as np

# Sample confusion matrix data (e.g., for a binary classification like spam detection)
cm = np.array([[50, 5],  # TP, FP
               [3, 42]])  # FN, TN

fig, ax = plt.subplots(figsize=(6, 6))
ax.matshow(cm, cmap='Blues', alpha=0.7)
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        ax.text(j, i, cm[i, j], ha='center', va='center', fontsize=16, color='black')

ax.set_xticks([0, 1])
ax.set_yticks([0, 1])
ax.set_xticklabels(['Predicted Positive', 'Predicted Negative'])
ax.set_yticklabels(['Actual Positive', 'Actual Negative'])
ax.set_title('Sample Confusion Matrix (e.g., Spam Detection)')
ax.set_xlabel('Predicted')
ax.set_ylabel('Actual')
plt.show()














