# Step-by-Step Implementation in Python
# Let's code it! We'll use scikit-learn and a sample dataset.
# 1.Import Libraries and Data:
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt

# Sample data: Years of experience vs. Salary
data = {'Experience': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        'Salary': [30000, 35000, 40000, 45000, 50000, 55000, 60000, 65000, 70000, 75000]}
df = pd.DataFrame(data)

# 2.Prepare Data:
X = df[['Experience']]  # Feature
y = df['Salary']        # Target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3.Train the Model:
model = LinearRegression()
model.fit(X_train, y_train)
print(f"Intercept: {model.intercept_}, Slope: {model.coef_[0]}")

#  4.Predict and Evaluate:
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f"MSE: {mse}, R²: {r2}")

# 5.Visualize:
plt.scatter(X, y, color='blue')
plt.plot(X, model.predict(X), color='red')
plt.title('Linear Regression: Experience vs. Salary')
plt.xlabel('Years of Experience')
plt.ylabel('Salary')
plt.show()

# # Visualization for Blog 1: Linear Regression
# # Description: A scatter plot of the sample data (years of experience vs. salary)
# # with the red regression line overlaid. This visually demonstrates the linear
# #  relationship and model fit.
# import numpy as np
# import pandas as pd
# from sklearn.model_selection import train_test_split
# from sklearn.linear_model import LinearRegression
# from sklearn.metrics import mean_squared_error, r2_score
# import matplotlib.pyplot as plt

# # Sample data: Years of experience vs. Salary
# data = {'Experience': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
#         'Salary': [30000, 35000, 40000, 45000, 50000, 55000, 60000, 65000, 70000, 75000]}
# df = pd.DataFrame(data)

# # Sample data
# data = {'Experience': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
#         'Salary': [30000, 35000, 40000, 45000, 50000, 55000, 60000, 65000, 70000, 75000]}
# df = pd.DataFrame(data)

# # Train model
# X = df[['Experience']]
# y = df['Salary']
# model = LinearRegression()
# model.fit(X, y)

# # Plot
# plt.figure(figsize=(8, 6))
# plt.scatter(X, y, color='blue', label='Actual Data')
# plt.plot(X, model.predict(X), color='red', linewidth=2, label='Regression Line')
# plt.title('Linear Regression: Experience vs. Salary')
# plt.xlabel('Years of Experience')
# plt.ylabel('Salary ($)')
# plt.legend()
# plt.grid(True)
# plt.show()