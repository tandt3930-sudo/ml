
# Q5: Linear Regression
#
# ALGORITHM:
# 1. Import required libraries.
# 2. Load the Iris dataset from CSV.
# 3. Select input features X and output target y.
# 4. Split the dataset into training and testing sets.
# 5. Create a Linear Regression model.
# 6. Train the model using fit().
# 7. Predict output values using predict().
# 8. Calculate MSE, MAE, RMSE and R2 score.
# 9. Plot actual values versus predicted values.
#
# FORMULA:
# y = m1*x1 + m2*x2 + m3*x3 + c
#
# Cost Function:
# MSE = (1/n) * SUM((Actual - Predicted)^2)

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

from sklearn.metrics import mean_squared_error
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import r2_score

import numpy as np

# Load dataset
data = pd.read_csv("iris_binary_dataset.csv")

# Select input features
X = data[["sepal_length", "sepal_width", "petal_width"]]

# Select output target
y = data["petal_length"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create Linear Regression model
model = LinearRegression()

# Train model
model.fit(X_train, y_train)

# Predict output
y_pred = model.predict(X_test)

# Display coefficients
print("LINEAR REGRESSION")
print("-----------------")

print("Intercept:", model.intercept_)
print("Coefficients:", model.coef_)

# Evaluate model
mse = mean_squared_error(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\nMODEL EVALUATION")

print("Mean Squared Error:", mse)
print("Mean Absolute Error:", mae)
print("Root Mean Squared Error:", rmse)
print("R2 Score:", r2)

# Display actual and predicted values
print("\nACTUAL VS PREDICTED")

for actual, predicted in zip(y_test, y_pred):
    print("Actual:", actual, "Predicted:", predicted)

# Plot actual vs predicted
plt.scatter(y_test, y_pred)

plt.xlabel("Actual Petal Length")
plt.ylabel("Predicted Petal Length")
plt.title("Actual vs Predicted Values")

# Reference line
minimum = min(y_test.min(), y_pred.min())
maximum = max(y_test.max(), y_pred.max())

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    color="red"
)

plt.grid()
plt.show()

