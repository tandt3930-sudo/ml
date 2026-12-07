'''1. Algorithm
Step 1: Start.

Step 2: Import the required libraries:
- NumPy for numerical calculations.
- Matplotlib for plotting graphs.
- Pandas for handling datasets (if required).
Step 3: Load or create the dataset containing independent variable \(X\) and dependent variable \(Y\).

Step 4: Initialize the model parameters:
- Slope \(m = 0\)
- Intercept \(c = 0\)
- Learning rate \(\alpha\)
- Number of iterations.
Step 5: Define the Linear Regression hypothesis:
\[
\hat{Y}=mX+c
\]

Step 6: Calculate the Cost Function (Mean Squared Error):
\[
J(m,c)=\frac{1}{2n}\sum_{i=1}^{n}(\hat{Y_i}-Y_i)^2
\]

Step 7: Implement Batch Gradient Descent
1. Calculate predictions for all training samples.
2. Calculate the errors between actual and predicted values.
3. Calculate gradients:
\[
dm=\frac{1}{n}\sum_{i=1}^{n}(\hat{Y_i}-Y_i)X_i
\]

\[
dc=\frac{1}{n}\sum_{i=1}^{n}(\hat{Y_i}-Y_i)
\]

4. Update parameters:
\[
m=m-\alpha dm
\]

\[
c=c-\alpha dc
\]

5. Calculate and store the cost after each iteration.
6. Repeat until the maximum number of iterations is reached.
Step 8: Implement Stochastic Gradient Descent
1. Initialize slope and intercept.
2. Select one training sample at a time.
3. Calculate the predicted value.
4. Calculate the error.
5. Calculate gradients using that single sample:
\[
dm=(\hat{Y_i}-Y_i)X_i
\]

\[
dc=(\hat{Y_i}-Y_i)
\]

6. Update slope and intercept:
\[
m=m-\alpha dm
\]

\[
c=c-\alpha dc
\]

7. Repeat for all training samples.
8. Store the cost after each epoch.
Step 9: Plot the original dataset using a scatter plot.

Step 10: Plot the fitted regression lines obtained using Batch Gradient Descent and Stochastic Gradient Descent.

Step 11: Plot the cost function against the number of iterations/epochs to compare convergence.

Step 12: Display the estimated slope, intercept, and cost values.

Step 13: Stop.'''
import numpy as np
import matplotlib.pyplot as plt

# Dataset
X = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
y = np.array([2, 4, 5, 4, 5, 7, 8, 9, 10, 12])

# Initialize parameters
m = len(X)
w_bgd = 0
b_bgd = 0
w_sgd = 0
b_sgd = 0

learning_rate = 0.01
epochs = 1000

cost_bgd = []
cost_sgd = []

# Cost Function
def compute_cost(X, y, w, b):
    predictions = w * X + b
    return np.sum((predictions - y) ** 2) / (2 * len(X))

# Batch Gradient Descent
for i in range(epochs):

    predictions = w_bgd * X + b_bgd

    dw = np.sum((predictions - y) * X) / m
    db = np.sum(predictions - y) / m

    w_bgd = w_bgd - learning_rate * dw
    b_bgd = b_bgd - learning_rate * db

    cost_bgd.append(compute_cost(X, y, w_bgd, b_bgd))


# Stochastic Gradient Descent
for i in range(epochs):

    for j in range(m):

        prediction = w_sgd * X[j] + b_sgd

        dw = (prediction - y[j]) * X[j]
        db = prediction - y[j]

        w_sgd = w_sgd - learning_rate * dw
        b_sgd = b_sgd - learning_rate * db

    cost_sgd.append(compute_cost(X, y, w_sgd, b_sgd))


# Display Parameters
print("Batch Gradient Descent:")
print("Weight:", w_bgd)
print("Bias:", b_bgd)

print("\nStochastic Gradient Descent:")
print("Weight:", w_sgd)
print("Bias:", b_sgd)


# Plot Regression Lines
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.scatter(X, y, color='blue', label='Actual Data')
plt.plot(X, w_bgd * X + b_bgd, color='red',
         label='Batch Gradient Descent')
plt.plot(X, w_sgd * X + b_sgd, color='green',
         label='Stochastic Gradient Descent')

plt.xlabel("X")
plt.ylabel("Y")
plt.title("Linear Regression")
plt.legend()
plt.grid()


# Plot Cost Function Convergence
plt.subplot(1, 2, 2)
plt.plot(cost_bgd, label='Batch GD')
plt.plot(cost_sgd, label='Stochastic GD')

plt.xlabel("Epochs")
plt.ylabel("Cost")
plt.title("Cost Function Convergence")
plt.legend()
plt.grid()

plt.tight_layout()
plt.show()
