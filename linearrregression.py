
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
