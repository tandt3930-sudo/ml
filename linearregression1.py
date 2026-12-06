
import matplotlib.pyplot as plt
import random

# Dataset
X = [1, 2, 3, 4, 5, 6, 7, 8]
Y = [2, 4, 5, 4, 5, 7, 8, 9]

m = len(X)

# Initialize parameters
w = 0
b = 0
lr = 0.01
epochs = 100

# Batch Gradient Descent
w1 = 0
b1 = 0
bgd_cost = []

for i in range(epochs):

    dw = 0
    db = 0
    cost = 0

    for j in range(m):
        y_pred = w1 * X[j] + b1
        error = y_pred - Y[j]

        dw += error * X[j]
        db += error
        cost += error ** 2

    dw = (2 / m) * dw
    db = (2 / m) * db

    w1 = w1 - lr * dw
    b1 = b1 - lr * db

    bgd_cost.append(cost / m)

# Stochastic Gradient Descent
w2 = 0
b2 = 0
sgd_cost = []

for i in range(epochs):

    for j in range(m):
        y_pred = w2 * X[j] + b2
        error = y_pred - Y[j]

        dw = 2 * error * X[j]
        db = 2 * error

        w2 = w2 - lr * dw
        b2 = b2 - lr * db

    cost = 0
    for j in range(m):
        y_pred = w2 * X[j] + b2
        cost += (y_pred - Y[j]) ** 2

    sgd_cost.append(cost / m)

# Display parameters
print("Batch Gradient Descent")
print("Slope:", w1)
print("Intercept:", b1)

print("\nStochastic Gradient Descent")
print("Slope:", w2)
print("Intercept:", b2)

# Plot regression lines
plt.scatter(X, Y, color='blue', label='Actual Data')

plt.plot(X, [w1*x + b1 for x in X],
         color='red', label='Batch GD')

plt.plot(X, [w2*x + b2 for x in X],
         color='green', label='Stochastic GD')

plt.xlabel("X")
plt.ylabel("Y")
plt.title("Linear Regression")
plt.legend()
plt.show()

# Plot cost convergence
plt.plot(bgd_cost, label='Batch GD')
plt.plot(sgd_cost, label='Stochastic GD')

plt.xlabel("Epochs")
plt.ylabel("Cost (MSE)")
plt.title("Cost Function Convergence")
plt.legend()
plt.show()
