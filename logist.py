
# Q6: LOGISTIC REGRESSION USING BGD AND SGD

# ALGORITHM:
# 1. Import required libraries.
# 2. Load the Iris binary dataset from CSV.
# 3. Separate input features and target labels.
# 4. Convert species names into numerical values.
# 5. Split data into training and testing sets.
# 6. Standardize the input features.
# 7. Initialize weights, bias and learning rate.
# 8. Apply Batch Gradient Descent:
#    a. Calculate predictions using sigmoid function.
#    b. Calculate gradients using all training samples.
#    c. Update weights and bias.
# 9. Apply Stochastic Gradient Descent:
#    a. Select one sample at a time.
#    b. Calculate prediction error.
#    c. Update weights and bias.
# 10. Predict test classes using threshold 0.5.
# 11. Calculate accuracy, precision, recall and F1-score.
# 12. Plot decision boundaries and cost convergence.
# 13. Stop.

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score
from sklearn.metrics import recall_score, f1_score

# 1. Load dataset
data = pd.read_csv("iris_binary_dataset.csv")

# 2. Select two features for easy decision boundary visualization
X = data[['petal_length', 'petal_width']].values

# 3. Convert species into numerical values
y = data['species'].map({
    'versicolor': 0,
    'virginica': 1
}).values

# 4. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 5. Standardize features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 6. Sigmoid function
def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))

# 7. Initialize parameters
learning_rate = 0.1
epochs = 1000
n = len(X_train)

# ==================================
# BATCH GRADIENT DESCENT
# ==================================

w = np.zeros(X_train.shape[1])
b = 0
bgd_cost = []

for i in range(epochs):

    # Calculate predictions
    y_pred = sigmoid(np.dot(X_train, w) + b)

    # Calculate error
    error = y_pred - y_train

    # Calculate gradients using all samples
    dw = np.dot(X_train.T, error) / n
    db = np.sum(error) / n

    # Update parameters
    w = w - learning_rate * dw
    b = b - learning_rate * db

    # Calculate cost
    cost = -np.mean(
        y_train * np.log(y_pred + 1e-10) +
        (1 - y_train) * np.log(1 - y_pred + 1e-10)
    )

    bgd_cost.append(cost)

# BGD predictions
bgd_pred = (sigmoid(np.dot(X_test, w) + b) >= 0.5).astype(int)

# Save BGD parameters
bgd_w = w.copy()
bgd_b = b

# ==================================
# STOCHASTIC GRADIENT DESCENT
# ==================================

w = np.zeros(X_train.shape[1])
b = 0
sgd_cost = []

for epoch in range(epochs):

    total_cost = 0

    # Process one sample at a time
    for j in range(n):

        xi = X_train[j]
        yi = y_train[j]

        # Calculate prediction
        pred = sigmoid(np.dot(xi, w) + b)

        # Calculate error
        error = pred - yi

        # Update weights and bias
        w = w - learning_rate * error * xi
        b = b - learning_rate * error

        total_cost += -(
            yi * np.log(pred + 1e-10) +
            (1 - yi) * np.log(1 - pred + 1e-10)
        )

    sgd_cost.append(total_cost / n)

# SGD predictions
sgd_pred = (sigmoid(np.dot(X_test, w) + b) >= 0.5).astype(int)

# Save SGD parameters
sgd_w = w.copy()
sgd_b = b

# ==================================
# EVALUATION
# ==================================

print("BATCH GRADIENT DESCENT")
print("Accuracy:", accuracy_score(y_test, bgd_pred))
print("Precision:", precision_score(y_test, bgd_pred))
print("Recall:", recall_score(y_test, bgd_pred))
print("F1 Score:", f1_score(y_test, bgd_pred))

print("\nSTOCHASTIC GRADIENT DESCENT")
print("Accuracy:", accuracy_score(y_test, sgd_pred))
print("Precision:", precision_score(y_test, sgd_pred))
print("Recall:", recall_score(y_test, sgd_pred))
print("F1 Score:", f1_score(y_test, sgd_pred))

# ==================================
# PLOT COST CONVERGENCE
# ==================================

plt.plot(bgd_cost, label="Batch GD")
plt.plot(sgd_cost, label="Stochastic GD")
plt.xlabel("Epochs")
plt.ylabel("Cost")
plt.title("Cost Function Convergence")
plt.legend()
plt.grid()
plt.show()

# ==================================
# PLOT DECISION BOUNDARIES
# ==================================

xx, yy = np.meshgrid(
    np.linspace(X_train[:, 0].min()-0.5, X_train[:, 0].max()+0.5, 100),
    np.linspace(X_train[:, 1].min()-0.5, X_train[:, 1].max()+0.5, 100)
)

grid = np.c_[xx.ravel(), yy.ravel()]

plt.figure(figsize=(12, 5))

for i, (weights, bias, name) in enumerate([
    (bgd_w, bgd_b, "Batch GD"),
    (sgd_w, sgd_b, "Stochastic GD")
]):

    Z = sigmoid(np.dot(grid, weights) + bias)
    Z = (Z >= 0.5).astype(int).reshape(xx.shape)

    plt.subplot(1, 2, i+1)
    plt.contourf(xx, yy, Z, alpha=0.3)
    plt.scatter(
        X_train[:, 0], X_train[:, 1],
        c=y_train, edgecolors='black'
    )
    plt.xlabel("Petal Length (Standardized)")
    plt.ylabel("Petal Width (Standardized)")
    plt.title(name + " Decision Boundary")

plt.tight_layout()
plt.show()
