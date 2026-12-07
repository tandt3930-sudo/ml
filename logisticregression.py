'''Q6. Logistic Regression using BGD and SGD
Algorithm:
1. Start.
2. Import the required libraries.
3. Load a binary classification dataset.
4. Split the dataset into training and testing sets.
5. Initialize weights \(w\), bias \(b\), learning rate and iterations.
6. Calculate predicted probability using the Sigmoid function:
\[
\hat y=\frac{1}{1+e^{-(wX+b)}}
\]

7. Calculate the loss using Binary Cross-Entropy:
\[
J=-\frac{1}{n}\sum_{i=1}^{n}
[y_i\log\hat y_i+(1-y_i)\log(1-\hat y_i)]
\]

8. Batch Gradient Descent:
- Calculate gradients using all training samples.
\[
dw=\frac{1}{n}X^T(\hat Y-Y)
\]

\[
db=\frac{1}{n}\sum(\hat Y-Y)
\]

- Update weights and bias:
\[
w=w-\alpha dw
\]

\[
b=b-\alpha db
\]

9. Stochastic Gradient Descent:
- Select one training sample at a time.
- Calculate prediction error:
\[
error=\hat y_i-y_i
\]

- Update parameters:
\[
w=w-\alpha(error)X_i
\]

\[
b=b-\alpha(error)
\]

10. Predict classes using threshold 0.5.
11. Calculate accuracy, precision, recall and F1-score.
12. Plot the decision boundary.
13. Stop.'''
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score
from sklearn.metrics import recall_score, f1_score, confusion_matrix

# Load Dataset
data = load_breast_cancer()

# Select two features for decision boundary visualization
X = data.data[:, [0, 1]]
y = data.target

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Feature Scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Add Bias Column
X_train = np.c_[np.ones(X_train.shape[0]), X_train]
X_test = np.c_[np.ones(X_test.shape[0]), X_test]

# Sigmoid Function
def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))

# Cost Function
def compute_cost(X, y, w):
    m = len(y)
    h = sigmoid(X @ w)
    epsilon = 1e-10
    return -np.mean(
        y * np.log(h + epsilon) +
        (1-y) * np.log(1-h + epsilon)
    )

# Initialize Parameters
n = X_train.shape[1]
w_bgd = np.zeros(n)
w_sgd = np.zeros(n)

learning_rate = 0.01
epochs = 1000

cost_bgd = []
cost_sgd = []

# Batch Gradient Descent
for i in range(epochs):

    h = sigmoid(X_train @ w_bgd)

    gradient = (X_train.T @ (h-y_train)) / len(y_train)

    w_bgd -= learning_rate * gradient

    cost_bgd.append(compute_cost(X_train, y_train, w_bgd))


# Stochastic Gradient Descent
for i in range(epochs):

    for j in np.random.permutation(len(y_train)):

        h = sigmoid(X_train[j] @ w_sgd)

        gradient = X_train[j] * (h-y_train[j])

        w_sgd -= learning_rate * gradient

    cost_sgd.append(compute_cost(X_train, y_train, w_sgd))


# Prediction Function
def predict(X, w):
    return (sigmoid(X @ w) >= 0.5).astype(int)


# Predictions
y_pred_bgd = predict(X_test, w_bgd)
y_pred_sgd = predict(X_test, w_sgd)


# Evaluation Function
def evaluate(y_test, y_pred, name):

    print("\n", name)

    print("Accuracy:",
          accuracy_score(y_test, y_pred))

    print("Precision:",
          precision_score(y_test, y_pred))

    print("Recall:",
          recall_score(y_test, y_pred))

    print("F1 Score:",
          f1_score(y_test, y_pred))

    print("Confusion Matrix:\n",
          confusion_matrix(y_test, y_pred))


# Evaluate Both Models
evaluate(y_test, y_pred_bgd, "Batch Gradient Descent")
evaluate(y_test, y_pred_sgd, "Stochastic Gradient Descent")


# Plot Cost Function
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)

plt.plot(cost_bgd, label="Batch GD")
plt.plot(cost_sgd, label="Stochastic GD")

plt.xlabel("Epochs")
plt.ylabel("Cost")
plt.title("Cost Function Convergence")
plt.legend()
plt.grid()


# Decision Boundary
plt.subplot(1, 2, 2)

x_min, x_max = X_train[:, 1].min()-1, X_train[:, 1].max()+1
y_min, y_max = X_train[:, 2].min()-1, X_train[:, 2].max()+1

xx, yy = np.meshgrid(
    np.linspace(x_min, x_max, 200),
    np.linspace(y_min, y_max, 200)
)

grid = np.c_[np.ones(xx.ravel().shape[0]),
             xx.ravel(), yy.ravel()]

Z = sigmoid(grid @ w_bgd).reshape(xx.shape)

plt.contourf(xx, yy, Z, levels=[0, 0.5, 1],
             alpha=0.3, cmap="coolwarm")

plt.contour(xx, yy, Z, levels=[0.5], colors="black")

plt.scatter(X_train[:, 1], X_train[:, 2],
            c=y_train, cmap="coolwarm", edgecolors="k")

plt.xlabel("Feature 1 (Standardized)")
plt.ylabel("Feature 2 (Standardized)")
plt.title("Logistic Regression Decision Boundary")

plt.tight_layout()
plt.show()
