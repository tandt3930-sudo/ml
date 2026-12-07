'''Comparison of Decision Boundaries of Different Classifiers
Algorithm:
1. Start.
2. Import the required libraries.
3. Generate or load a suitable two-dimensional dataset.
4. Split the dataset into training and testing sets.
5. Initialize four classifiers:
   - Logistic Regression
   - Support Vector Machine
   - k-Nearest Neighbors
   - Decision Tree
6. Train all classifiers using the training dataset.
7. Predict the classes using the testing dataset.
8. Calculate accuracy:
\[
Accuracy=\frac{TP+TN}{TP+TN+FP+FN}\times100
\]

9. Plot the decision boundaries of all four classifiers.
10. Compare their classification performance.
11. Display the results.
12. Stop.
Important formulas:

Logistic Regression:
\[
P(y=1|X)=\frac{1}{1+e^{-(wX+b)}}
\]

SVM:
\[
w^TX+b=0
\]

k-NN:
\[
d=\sqrt{\sum_{j=1}^{n}(x_j-y_j)^2}
\]

Decision Tree (Gini Impurity):
\[
Gini=1-\sum_{i=1}^{k}p_i^2
\]'''
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import accuracy_score, precision_score
from sklearn.metrics import recall_score, f1_score

# Generate 2D Dataset
X, y = make_moons(n_samples=300, noise=0.25, random_state=42)

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Feature Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Define Classifiers
models = {
    "Logistic Regression": LogisticRegression(),
    "SVM": SVC(kernel="rbf", C=1.0),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "Decision Tree": DecisionTreeClassifier(
        max_depth=5, random_state=42
    )
}

# Create Mesh Grid for Decision Boundary
x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5

xx, yy = np.meshgrid(
    np.linspace(x_min, x_max, 300),
    np.linspace(y_min, y_max, 300)
)

# Plot Dataset and Decision Boundaries
plt.figure(figsize=(12, 10))

for i, (name, model) in enumerate(models.items()):

    # Use scaled data for all models
    model.fit(X_train_scaled, y_train)

    # Predict
    y_pred = model.predict(X_test_scaled)

    # Calculate Metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print("\n", name)
    print("Accuracy:", accuracy)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1 Score:", f1)

    # Prepare Grid
    grid = scaler.transform(np.c_[xx.ravel(), yy.ravel()])

    Z = model.predict(grid)
    Z = Z.reshape(xx.shape)

    # Plot Decision Boundary
    plt.subplot(2, 2, i + 1)

    plt.contourf(xx, yy, Z, alpha=0.3, cmap="coolwarm")

    plt.scatter(
        X_train[:, 0], X_train[:, 1],
        c=y_train, cmap="coolwarm",
        edgecolors="black"
    )

    plt.title(name)
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")

    plt.tight_layout()

plt.show()
