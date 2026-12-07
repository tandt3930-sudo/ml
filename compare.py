
# Q10: Comparison of Logistic Regression, SVM, KNN
# and Decision Tree using Decision Boundaries
#
# ALGORITHM:
# 1. Load the Iris binary dataset.
# 2. Select petal_length and petal_width as two features.
# 3. Separate input features X and target y.
# 4. Split the dataset into training and testing sets.
# 5. Standardize the input features.
# 6. Create four classifiers:
#       a. Logistic Regression
#       b. Support Vector Machine
#       c. K-Nearest Neighbors
#       d. Decision Tree
# 7. Train each classifier using training data.
# 8. Predict the test data.
# 9. Calculate accuracy for each classifier.
# 10. Create a mesh grid for plotting decision boundaries.
# 11. Predict the class of every point in the mesh grid.
# 12. Plot the decision boundaries and compare accuracy.

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import accuracy_score

# Load dataset
data = pd.read_csv("iris_binary_dataset.csv")

# Select two features
X = data[["petal_length", "petal_width"]]
y = data["species"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Standardize features
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Create classifiers
models = {
    "Logistic Regression": LogisticRegression(),
    "SVM": SVC(kernel="rbf", C=1.0),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "Decision Tree": DecisionTreeClassifier(random_state=42)
}

# -----------------------------------
# Train and evaluate all classifiers
# -----------------------------------

print("CLASSIFIER PERFORMANCE COMPARISON")
print("----------------------------------")

accuracies = []

for name, model in models.items():

    # Train model
    model.fit(X_train, y_train)

    # Predict test data
    y_pred = model.predict(X_test)

    # Calculate accuracy
    accuracy = accuracy_score(y_test, y_pred)

    accuracies.append(accuracy)

    print(name, "Accuracy:", accuracy)

# -----------------------------------
# Create mesh grid for decision boundary
# -----------------------------------

x_min = X_train[:, 0].min() - 1
x_max = X_train[:, 0].max() + 1

y_min = X_train[:, 1].min() - 1
y_max = X_train[:, 1].max() + 1

xx, yy = np.meshgrid(
    np.arange(x_min, x_max, 0.02),
    np.arange(y_min, y_max, 0.02)
)

grid = np.c_[xx.ravel(), yy.ravel()]

# -----------------------------------
# Plot decision boundaries
# -----------------------------------

plt.figure(figsize=(12, 10))

for i, (name, model) in enumerate(models.items()):

    # Predict classes for mesh grid
    Z = model.predict(grid)

    # Convert class names into numbers
    Z = pd.Series(Z).map({
        "versicolor": 0,
        "virginica": 1
    }).values

    Z = Z.reshape(xx.shape)

    plt.subplot(2, 2, i + 1)

    # Plot decision boundary
    plt.contourf(xx, yy, Z, alpha=0.3, cmap="coolwarm")

    # Plot training points
    y_train_numeric = y_train.map({
        "versicolor": 0,
        "virginica": 1
    })

    plt.scatter(
        X_train[:, 0],
        X_train[:, 1],
        c=y_train_numeric,
        cmap="coolwarm",
        edgecolors="black"
    )

    plt.xlabel("Petal Length (Scaled)")
    plt.ylabel("Petal Width (Scaled)")
    plt.title(name)

plt.tight_layout()
plt.show()

# -----------------------------------
# Compare accuracy using bar graph
# -----------------------------------

plt.figure(figsize=(8, 5))

plt.bar(models.keys(), accuracies)

plt.xlabel("Classification Algorithms")
plt.ylabel("Accuracy")
plt.title("Comparison of Classifier Accuracy")

plt.xticks(rotation=15)
plt.ylim(0, 1.1)
plt.show()

