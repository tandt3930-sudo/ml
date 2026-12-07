
# Q9: Support Vector Machine (SVM) Classification
#
# ALGORITHM:
# 1. Load the Iris binary classification dataset.
# 2. Separate input features X and target y.
# 3. Split the dataset into training and testing sets.
# 4. Standardize the input features.
# 5. Create an SVM classifier using the RBF kernel.
# 6. Train the SVM model using training data.
# 7. Predict the classes of test data.
# 8. Calculate accuracy, precision, recall and F1-score.
# 9. Repeat the process for different values of C.
# 10. Compare the accuracy for different C values.

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from sklearn.metrics import confusion_matrix

# Load dataset
data = pd.read_csv("iris_binary_dataset.csv")

# Separate features and target
X = data.drop("species", axis=1)
y = data["species"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Standardize features
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# --------------------------------------
# PART (a): Implement SVM Classification
# --------------------------------------

model = SVC(kernel="rbf", C=1.0)

# Train model
model.fit(X_train, y_train)

# Predict test data
y_pred = model.predict(X_test)

print("SVM CLASSIFICATION")
print("------------------")

print("Accuracy:",
      accuracy_score(y_test, y_pred))

print("Precision:",
      precision_score(
          y_test, y_pred,
          pos_label="virginica",
          zero_division=0
      ))

print("Recall:",
      recall_score(
          y_test, y_pred,
          pos_label="virginica",
          zero_division=0
      ))

print("F1 Score:",
      f1_score(
          y_test, y_pred,
          pos_label="virginica",
          zero_division=0
      ))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# --------------------------------------
# PART (b): Tune the value of C
# --------------------------------------

print("\nCOMPARISON OF DIFFERENT C VALUES")
print("--------------------------------")

c_values = [0.01, 0.1, 1, 10, 100]
accuracies = []

for c in c_values:

    model = SVC(kernel="rbf", C=c)

    # Train model
    model.fit(X_train, y_train)

    # Predict test data
    prediction = model.predict(X_test)

    # Calculate accuracy
    accuracy = accuracy_score(y_test, prediction)

    accuracies.append(accuracy)

    print("C =", c, "Accuracy =", accuracy)

# Find best C value
best_index = accuracies.index(max(accuracies))
best_c = c_values[best_index]

print("\nBest C value:", best_c)
print("Best Accuracy:", accuracies[best_index])

# Plot comparison
plt.plot(c_values, accuracies, marker="o")
plt.xscale("log")
plt.xlabel("C Value")
plt.ylabel("Accuracy")
plt.title("SVM Accuracy for Different C Values")
plt.grid()
plt.show()
