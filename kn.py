
# Q7: K-Nearest Neighbors (KNN) Classification
#
# ALGORITHM:
# 1. Load the Iris binary classification dataset.
# 2. Separate input features (X) and target (y).
# 3. Split the dataset into 80% training and 20% testing.
# 4. Standardize the features using StandardScaler.
# 5. Create a KNN classifier with a selected value of k.
# 6. Calculate the distance between the test point and training points.
# 7. Select the k nearest neighbors.
# 8. Assign the majority class among those neighbors.
# 9. Calculate accuracy, precision, recall and F1-score.
# 10. Repeat for different k values and different numbers of features.

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score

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
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ------------------------------------------------
# PART (a): Implement KNN and classify instances
# ------------------------------------------------

k = 5

model = KNeighborsClassifier(n_neighbors=k)
model.fit(X_train_scaled, y_train)

y_pred = model.predict(X_test_scaled)

print("PART (a): KNN CLASSIFICATION")
print("--------------------------------")

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(
    y_test, y_pred, pos_label="virginica", zero_division=0
))
print("Recall:", recall_score(
    y_test, y_pred, pos_label="virginica", zero_division=0
))
print("F1 Score:", f1_score(
    y_test, y_pred, pos_label="virginica", zero_division=0
))

# Display correctly and incorrectly classified instances
print("\nCorrectly Classified Instances:")

for i in range(len(y_test)):
    if y_test.iloc[i] == y_pred[i]:
        print("Actual:", y_test.iloc[i],
              "Predicted:", y_pred[i])

print("\nIncorrectly Classified Instances:")

for i in range(len(y_test)):
    if y_test.iloc[i] != y_pred[i]:
        print("Actual:", y_test.iloc[i],
              "Predicted:", y_pred[i])

# ------------------------------------------------
# PART (b): Find the best value of k
# ------------------------------------------------

print("\nPART (b): FINDING BEST VALUE OF K")
print("--------------------------------")

k_values = [1, 3, 5, 7, 9, 11, 13, 15]
accuracies = []

for k in k_values:

    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train_scaled, y_train)

    prediction = model.predict(X_test_scaled)

    accuracy = accuracy_score(y_test, prediction)
    accuracies.append(accuracy)

    print("K =", k, "Accuracy =", accuracy)

# Find best k
best_index = accuracies.index(max(accuracies))
best_k = k_values[best_index]

print("\nBest value of K:", best_k)
print("Best Accuracy:", accuracies[best_index])

# Plot accuracy for different k values
plt.plot(k_values, accuracies, marker="o")
plt.xlabel("Value of K")
plt.ylabel("Accuracy")
plt.title("Accuracy for Different K Values")
plt.grid()
plt.show()

# ------------------------------------------------
# PART (c): Effect of number of features on accuracy
# ------------------------------------------------

print("\nPART (c): EFFECT OF NUMBER OF FEATURES")
print("--------------------------------")

feature_counts = [1, 2, 3, 4]
feature_accuracies = []

for n in feature_counts:

    # Select first n features
    X_new = X.iloc[:, :n]

    # Split dataset
    X_train_new, X_test_new, y_train_new, y_test_new = (
        train_test_split(
            X_new, y, test_size=0.2,
            random_state=42, stratify=y
        )
    )

    # Standardize data
    scaler_new = StandardScaler()
    X_train_new = scaler_new.fit_transform(X_train_new)
    X_test_new = scaler_new.transform(X_test_new)

    # Train KNN using best k from part (b)
    model = KNeighborsClassifier(n_neighbors=best_k)
    model.fit(X_train_new, y_train_new)

    prediction = model.predict(X_test_new)

    accuracy = accuracy_score(y_test_new, prediction)
    feature_accuracies.append(accuracy)

    print("Number of Features:", n,
          "Accuracy:", accuracy)

# Plot feature count versus accuracy
plt.plot(feature_counts, feature_accuracies, marker="o")
plt.xlabel("Number of Features")
plt.ylabel("Accuracy")
plt.title("Effect of Number of Features on KNN Accuracy")
plt.xticks(feature_counts)
plt.grid()
plt.show()
