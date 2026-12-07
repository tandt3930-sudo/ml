'''Q7. k-Nearest Neighbors (k-NN)
(a) Classification of Iris Dataset
Algorithm:
1. Start.
2. Import the required libraries.
3. Load the Iris dataset.
4. Split the dataset into training and testing sets.
5. Select the value of k.
6. Calculate the distance between test and training samples using Euclidean distance:
\[
d=\sqrt{\sum_{j=1}^{n}(x_j-y_j)^2}
\]

7. Select the k nearest neighbors.
8. Assign the class using majority voting:
\[
\hat C=Mode(C_1,C_2,\ldots,C_k)
\]

9. Compare predicted classes with actual classes.
10. Display correctly and incorrectly classified instances.
11. Calculate accuracy, precision, recall and F1-score.
12. Stop.'''
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score
from sklearn.metrics import recall_score, f1_score, confusion_matrix

# Load Iris Dataset
iris = load_iris()
X = iris.data
y = iris.target

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Feature Scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Create KNN Model
knn = KNeighborsClassifier(n_neighbors=5)

# Train Model
knn.fit(X_train, y_train)

# Predict
y_pred = knn.predict(X_test)

# Display Correct and Incorrect Predictions
print("Correctly Classified Instances:")
print(np.sum(y_test == y_pred))

print("\nIncorrectly Classified Instances:")
print(np.sum(y_test != y_pred))

print("\nTotal Test Instances:", len(y_test))

# Performance Metrics
print("\nAccuracy:", accuracy_score(y_test, y_pred))

print("Precision:", precision_score(
    y_test, y_pred, average='macro'
))

print("Recall:", recall_score(
    y_test, y_pred, average='macro'
))

print("F1 Score:", f1_score(
    y_test, y_pred, average='macro'
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Display Individual Predictions
print("\nActual vs Predicted:")
for i in range(len(y_test)):
    status = "Correct" if y_test[i] == y_pred[i] else "Incorrect"
    print("Actual:", iris.target_names[y_test[i]],
          "| Predicted:", iris.target_names[y_pred[i]],
          "|", status)
