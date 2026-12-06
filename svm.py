
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score
from sklearn.metrics import recall_score, f1_score, confusion_matrix

# Load Dataset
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

# Create SVM Model
model = SVC(kernel='linear', C=1.0)

# Train Model
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Evaluation
print("SVM Classification Results")

print("Accuracy:", accuracy_score(y_test, y_pred))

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


# Effect of C on Performance
C_values = [0.01, 0.1, 1, 10, 100]

accuracies = []

for c in C_values:

    svm = SVC(kernel='linear', C=c)

    svm.fit(X_train, y_train)

    prediction = svm.predict(X_test)

    acc = accuracy_score(y_test, prediction)

    accuracies.append(acc)

    print("C =", c, "Accuracy =", acc)


# Find Optimal C
best_index = np.argmax(accuracies)

print("\nOptimal C:", C_values[best_index])
print("Best Accuracy:", accuracies[best_index])


# Plot Results
plt.plot(C_values, accuracies, marker='o')

plt.xscale('log')
plt.xlabel("Hyperparameter C")
plt.ylabel("Accuracy")
plt.title("Effect of C on SVM Classification")

plt.grid()
plt.show()
