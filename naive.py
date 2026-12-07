'''Q8. Naïve Bayes Classifier using CSV Dataset
Algorithm:
1. Start.
2. Import the required libraries.
3. Load the training dataset from a CSV file.
4. Separate input features and target labels.
5. Split the dataset into training and testing sets.
6. Calculate prior probability:
\[
P(C)=\frac{\text{Number of samples in class C}}{\text{Total samples}}
\]

7. Calculate likelihood probability of each feature.
8. Apply Bayes' theorem:
\[
P(C|X)=\frac{P(X|C)P(C)}{P(X)}
\]

9. Calculate posterior probability for each class.
10. Predict the class with the highest posterior probability:
\[
\hat C=\arg\max_C P(X|C)P(C)
\]

11. Calculate accuracy, precision, recall and F1-score.
12. Display the evaluation results.
13. Stop.'''
import pandas as pd

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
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

# Create Naive Bayes Classifier
model = GaussianNB()

# Train Model
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Calculate Performance Metrics
print("Accuracy:", accuracy_score(y_test, y_pred))

print("Precision:", precision_score(
    y_test, y_pred, average="macro"
))

print("Recall:", recall_score(
    y_test, y_pred, average="macro"
))

print("F1 Score:", f1_score(
    y_test, y_pred, average="macro"
))

# Confusion Matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Actual vs Predicted
print("\nActual vs Predicted:")

for actual, predicted in zip(y_test, y_pred):
    print("Actual:", iris.target_names[actual],
          "| Predicted:", iris.target_names[predicted])