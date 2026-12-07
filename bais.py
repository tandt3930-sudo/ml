
# Q8: Naive Bayes Classification
#
# ALGORITHM:
# 1. Load the Iris dataset from CSV.
# 2. Separate input features X and target y.
# 3. Split the dataset into training and testing sets.
# 4. Calculate the mean and variance of each feature
#    for every class using training data.
# 5. Calculate the prior probability of each class.
# 6. For every test instance, calculate the Gaussian
#    probability for each feature and class.
# 7. Multiply the probabilities with the class prior.
# 8. Predict the class having the highest probability.
# 9. Evaluate the model using performance metrics.

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report

# Load dataset
data = pd.read_csv("iris_binary_dataset.csv")

# Separate features and target
X = data.drop("species", axis=1)
y = data["species"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Create Gaussian Naive Bayes model
model = GaussianNB()

# Train model
model.fit(X_train, y_train)

# Predict test data
y_pred = model.predict(X_test)

# Evaluate model
print("NAIVE BAYES CLASSIFICATION")
print("--------------------------")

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

# Confusion matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Classification report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Display predictions
print("\nActual vs Predicted:")

for i in range(len(y_test)):
    print("Actual:", y_test.iloc[i],
          "Predicted:", y_pred[i])
