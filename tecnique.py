
# Q11: Comparison of Decision Tree, Bagging,
# Random Forest and AdaBoost Classifiers
#
# ALGORITHM:
# 1. Load the Iris binary classification dataset.
# 2. Separate input features X and target y.
# 3. Split the dataset into training and testing sets.
# 4. Standardize the input features.
# 5. Create four classification models:
#       a. Decision Tree
#       b. Bagging Classifier
#       c. Random Forest
#       d. AdaBoost
# 6. Train all models using training data.
# 7. Predict the classes using testing data.
# 8. Calculate accuracy, precision, recall and F1-score.
# 9. Compare the performance of all four models.
# 10. Display the comparison using a bar graph.

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import AdaBoostClassifier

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

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Create classification models
models = {
    "Decision Tree": DecisionTreeClassifier(random_state=42),

    "Bagging": BaggingClassifier(
        estimator=DecisionTreeClassifier(),
        n_estimators=50,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=50,
        random_state=42
    ),

    "AdaBoost": AdaBoostClassifier(
        n_estimators=50,
        random_state=42
    )
}

# Lists to store results
accuracy_values = []
precision_values = []
recall_values = []
f1_values = []

print("ENSEMBLE LEARNING COMPARISON")
print("----------------------------")

# Train and evaluate each model
for name, model in models.items():

    # Train model
    model.fit(X_train, y_train)

    # Predict test data
    y_pred = model.predict(X_test)

    # Calculate performance metrics
    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test, y_pred,
        pos_label="virginica",
        zero_division=0
    )

    recall = recall_score(
        y_test, y_pred,
        pos_label="virginica",
        zero_division=0
    )

    f1 = f1_score(
        y_test, y_pred,
        pos_label="virginica",
        zero_division=0
    )

    # Store results
    accuracy_values.append(accuracy)
    precision_values.append(precision)
    recall_values.append(recall)
    f1_values.append(f1)

    # Display results
    print("\n", name)
    print("Accuracy:", accuracy)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1 Score:", f1)

# ------------------------------------
# Compare models using a bar graph
# ------------------------------------

results = pd.DataFrame({
    "Accuracy": accuracy_values,
    "Precision": precision_values,
    "Recall": recall_values,
    "F1 Score": f1_values
}, index=models.keys())

print("\nFINAL COMPARISON")
print(results)

results.plot(kind="bar", figsize=(10, 6))

plt.title("Comparison of Classification Algorithms")
plt.xlabel("Algorithms")
plt.ylabel("Performance Score")
plt.ylim(0, 1.1)
plt.xticks(rotation=15)
plt.legend()
plt.grid(axis="y")
plt.tight_layout()
plt.show()

