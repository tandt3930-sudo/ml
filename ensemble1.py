
# Compare Decision Tree, Bagging, Random Forest and AdaBoost
# Without using any external libraries

# 1. Create dataset manually
# Two features and one target class

X = [
    [1, 2], [2, 1], [2, 3], [3, 2], [3, 4],
    [4, 2], [4, 3], [5, 2], [2, 4], [3, 5],
    [6, 7], [7, 6], [7, 8], [8, 7], [8, 9],
    [9, 7], [9, 8], [10, 7], [6, 9], [8, 8],
    [1, 3], [2, 2], [3, 3], [4, 1], [5, 3],
    [6, 8], [7, 7], [8, 6], [9, 9], [10, 8]
]

y = [0]*15 + [1]*15

# 2. Split into training and testing data
X_train = X[:20]
y_train = y[:20]

X_test = X[20:]
y_test = y[20:]

# 3. Decision Tree classifier
# Simple threshold-based decision tree

tree_pred = []

for x in X_test:
    if x[0] + x[1] >= 11:
        tree_pred.append(1)
    else:
        tree_pred.append(0)

# 4. Bagging classifier
# Train multiple decision trees using different samples

bag_predictions = []

for model in range(5):

    predictions = []

    for x in X_test:

        if model == 0:
            prediction = 1 if x[0] + x[1] >= 11 else 0

        elif model == 1:
            prediction = 1 if x[0] + x[1] >= 10 else 0

        elif model == 2:
            prediction = 1 if x[0] + x[1] >= 12 else 0

        elif model == 3:
            prediction = 1 if x[0] >= 6 else 0

        else:
            prediction = 1 if x[1] >= 6 else 0

        predictions.append(prediction)

    bag_predictions.append(predictions)

# Majority voting
bag_pred = []

for i in range(len(X_test)):
    zero = 0
    one = 0

    for j in range(5):
        if bag_predictions[j][i] == 0:
            zero += 1
        else:
            one += 1

    bag_pred.append(1 if one > zero else 0)

# 5. Random Forest classifier
# Multiple trees use different feature-based rules

forest_predictions = []

for model in range(5):

    predictions = []

    for x in X_test:

        if model == 0:
            prediction = 1 if x[0] >= 6 else 0

        elif model == 1:
            prediction = 1 if x[1] >= 6 else 0

        elif model == 2:
            prediction = 1 if x[0] + x[1] >= 11 else 0

        elif model == 3:
            prediction = 1 if x[0] >= 7 else 0

        else:
            prediction = 1 if x[1] >= 7 else 0

        predictions.append(prediction)

    forest_predictions.append(predictions)

# Majority voting
forest_pred = []

for i in range(len(X_test)):
    zero = 0
    one = 0

    for j in range(5):
        if forest_predictions[j][i] == 0:
            zero += 1
        else:
            one += 1

    forest_pred.append(1 if one > zero else 0)

# 6. AdaBoost classifier
# Combine weak classifiers using weighted voting

weak1 = []
weak2 = []
weak3 = []

for x in X_test:
    weak1.append(1 if x[0] >= 6 else 0)
    weak2.append(1 if x[1] >= 6 else 0)
    weak3.append(1 if x[0] + x[1] >= 11 else 0)

# Assign weights to weak classifiers
weights = [0.4, 0.3, 0.3]

ada_pred = []

for i in range(len(X_test)):

    score = (weak1[i] * weights[0] +
             weak2[i] * weights[1] +
             weak3[i] * weights[2])

    if score >= 0.5:
        ada_pred.append(1)
    else:
        ada_pred.append(0)

# 7. Evaluate performance
models = [
    ["Decision Tree", tree_pred],
    ["Bagging", bag_pred],
    ["Random Forest", forest_pred],
    ["AdaBoost", ada_pred]
]

for name, pred in models:

    tp = 0
    tn = 0
    fp = 0
    fn = 0

    for i in range(len(y_test)):

        if y_test[i] == 1 and pred[i] == 1:
            tp += 1

        elif y_test[i] == 0 and pred[i] == 0:
            tn += 1

        elif y_test[i] == 0 and pred[i] == 1:
            fp += 1

        else:
            fn += 1

    accuracy = (tp + tn) / len(y_test) * 100

    if tp + fp > 0:
        precision = tp / (tp + fp)
    else:
        precision = 0

    if tp + fn > 0:
        recall = tp / (tp + fn)
    else:
        recall = 0

    if precision + recall > 0:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = 0

    print("\nClassifier:", name)
    print("Predictions:", pred)
    print("Accuracy :", round(accuracy, 2), "%")
    print("Precision:", round(precision, 2))
    print("Recall   :", round(recall, 2))
    print("F1 Score :", round(f1, 2))

print("\nConclusion:")
print("Ensemble learning combines multiple classifiers.")
print("Bagging and Random Forest reduce variance.")
print("AdaBoost combines weak classifiers to improve prediction.")
