
# Compare Logistic Regression, SVM, KNN and Decision Tree
# Without using any external libraries

# 1. Manually created dataset (2 features)
X = [
    [1, 2], [2, 3], [2, 1], [3, 2], [3, 4],
    [4, 3], [4, 1], [5, 2], [2, 4], [3, 5],
    [6, 7], [7, 8], [8, 6], [9, 7], [7, 6],
    [8, 9], [9, 8], [6, 9], [10, 7], [8, 8],
    [1, 3], [2, 2], [3, 3], [4, 2], [5, 3],
    [6, 8], [7, 7], [8, 7], [9, 9], [10, 8]
]

y = [0]*15 + [1]*15

# 2. Split data into training and testing
X_train = X[:24]
y_train = y[:24]

X_test = X[24:]
y_test = y[24:]

# 3. Logistic Regression using gradient descent
w1 = 0
w2 = 0
b = 0
lr = 0.01

for epoch in range(1000):
    dw1 = 0
    dw2 = 0
    db = 0

    for i in range(len(X_train)):
        z = w1*X_train[i][0] + w2*X_train[i][1] + b

        if z > 100:
            p = 1
        elif z < -100:
            p = 0
        else:
            p = 1 / (1 + 2.71828**(-z))

        error = p - y_train[i]

        dw1 += error * X_train[i][0]
        dw2 += error * X_train[i][1]
        db += error

    w1 -= lr * dw1 / len(X_train)
    w2 -= lr * dw2 / len(X_train)
    b -= lr * db / len(X_train)

log_pred = []

for i in range(len(X_test)):
    z = w1*X_test[i][0] + w2*X_test[i][1] + b

    if z >= 0:
        log_pred.append(1)
    else:
        log_pred.append(0)

# 4. SVM using simplified linear hinge-loss updates
sw1 = 0
sw2 = 0
sb = 0
lr = 0.001
C = 1

for epoch in range(1000):
    for i in range(len(X_train)):
        target = 2*y_train[i] - 1
        z = sw1*X_train[i][0] + sw2*X_train[i][1] + sb

        if target*z < 1:
            sw1 += lr*(C*target*X_train[i][0] - sw1)
            sw2 += lr*(C*target*X_train[i][1] - sw2)
            sb += lr*C*target
        else:
            sw1 -= lr*sw1
            sw2 -= lr*sw2

svm_pred = []

for i in range(len(X_test)):
    z = sw1*X_test[i][0] + sw2*X_test[i][1] + sb
    if z >= 0:
        svm_pred.append(1)
    else:
        svm_pred.append(0)

# 5. KNN classifier
knn_pred = []

for test in X_test:
    distances = []

    for i in range(len(X_train)):
        distance = ((test[0]-X_train[i][0])**2 +
                    (test[1]-X_train[i][1])**2)**0.5

        distances.append([distance, y_train[i]])

    distances.sort()

    zero = 0
    one = 0

    for i in range(3):
        if distances[i][1] == 0:
            zero += 1
        else:
            one += 1

    if one > zero:
        knn_pred.append(1)
    else:
        knn_pred.append(0)

# 6. Decision Tree using simple threshold rules
tree_pred = []

for test in X_test:
    if test[0] + test[1] >= 11:
        tree_pred.append(1)
    else:
        tree_pred.append(0)

# 7. Calculate performance metrics
predictions = [
    ["Logistic Regression", log_pred],
    ["SVM", svm_pred],
    ["KNN", knn_pred],
    ["Decision Tree", tree_pred]
]

for name, pred in predictions:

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

    total = len(y_test)

    accuracy = (tp + tn) / total * 100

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

    print("\n", name)
    print("Accuracy :", round(accuracy, 2), "%")
    print("Precision:", round(precision, 2))
    print("Recall   :", round(recall, 2))
    print("F1 Score :", round(f1, 2))

    print("Predictions:", pred)

# 8. Display decision boundary as text grid
print("\nDecision Boundary Comparison")
print("0 = Class 0, 1 = Class 1")

for name, pred in predictions:
    print("\n", name)
    for row in range(1, 11):
        for col in range(1, 11):
            # Simple display of each model's predictions
            if name == "Logistic Regression":
                z = w1*col + w2*row + b
                value = 1 if z >= 0 else 0

            elif name == "SVM":
                z = sw1*col + sw2*row + sb
                value = 1 if z >= 0 else 0

            elif name == "KNN":
                distances = []
                for i in range(len(X_train)):
                    d = ((col-X_train[i][0])**2 +
                         (row-X_train[i][1])**2)**0.5
                    distances.append([d, y_train[i]])

                distances.sort()
                zero = 0
                one = 0
                for i in range(3):
                    if distances[i][1] == 0:
                        zero += 1
                    else:
                        one += 1
                value = 1 if one > zero else 0

            else:
                value = 1 if col + row >= 11 else 0

            print(value, end=" ")
        print()
