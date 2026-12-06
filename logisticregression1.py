
import matplotlib.pyplot as plt
import math

# Dataset (Two features, Binary output)
X = [
    [1, 2], [2, 3], [3, 1], [4, 3],
    [5, 5], [6, 4], [7, 6], [8, 7],
    [2, 1], [3, 2], [6, 7], [7, 8]
]

Y = [0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1]

m = len(X)
n = 2

lr = 0.1
epochs = 100

# ==============================
# BATCH GRADIENT DESCENT
# ==============================

w1 = [0, 0]
b1 = 0

bgd_cost = []

for epoch in range(epochs):

    dw = [0, 0]
    db = 0
    cost = 0

    for i in range(m):

        z = w1[0] * X[i][0] + w1[1] * X[i][1] + b1
        y_pred = 1 / (1 + math.exp(-z))

        error = y_pred - Y[i]

        dw[0] += error * X[i][0]
        dw[1] += error * X[i][1]
        db += error

        cost += -(Y[i] * math.log(y_pred + 1e-10)
                  + (1 - Y[i]) * math.log(1 - y_pred + 1e-10))

    w1[0] -= lr * dw[0] / m
    w1[1] -= lr * dw[1] / m
    b1 -= lr * db / m

    bgd_cost.append(cost / m)


# ==============================
# STOCHASTIC GRADIENT DESCENT
# ==============================

w2 = [0, 0]
b2 = 0

sgd_cost = []

for epoch in range(epochs):

    for i in range(m):

        z = w2[0] * X[i][0] + w2[1] * X[i][1] + b2
        y_pred = 1 / (1 + math.exp(-z))

        error = y_pred - Y[i]

        w2[0] -= lr * error * X[i][0]
        w2[1] -= lr * error * X[i][1]
        b2 -= lr * error

    cost = 0

    for i in range(m):

        z = w2[0] * X[i][0] + w2[1] * X[i][1] + b2
        y_pred = 1 / (1 + math.exp(-z))

        cost += -(Y[i] * math.log(y_pred + 1e-10)
                  + (1 - Y[i]) * math.log(1 - y_pred + 1e-10))

    sgd_cost.append(cost / m)


# ==============================
# EVALUATION - BATCH GD
# ==============================

tp = 0
tn = 0
fp = 0
fn = 0

for i in range(m):

    z = w1[0] * X[i][0] + w1[1] * X[i][1] + b1
    p = 1 / (1 + math.exp(-z))

    pred = 1 if p >= 0.5 else 0

    if pred == 1 and Y[i] == 1:
        tp += 1
    elif pred == 0 and Y[i] == 0:
        tn += 1
    elif pred == 1 and Y[i] == 0:
        fp += 1
    else:
        fn += 1

accuracy = (tp + tn) / m
precision = tp / (tp + fp + 1e-10)
recall = tp / (tp + fn + 1e-10)
f1 = 2 * precision * recall / (precision + recall + 1e-10)

print("BATCH GRADIENT DESCENT")
print("Weights:", w1)
print("Bias:", b1)
print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)


# ==============================
# EVALUATION - SGD
# ==============================

tp = 0
tn = 0
fp = 0
fn = 0

for i in range(m):

    z = w2[0] * X[i][0] + w2[1] * X[i][1] + b2
    p = 1 / (1 + math.exp(-z))

    pred = 1 if p >= 0.5 else 0

    if pred == 1 and Y[i] == 1:
        tp += 1
    elif pred == 0 and Y[i] == 0:
        tn += 1
    elif pred == 1 and Y[i] == 0:
        fp += 1
    else:
        fn += 1

accuracy = (tp + tn) / m
precision = tp / (tp + fp + 1e-10)
recall = tp / (tp + fn + 1e-10)
f1 = 2 * precision * recall / (precision + recall + 1e-10)

print("\nSTOCHASTIC GRADIENT DESCENT")
print("Weights:", w2)
print("Bias:", b2)
print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)


# ==============================
# PLOT DECISION BOUNDARY (BGD)
# ==============================

plt.figure()

for i in range(m):
    if Y[i] == 0:
        plt.scatter(X[i][0], X[i][1], color='blue')
    else:
        plt.scatter(X[i][0], X[i][1], color='red')

x_line = [0, 9]
y_line = [-(w1[0]*x + b1)/w1[1] for x in x_line]

plt.plot(x_line, y_line, color='green', label='Decision Boundary')

plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.title("Logistic Regression Decision Boundary")
plt.legend()
plt.show()


# ==============================
# COST FUNCTION CONVERGENCE
# ==============================

plt.plot(bgd_cost, label="Batch GD")
plt.plot(sgd_cost, label="Stochastic GD")

plt.xlabel("Epochs")
plt.ylabel("Log Loss")
plt.title("Cost Function Convergence")
plt.legend()
plt.show()
