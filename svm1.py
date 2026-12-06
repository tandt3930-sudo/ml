
import matplotlib.pyplot as plt
import math

# Dataset: Study Hours, Attendance, Result
data = [
    [1, 40, 0],
    [2, 45, 0],
    [2, 50, 0],
    [3, 55, 0],
    [3, 60, 0],
    [4, 65, 0],
    [5, 70, 1],
    [6, 75, 1],
    [7, 80, 1],
    [8, 85, 1],
    [9, 90, 1],
    [10, 95, 1]
]

# Convert labels 0 and 1 into -1 and +1
for row in data:
    if row[2] == 0:
        row[2] = -1

# Split dataset
train = data[:9]
test = data[9:]

# Normalize features
for j in range(2):

    minimum = min(row[j] for row in train)
    maximum = max(row[j] for row in train)

    for row in train:
        row[j] = (row[j] - minimum) / (maximum - minimum)

    for row in test:
        row[j] = (row[j] - minimum) / (maximum - minimum)

# Different C values
C_values = [0.01, 0.1, 1, 10, 100]
accuracies = []

best_accuracy = 0
best_C = 0

# Test different C values
for C in C_values:

    w = [0, 0]
    b = 0

    lr = 0.01
    epochs = 1000

    # Training SVM
    for epoch in range(epochs):

        for row in train:

            x1 = row[0]
            x2 = row[1]
            y = row[2]

            condition = y * (w[0]*x1 + w[1]*x2 + b)

            if condition >= 1:

                w[0] = w[0] - lr * w[0]
                w[1] = w[1] - lr * w[1]

            else:

                w[0] = w[0] - lr * (w[0] - C*y*x1)
                w[1] = w[1] - lr * (w[1] - C*y*x2)

                b = b + lr * C * y

    # Testing
    correct = 0

    tp = 0
    tn = 0
    fp = 0
    fn = 0

    for row in test:

        result = w[0]*row[0] + w[1]*row[1] + b

        if result >= 0:
            prediction = 1
        else:
            prediction = -1

        if prediction == row[2]:
            correct += 1

        if prediction == 1 and row[2] == 1:
            tp += 1

        elif prediction == -1 and row[2] == -1:
            tn += 1

        elif prediction == 1 and row[2] == -1:
            fp += 1

        else:
            fn += 1

    # Performance metrics
    accuracy = correct / len(test)

    precision = tp / (tp + fp + 0.000001)
    recall = tp / (tp + fn + 0.000001)

    f1 = 2 * precision * recall / (
        precision + recall + 0.000001
    )

    accuracies.append(accuracy)

    print("\nC =", C)
    print("Accuracy:", accuracy)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1 Score:", f1)

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_C = C

print("\nOPTIMAL HYPERPARAMETER")
print("Best C:", best_C)
print("Best Accuracy:", best_accuracy)

# Plot C vs Accuracy
plt.plot(C_values, accuracies, marker='o')

plt.xscale("log")
plt.xlabel("C Value")
plt.ylabel("Accuracy")
plt.title("Effect of C on SVM Performance")
plt.grid()
plt.show()
