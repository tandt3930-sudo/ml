
import matplotlib.pyplot as plt

# =================================
# DATASET
# =================================

# Features: Sepal Length, Sepal Width,
# Petal Length, Petal Width

data = [
    [5.1,3.5,1.4,0.2,0],
    [4.9,3.0,1.4,0.2,0],
    [4.7,3.2,1.3,0.2,0],
    [5.0,3.6,1.4,0.2,0],
    [5.4,3.9,1.7,0.4,0],
    [4.6,3.4,1.4,0.3,0],
    [5.0,3.4,1.5,0.2,0],
    [5.2,3.5,1.5,0.2,0],
    [6.4,3.2,4.5,1.5,1],
    [6.9,3.1,4.9,1.5,1],
    [5.5,2.3,4.0,1.3,1],
    [6.5,2.8,4.6,1.5,1],
    [5.7,2.8,4.5,1.3,1],
    [6.3,3.3,4.7,1.6,1],
    [6.0,2.9,4.5,1.5,1],
    [5.8,2.7,4.1,1.0,1],
    [6.5,3.0,5.8,2.2,2],
    [7.3,2.9,6.3,1.8,2],
    [6.7,3.1,5.6,2.4,2],
    [7.2,3.6,6.1,2.5,2],
    [6.8,3.0,5.5,2.1,2],
    [6.4,3.1,5.5,1.8,2],
    [7.0,3.2,5.9,2.3,2],
    [6.9,3.1,5.4,2.1,2]
]

# Split dataset
train = []
test = []

for i in range(len(data)):
    if i % 4 == 0:
        test.append(data[i])
    else:
        train.append(data[i])

# Normalize features
for j in range(4):
    minimum = min(row[j] for row in train)
    maximum = max(row[j] for row in train)

    for row in train:
        row[j] = (row[j] - minimum) / (maximum - minimum)

    for row in test:
        row[j] = (row[j] - minimum) / (maximum - minimum)


# =================================
# PART A: KNN CLASSIFICATION
# =================================

k = 3
correct = 0
incorrect = 0

predictions = []

for sample in test:

    distances = []

    for tr in train:

        distance = 0

        for j in range(4):
            distance += (sample[j] - tr[j]) ** 2

        distance = distance ** 0.5

        distances.append([distance, tr[4]])

    # Sort distances
    for i in range(len(distances)):
        for j in range(i + 1, len(distances)):
            if distances[i][0] > distances[j][0]:
                distances[i], distances[j] = distances[j], distances[i]

    # Majority voting
    votes = [0, 0, 0]

    for i in range(k):
        votes[int(distances[i][1])] += 1

    prediction = votes.index(max(votes))
    predictions.append(prediction)

    if prediction == sample[4]:
        correct += 1
        print("Correct:", prediction, "Actual:", sample[4])
    else:
        incorrect += 1
        print("Incorrect:", prediction, "Actual:", sample[4])

# Performance metrics
accuracy = correct / len(test)

precision_sum = 0
recall_sum = 0
f1_sum = 0

for c in range(3):

    tp = fp = fn = 0

    for i in range(len(test)):

        actual = int(test[i][4])
        predicted = predictions[i]

        if actual == c and predicted == c:
            tp += 1
        elif actual != c and predicted == c:
            fp += 1
        elif actual == c and predicted != c:
            fn += 1

    precision = tp / (tp + fp + 0.000001)
    recall = tp / (tp + fn + 0.000001)
    f1 = 2 * precision * recall / (precision + recall + 0.000001)

    precision_sum += precision
    recall_sum += recall
    f1_sum += f1

print("\nCLASSIFICATION RESULTS")
print("Correct:", correct)
print("Incorrect:", incorrect)
print("Accuracy:", accuracy)
print("Precision:", precision_sum / 3)
print("Recall:", recall_sum / 3)
print("F1 Score:", f1_sum / 3)


# =================================
# PART B: EFFECT OF K
# =================================

k_values = [1, 3, 5, 7, 9]
accuracies = []

for k in k_values:

    correct = 0

    for sample in test:

        distances = []

        for tr in train:

            distance = 0

            for j in range(4):
                distance += (sample[j] - tr[j]) ** 2

            distances.append([distance ** 0.5, tr[4]])

        # Sorting
        for i in range(len(distances)):
            for j in range(i + 1, len(distances)):
                if distances[i][0] > distances[j][0]:
                    distances[i], distances[j] = distances[j], distances[i]

        votes = [0, 0, 0]

        for i in range(k):
            votes[int(distances[i][1])] += 1

        prediction = votes.index(max(votes))

        if prediction == sample[4]:
            correct += 1

    accuracy = correct / len(test)
    accuracies.append(accuracy)

    print("K =", k, "Accuracy =", accuracy)

best = accuracies.index(max(accuracies))

print("Optimal K =", k_values[best])
print("Best Accuracy =", accuracies[best])

plt.plot(k_values, accuracies, marker='o')
plt.xlabel("K Value")
plt.ylabel("Accuracy")
plt.title("Effect of K on KNN")
plt.show()


# =================================
# PART C: EFFECT OF FEATURES
# =================================

feature_counts = [1, 2, 3, 4]
feature_accuracy = []

for features in feature_counts:

    correct = 0

    for sample in test:

        distances = []

        for tr in train:

            distance = 0

            for j in range(features):
                distance += (sample[j] - tr[j]) ** 2

            distances.append([distance ** 0.5, tr[4]])

        # Sort distances
        for i in range(len(distances)):
            for j in range(i + 1, len(distances)):
                if distances[i][0] > distances[j][0]:
                    distances[i], distances[j] = distances[j], distances[i]

        votes = [0, 0, 0]

        for i in range(5):
            votes[int(distances[i][1])] += 1

        prediction = votes.index(max(votes))

        if prediction == sample[4]:
            correct += 1

    accuracy = correct / len(test)
    feature_accuracy.append(accuracy)

    print("Features =", features, "Accuracy =", accuracy)

plt.plot(feature_counts, feature_accuracy, marker='o')
plt.xlabel("Number of Features")
plt.ylabel("Accuracy")
plt.title("Effect of Features on KNN")
plt.show()
