
import csv
import math

# Create dataset directly
data = [
    ["Sunny", "Hot", "High", "Weak", "No"],
    ["Sunny", "Hot", "High", "Strong", "No"],
    ["Overcast", "Hot", "High", "Weak", "Yes"],
    ["Rain", "Mild", "High", "Weak", "Yes"],
    ["Rain", "Cool", "Normal", "Weak", "Yes"],
    ["Rain", "Cool", "Normal", "Strong", "No"],
    ["Overcast", "Cool", "Normal", "Strong", "Yes"],
    ["Sunny", "Mild", "High", "Weak", "No"],
    ["Sunny", "Cool", "Normal", "Weak", "Yes"],
    ["Rain", "Mild", "Normal", "Weak", "Yes"],
    ["Sunny", "Mild", "Normal", "Strong", "Yes"],
    ["Overcast", "Mild", "High", "Strong", "Yes"],
    ["Overcast", "Hot", "Normal", "Weak", "Yes"],
    ["Rain", "Mild", "High", "Strong", "No"]
]

# Convert data into CSV format in memory
csv_data = []
csv_data.append(["Outlook", "Temperature", "Humidity", "Wind", "Play"])

for row in data:
    csv_data.append(row)

# Split training and testing data
train = csv_data[1:11]
test = csv_data[11:]

classes = ["Yes", "No"]

correct = 0
predictions = []

# Naive Bayes Classification
for sample in test:

    probabilities = {}

    for c in classes:

        count_class = 0

        for row in train:
            if row[4] == c:
                count_class += 1

        # Prior probability
        probability = count_class / len(train)

        # Conditional probability
        for j in range(4):

            count = 0
            unique_values = []

            for row in train:

                if row[j] not in unique_values:
                    unique_values.append(row[j])

                if row[4] == c and row[j] == sample[j]:
                    count += 1

            conditional = (count + 1) / (
                count_class + len(unique_values)
            )

            probability *= conditional

        probabilities[c] = probability

    prediction = max(probabilities, key=probabilities.get)

    predictions.append(prediction)

    print("Actual:", sample[4], "Predicted:", prediction)

    if prediction == sample[4]:
        correct += 1

# Calculate confusion matrix
tp = 0
tn = 0
fp = 0
fn = 0

for i in range(len(test)):

    actual = test[i][4]
    predicted = predictions[i]

    if actual == "Yes" and predicted == "Yes":
        tp += 1

    elif actual == "No" and predicted == "No":
        tn += 1

    elif actual == "No" and predicted == "Yes":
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

# Display results
print("\nNAIVE BAYES CLASSIFIER")
print("----------------------------")
print("Correct:", correct)
print("Incorrect:", len(test) - correct)

print("TP:", tp)
print("TN:", tn)
print("FP:", fp)
print("FN:", fn)

print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)
