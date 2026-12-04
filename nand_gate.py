import numpy as np

# Truth table: (X1, X2, Target)
DATA = np.array([
    [0, 0, 1],
    [0, 1, 1],
    [1, 0, 1],
    [1, 1, 0],
], dtype=int)

X = DATA[:, :2]
y = DATA[:, 2]

# Single-layer perceptron
weights = np.zeros(2, dtype=float)
bias = 0.0
learning_rate = 1.0
epochs = 100

def step(z):
    return 1 if z > 0 else 0

for epoch in range(epochs):
    errors = 0
    for inputs, target in zip(X, y):
        prediction = step(np.dot(inputs, weights) + bias)
        error = target - prediction

        # Perceptron learning rule (not backpropagation)
        weights += learning_rate * error * inputs
        bias += learning_rate * error
        errors += int(error != 0)

    if errors == 0:
        break

print("Gate: NAND")
print("Final weights:", weights)
print("Final bias:", bias)
print("\nTruth table:")
print("X1 X2 | Expected Predicted")
for inputs, target in zip(X, y):
    prediction = step(np.dot(inputs, weights) + bias)
    print(f" {inputs[0]}  {inputs[1]} |    {target}         {prediction}")
