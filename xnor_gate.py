import numpy as np

# XOR/XNOR cannot be learned by a single-layer perceptron.
# This example uses a small MLP and backpropagation.

np.random.seed(42)
X = np.array([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
y = np.array([1,0,0,1] , dtype=float).reshape(-1, 1)

# Network: 2 input neurons -> 4 hidden neurons -> 1 output neuron
W1 = np.random.normal(0, 1, (2, 4))
b1 = np.zeros((1, 4))
W2 = np.random.normal(0, 1, (4, 1))
b2 = np.zeros((1, 1))

def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z))

# Adam optimizer
parameters = [W1, b1, W2, b2]
m = [np.zeros_like(p) for p in parameters]
v = [np.zeros_like(p) for p in parameters]
beta1, beta2 = 0.9, 0.999
learning_rate = 0.03
epochs = 20000

for epoch in range(1, epochs + 1):
    # Forward propagation
    z1 = X @ W1 + b1
    a1 = np.tanh(z1)
    z2 = a1 @ W2 + b2
    a2 = sigmoid(z2)

    # Binary cross-entropy gradient + backpropagation
    dz2 = (a2 - y) / len(X)
    dW2 = a1.T @ dz2
    db2 = np.sum(dz2, axis=0, keepdims=True)
    dz1 = (dz2 @ W2.T) * (1 - a1 ** 2)
    dW1 = X.T @ dz1
    db1 = np.sum(dz1, axis=0, keepdims=True)
    gradients = [dW1, db1, dW2, db2]

    # Adam parameter updates
    for i, (parameter, gradient) in enumerate(zip(parameters, gradients)):
        m[i] = beta1 * m[i] + (1 - beta1) * gradient
        v[i] = beta2 * v[i] + (1 - beta2) * (gradient ** 2)
        m_hat = m[i] / (1 - beta1 ** epoch)
        v_hat = v[i] / (1 - beta2 ** epoch)
        parameter -= learning_rate * m_hat / (np.sqrt(v_hat) + 1e-8)

print("Gate: XNOR")
print("Truth table:")
print("X1 X2 | Expected Probability Prediction")
for inputs, target, probability in zip(X, y, a2):
    prediction = int(probability[0] >= 0.5)
    print(f" {int(inputs[0])}  {int(inputs[1])} |    {int(target[0])}       {probability[0]:.4f}       {prediction}")
