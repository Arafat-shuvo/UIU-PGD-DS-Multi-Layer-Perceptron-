"""
Multi-Layer Perceptron (MLP) for XOR Classification
----------------------------------------------------
A small MLP implemented from scratch using NumPy.

Architecture: 2 input features -> 16 neurons -> 8 neurons -> 1 output
Hidden activation: ReLU | Output activation: Sigmoid
Loss: Binary Cross-Entropy | Optimizer: Adam

Also includes truth-table implementations of AND, OR, NAND, NOR, XOR and XNOR.

Install:
    pip install numpy

Run:
    python mlpdl.py
"""

import numpy as np


# ---------------------------------------------------------------------
# PART 1: Logic gate functions and truth tables
# ---------------------------------------------------------------------

def AND(a, b):
    return int(a and b)


def OR(a, b):
    return int(a or b)


def NAND(a, b):
    return int(not (a and b))


def NOR(a, b):
    return int(not (a or b))


def XOR(a, b):
    return int(a != b)


def XNOR(a, b):
    return int(a == b)


def show_all_gate_truth_tables():
    gates = {
        "AND": AND,
        "OR": OR,
        "NAND": NAND,
        "NOR": NOR,
        "XOR": XOR,
        "XNOR": XNOR,
    }

    print("\nLOGIC GATE TRUTH TABLES")
    print("=" * 48)

    for gate_name, gate_function in gates.items():
        print(f"\n{gate_name} GATE")
        print("A  B  Output")
        print("-" * 16)
        for a, b in [(0, 0), (0, 1), (1, 0), (1, 1)]:
            print(f"{a}  {b}    {gate_function(a, b)}")


# ---------------------------------------------------------------------
# PART 2: MLP implementation using NumPy
# ---------------------------------------------------------------------

def sigmoid(x):
    """Numerically stable sigmoid activation."""
    x = np.clip(x, -500, 500)
    return 1.0 / (1.0 + np.exp(-x))


def relu(x):
    return np.maximum(0, x)


def binary_cross_entropy(y_true, y_pred):
    """Binary cross-entropy averaged over all examples."""
    eps = 1e-8
    y_pred = np.clip(y_pred, eps, 1.0 - eps)
    return -np.mean(
        y_true * np.log(y_pred) + (1.0 - y_true) * np.log(1.0 - y_pred)
    )


class MLP:
    def __init__(self, input_size=2, hidden1=16, hidden2=8,
                 output_size=1, learning_rate=0.01, seed=42):
        self.lr = learning_rate
        rng = np.random.default_rng(seed)

        # He initialization for ReLU hidden layers.
        self.W1 = rng.normal(0, np.sqrt(2 / input_size), (input_size, hidden1))
        self.b1 = np.zeros((1, hidden1))
        self.W2 = rng.normal(0, np.sqrt(2 / hidden1), (hidden1, hidden2))
        self.b2 = np.zeros((1, hidden2))
        self.W3 = rng.normal(0, np.sqrt(1 / hidden2), (hidden2, output_size))
        self.b3 = np.zeros((1, output_size))

        # Adam optimizer state.
        self.parameters = ["W1", "b1", "W2", "b2", "W3", "b3"]
        self.m = {p: np.zeros_like(getattr(self, p)) for p in self.parameters}
        self.v = {p: np.zeros_like(getattr(self, p)) for p in self.parameters}
        self.beta1 = 0.9
        self.beta2 = 0.999
        self.epsilon = 1e-8
        self.step = 0

    def forward(self, X):
        self.Z1 = X @ self.W1 + self.b1
        self.A1 = relu(self.Z1)

        self.Z2 = self.A1 @ self.W2 + self.b2
        self.A2 = relu(self.Z2)

        self.Z3 = self.A2 @ self.W3 + self.b3
        self.A3 = sigmoid(self.Z3)
        return self.A3

    def backward(self, X, y):
        n = X.shape[0]

        # Sigmoid + binary cross-entropy derivative.
        dZ3 = (self.A3 - y) / n
        dW3 = self.A2.T @ dZ3
        db3 = np.sum(dZ3, axis=0, keepdims=True)

        dA2 = dZ3 @ self.W3.T
        dZ2 = dA2 * (self.Z2 > 0)
        dW2 = self.A1.T @ dZ2
        db2 = np.sum(dZ2, axis=0, keepdims=True)

        dA1 = dZ2 @ self.W2.T
        dZ1 = dA1 * (self.Z1 > 0)
        dW1 = X.T @ dZ1
        db1 = np.sum(dZ1, axis=0, keepdims=True)

        return {
            "W1": dW1, "b1": db1,
            "W2": dW2, "b2": db2,
            "W3": dW3, "b3": db3,
        }

    def update_parameters(self, gradients):
        self.step += 1

        for name in self.parameters:
            grad = gradients[name]
            self.m[name] = self.beta1 * self.m[name] + (1 - self.beta1) * grad
            self.v[name] = self.beta2 * self.v[name] + (1 - self.beta2) * (grad ** 2)

            m_hat = self.m[name] / (1 - self.beta1 ** self.step)
            v_hat = self.v[name] / (1 - self.beta2 ** self.step)

            updated_value = (
                getattr(self, name)
                - self.lr * m_hat / (np.sqrt(v_hat) + self.epsilon)
            )
            setattr(self, name, updated_value)

    def train(self, X, y, epochs=3000, print_every=500):
        for epoch in range(1, epochs + 1):
            predictions = self.forward(X)
            loss = binary_cross_entropy(y, predictions)

            gradients = self.backward(X, y)
            self.update_parameters(gradients)

            if epoch == 1 or epoch % print_every == 0:
                accuracy = np.mean((predictions >= 0.5) == y)
                print(
                    f"Epoch {epoch:4d}/{epochs} | "
                    f"Loss: {loss:.4f} | Accuracy: {accuracy * 100:.2f}%"
                )

    def predict(self, X):
        return (self.forward(X) >= 0.5).astype(int)


def create_xor_dataset(samples=1000, seed=7):
    """Generate a 2D XOR dataset."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1.0, 1.0, size=(samples, 2))
    y = ((X[:, 0] * X[:, 1]) > 0).astype(int).reshape(-1, 1)
    return X, y


def train_xor_mlp():
    X, y = create_xor_dataset(samples=1000)

    rng = np.random.default_rng(21)
    indices = rng.permutation(len(X))
    split = int(0.8 * len(X))
    train_idx, test_idx = indices[:split], indices[split:]

    X_train, y_train = X[train_idx], y[train_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    model = MLP(learning_rate=0.01)

    print("\nTRAINING MLP ON XOR DATASET")
    print("=" * 48)
    model.train(X_train, y_train, epochs=3000, print_every=500)

    predictions = model.predict(X_test)
    test_accuracy = np.mean(predictions == y_test)

    print("\nXOR Test Results")
    print("-" * 35)
    print(f"Test samples : {len(X_test)}")
    print(f"Test accuracy: {test_accuracy * 100:.2f}%")


def main():
    show_all_gate_truth_tables()
    train_xor_mlp()


if __name__ == "__main__":
    main()
