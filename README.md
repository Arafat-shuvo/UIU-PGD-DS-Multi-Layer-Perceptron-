# Artificial Neural Network (ANN) and Multi-Layer Perceptron (MLP)

A practical learning repository for understanding **Artificial Neural Networks, Perceptrons, Multi-Layer Perceptrons, learning rules, and logic gates** using Python and NumPy.

This repository contains six separate implementations of basic logic gates. The AND, OR, NAND, and NOR gates use a **single-layer perceptron**, while XOR and XNOR use a **Multi-Layer Perceptron (MLP) with backpropagation**.

---

## Contents

- [Introduction](#introduction)
- [ANN and MLP](#ann-and-mlp)
- [Logic Gate Implementations](#logic-gate-implementations)
- [Perceptron vs MLP](#perceptron-vs-mlp)
- [Learning Equations](#learning-equations)
- [Requirements](#requirements)
- [How to Run](#how-to-run)
- [Expected Truth Tables](#expected-truth-tables)
- [Learning Objectives](#learning-objectives)

---

## Introduction

An **Artificial Neural Network (ANN)** is a computational model inspired by biological neural networks. It consists of interconnected artificial neurons that learn patterns from data.

A **Multi-Layer Perceptron (MLP)** is a type of feedforward ANN containing an input layer, one or more hidden layers, and an output layer.

**Every MLP is an ANN, but not every ANN is an MLP.**

## ANN and MLP

### Main components of a neural network

- **Input layer:** Receives input features.
- **Hidden layer(s):** Learn patterns and relationships.
- **Output layer:** Produces the final prediction.
- **Weights:** Determine the strength of connections.
- **Bias:** Shifts the neuron's activation.
- **Activation function:** Introduces non-linearity.

### MLP architecture

The MLP used for XOR and XNOR in this repository has the following structure:

`2 input neurons → 4 hidden neurons → 1 output neuron`

The hidden layer uses the **tanh** activation function, and the output layer uses the **sigmoid** activation function.

---

## Logic Gate Implementations

Each logic gate is implemented in its own Python file.

| Logic Gate | Python File | Model | Learning Method |
|---|---|---|---|
| AND | [and_gate.py](and_gate.py) | Single-layer Perceptron | Perceptron Learning Rule |
| OR | [or_gate.py](or_gate.py) | Single-layer Perceptron | Perceptron Learning Rule |
| NAND | [nand_gate.py](nand_gate.py) | Single-layer Perceptron | Perceptron Learning Rule |
| NOR | [nor_gate.py](nor_gate.py) | Single-layer Perceptron | Perceptron Learning Rule |
| XOR | [xor_gate.py](xor_gate.py) | Multi-Layer Perceptron | Backpropagation + Adam |
| XNOR | [xnor_gate.py](xnor_gate.py) | Multi-Layer Perceptron | Backpropagation + Adam |

### 1. AND Gate

The output is 1 only when both inputs are 1.

### 2. OR Gate

The output is 1 when at least one input is 1.

### 3. NAND Gate

The output is the inverse of the AND gate.

### 4. NOR Gate

The output is the inverse of the OR gate.

### 5. XOR Gate

The output is 1 when the two inputs are different. XOR is not linearly separable, so a single-layer perceptron cannot correctly learn this gate.

### 6. XNOR Gate

The output is 1 when the two inputs are the same. Like XOR, XNOR is not linearly separable and requires a model with a hidden layer for this implementation.

---

## Perceptron vs MLP

| Feature | Single-layer Perceptron | Multi-Layer Perceptron |
|---|---|---|
| Architecture | Input and output layer | Input, hidden layer(s), output |
| Hidden layer | No | Yes |
| Learning method in this repository | Perceptron Learning Rule | Backpropagation |
| Can learn linearly separable gates | Yes | Yes |
| Can learn XOR/XNOR | No | Yes |
| Example files | AND, OR, NAND, NOR | XOR, XNOR |

**Important:** The four linearly separable gates use the perceptron update rule. The XOR and XNOR examples use gradient-based backpropagation. The perceptron learning rule is not the same as backpropagation.

---

## Learning Equations

### 1. Weighted sum

[
z = w_1x_1 + w_2x_2 + b
]

Where:

- (x_1, x_2) = Input values
- (w_1, w_2) = Weights
- (b) = Bias
- (z) = Weighted sum

### 2. Step activation function

For the single-layer perceptron:

[
hat{y} =
\begin{cases}
1, & z > 0 \\
0, & z \leq 0
\end{cases}
]

### 3. Perceptron learning rule

[
e = y - \hat{y}
]

[
w_i^{new} = w_i^{old} + \eta e x_i
]

[
b^{new} = b^{old} + \eta e
]

Where (eta) is the learning rate. The weights and bias are updated when the prediction is incorrect.

### 4. MLP forward propagation

The hidden layer calculates:

[
Z_1 = XW_1 + b_1
]

[
A_1 = \tanh(Z_1)
]

The output layer calculates:

[
Z_2 = A_1W_2 + b_2
]

[
A_2 = \sigma(Z_2)
]

Here, (sigma) is the sigmoid function.

### 5. Backpropagation

The output error is propagated backward through the network to calculate gradients for the weights and biases. The Adam optimizer then updates the parameters to reduce the loss.

---

## Requirements

- Python 3
- NumPy

Install NumPy:

```bash
pip install numpy
```

## How to Run

Clone the repository:

```bash
git clone https://github.com/Arafat-shuvo/UIU-PGD-DS-Multi-Layer-Perceptron-.git
cd UIU-PGD-DS-Multi-Layer-Perceptron-
```

Run any logic gate separately:

```bash
python and_gate.py
python or_gate.py
python nand_gate.py
python nor_gate.py
python xor_gate.py
python xnor_gate.py
```

Each script trains its model and prints the final weights and bias (for the perceptron gates), along with the expected and predicted truth-table outputs.

---

## Expected Truth Tables

All six scripts use the following input combinations.

| X1 | X2 | AND | OR | NAND | NOR | XOR | XNOR |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 0 | 1 | 1 | 0 | 1 |
| 0 | 1 | 0 | 1 | 1 | 0 | 1 | 0 |
| 1 | 0 | 0 | 1 | 1 | 0 | 1 | 0 |
| 1 | 1 | 1 | 1 | 0 | 0 | 0 | 1 |

The MLP scripts also display the output probability before converting it to a binary prediction using a threshold of 0.5.

---

## Learning Objectives

By exploring this repository, you can learn:

1. How a biological-neuron-inspired artificial neuron processes inputs.
2. How weights, bias, and activation functions work.
3. How a single-layer perceptron learns simple logic gates.
4. Why XOR and XNOR are not linearly separable.
5. Why hidden layers are needed to learn non-linear decision boundaries.
6. How forward propagation and backpropagation work.
7. How the Adam optimizer updates neural-network parameters.

---

## References

- [Artificial Neural Network — Wikipedia](https://en.wikipedia.org/wiki/Artificial_neural_network)
- [Perceptron — Wikipedia](https://en.wikipedia.org/wiki/Perceptron)
- [Multilayer Perceptron — Wikipedia](https://en.wikipedia.org/wiki/Multilayer_perceptron)
- [NumPy Documentation](https://numpy.org/doc/)

---

## 💖 Support My Work

If you find this project helpful, consider supporting my work on Patreon.

[![Support me on Patreon](https://img.shields.io/badge/Support%20me%20on-Patreon-FF424D?style=for-the-badge&logo=patreon&logoColor=white)](https://www.patreon.com/ArafatShuvo)
