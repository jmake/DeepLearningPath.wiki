## Neuron computational steps
The computational steps of a neuron in a neural network can be summarized as follows:

1. **Linear Combination**:
   \[
   z = \sum_i w_i \cdot x_i + b
   \]
   Where:
   - \( x_i \) are the inputs to the neuron,
   - \( w_i \) are the corresponding weights,
   - \( b \) is the bias term,
   - \( z \) is the weighted sum (linear combination).

2. **Activation Function**:
   \[
   y = f(z) = f\left( \sum_i w_i \cdot x_i + b \right)
   \]
   Where:
   - \( f(z) \) is the activation function applied to the weighted sum \( z \),
   - \( y \) is the final output of the neuron.

This defines how a neuron processes inputs to produce an output. The activation function \( f \) could be ReLU, Sigmoid, Tanh, etc., depending on the model.


![image](https://github.com/user-attachments/assets/f0f8a22a-a2b0-424b-9b9a-2001c1a9fb02)


## Activation function 

In neural networks, the sigmoid activation function is often used in the output layer for binary classification tasks because it provides an output that can be interpreted as a probability. However, it is less commonly used in hidden layers due to issues like vanishing gradients, where gradients become very small, making it difficult for the network to learn. For hidden layers, activation functions like ReLU (Rectified Linear Unit) are typically preferred.


The **Sigmoid activation function** is a widely used activation function in neural networks, especially in binary classification problems. It transforms the input to a value between 0 and 1, making it suitable for models where the output can be interpreted as a probability.

### Mathematical Definition

The sigmoid function is defined as:

\[
f(z) = \frac{1}{1 + e^{-z}}
\]

Where:
- \( z \) is the input to the function (i.e., the weighted sum \( z = \sum_i w_i \cdot x_i + b \)).
- \( e \) is the base of the natural logarithm (approximately equal to 2.71828).

### Properties of the Sigmoid Function

1. **Output Range**: The output is between 0 and 1. As \( z \) approaches positive infinity, \( f(z) \) approaches 1; as \( z \) approaches negative infinity, \( f(z) \) approaches 0.

2. **S-shaped Curve**: The function has an S-shaped curve (sigmoidal shape), which allows it to model non-linear relationships.

3. **Derivative**: The derivative of the sigmoid function is useful for backpropagation in neural networks. It is given by:

\[
f'(z) = f(z) \cdot (1 - f(z))
\]

This means that if you know the output of the sigmoid function, you can easily compute the derivative.



## Single-layer perceptron
The simplest neural network is a single-layer perceptron. 
It consists of:

* Input layer: Receives the input features.
* Output layer: Produces a single output.
* Activation function: Typically uses a step function or sigmoid to make predictions


A NOT gate is a basic digital logic gate that outputs the opposite value of its input. It takes a single binary input and produces one binary output.

```
import tensorflow as tf
import numpy as np

# Sample data for the NOT gate
X = np.array([[0], [1]], dtype=np.float32)  # Single input
y = np.array([[1], [0]], dtype=np.float32)  # Corresponding outputs

# Create a neural network model with a single layer
model = tf.keras.Sequential([
    tf.keras.layers.Dense(1, activation='sigmoid', input_shape=(1,))  # One output neuron
])

# Compile the model
model.compile(optimizer='sgd', loss='binary_crossentropy', metrics=['accuracy'])

# Train the model
model.fit(X, y, epochs=100)

# Make predictions
predictions = model.predict(X)
print(predictions)


```