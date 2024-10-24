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




## The simplest neural network is a single-layer perceptron. 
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