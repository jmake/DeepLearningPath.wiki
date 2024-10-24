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