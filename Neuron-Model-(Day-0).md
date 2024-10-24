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

Next example shows how to incorporate an activation function into a custom loss function using TensorFlow. 


## Implementing a Neuron

Let’s define a custom loss function using the **Sigmoid activation function** and the weighted sum \( z \). The loss function will compute the **Mean Squared Error (MSE)** between the predicted output (after applying the activation function to \( z \)) and the true target values.

### Mathematical Definition

Given:
- The weighted sum:
  \[
  z = \sum_i w_i \cdot x_i + b
  \]
  
- The Sigmoid activation function:
  \[
  f(z) = \frac{1}{1 + e^{-z}}
  \]

- The target output \( y_{\text{true}} \)

The custom loss function can be defined as:

\[
\text{Loss}(y_{\text{true}}, y_{\text{pred}}) = \frac{1}{N} \sum_{j=1}^{N} (y_{\text{true}, j} - f(z_j))^2
\]

Where:
- \( y_{\text{pred}} = f(z) \) (the output after applying the activation function).
- \( N \) is the number of samples.

### Example Implementation in TensorFlow

Here’s how you can implement this in TensorFlow:

```python
import tensorflow as tf
import numpy as np

# Sample data: input features and target output
x_train = np.array([[0.0], [1.0], [2.0], [3.0]], dtype=np.float32)  # Input data
y_train = np.array([[0.0], [0.5], [0.75], [1.0]], dtype=np.float32)  # Target output

# Initialize variables for weight (w) and bias (b)
w = tf.Variable(tf.random.normal([1]), dtype=tf.float32)
b = tf.Variable(tf.random.normal([1]), dtype=tf.float32)

# Define the custom activation function (Sigmoid)
def sigmoid(z):
    return 1 / (1 + tf.exp(-z))

# Define the custom loss function
def custom_loss(y_true, y_pred):
    return tf.reduce_mean(tf.square(y_true - y_pred))

# Use Gradient Descent optimizer
optimizer = tf.optimizers.Adam(learning_rate=0.01)

# Training loop
for step in range(1000):
    with tf.GradientTape() as tape:
        # Calculate the weighted sum
        z = tf.matmul(x_train, tf.reshape(w, [1, 1])) + b
        # Apply the sigmoid activation function
        y_pred = sigmoid(z)
        
        # Calculate the loss
        loss = custom_loss(y_train, y_pred)
    
    # Compute the gradients of loss with respect to w and b
    gradients = tape.gradient(loss, [w, b])
    
    # Apply the gradients to update w and b
    optimizer.apply_gradients(zip(gradients, [w, b]))
    
    if step % 100 == 0:
        print(f"Step {step}, Loss: {loss.numpy()}, w: {w.numpy()}, b: {b.numpy()}")

# Final results
print(f"Final parameters - w: {w.numpy()}, b: {b.numpy()}")
```

### Explanation

1. **Input Data**: We create some sample input and target data. In this case, \( x_{\text{train}} \) is a simple array of inputs, and \( y_{\text{train}} \) is the corresponding target outputs.

2. **Weighted Sum**: We compute \( z \) as the linear combination of the inputs and the learned weights and bias.

3. **Activation Function**: The **Sigmoid activation function** is applied to the weighted sum \( z \) to produce the predicted output \( y_{\text{pred}} \).

4. **Custom Loss Function**: The loss is computed as the mean squared error between the true outputs \( y_{\text{true}} \) and the predicted outputs \( y_{\text{pred}} \).

5. **Optimization**: The model parameters \( w \) and \( b \) are updated using the **Adam optimizer** based on the computed gradients.


## Keras 

Keras is a high-level neural networks API written in Python, designed to enable fast experimentation with deep learning models. 

The last  provided example is conceptually similar to defining a model using `keras.Sequential` with a `Dense` layer. 
When you create a `Dense` layer in Keras, it automatically handles the linear combination of inputs, applies an activation function, 
and provides a way to compute the loss function during training. Here’s how the two approaches compare:

### Internal Mechanics of Keras Dense Layer

When you use:

```python
from tensorflow import keras
from tensorflow.keras import layers

model = keras.Sequential([
    layers.Dense(1, input_shape=(1,), activation='sigmoid')  # Sigmoid activation by default
])
```

This does the following:

1. **Linear Combination**: The `Dense` layer automatically computes the weighted sum \( z \) for the input features. Internally, it initializes the weights and biases.

   \[
   z = \sum_i w_i \cdot x_i + b
   \]

2. **Activation Function**: The specified activation function (in this case, **sigmoid**) is applied to the weighted sum \( z \):

   \[
   y = \text{sigmoid}(z)
   \]

3. **Loss Function**: When you compile the model and fit it to your data, Keras will manage the loss function internally (typically using MSE for regression tasks by default, or binary cross-entropy for binary classification if you change the loss function).

### Equivalent Manual Implementation

In the manual implementation I provided, we did the following:

1. **Weighted Sum Calculation**: We explicitly calculated \( z \) using:

   ```python
   z = tf.matmul(x_train, tf.reshape(w, [1, 1])) + b
   ```

2. **Activation Function**: We applied the sigmoid activation function manually:

   ```python
   y_pred = sigmoid(z)
   ```

3. **Custom Loss Calculation**: We calculated the loss manually as well:

   ```python
   loss = custom_loss(y_train, y_pred)
   ```

### Example of Using Keras

Here’s how you can implement the same logic using Keras with `Sequential`:

```python
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# Sample data: input features and target output
x_train = np.array([[0.0], [1.0], [2.0], [3.0]], dtype=np.float32)  # Input data
y_train = np.array([[0.0], [0.5], [0.75], [1.0]], dtype=np.float32)  # Target output

# Build the model
model = keras.Sequential([
    layers.Dense(1, activation='sigmoid', input_shape=(1,))
])

# Compile the model
model.compile(optimizer='adam', loss='mean_squared_error')  # Use MSE loss

# Train the model
model.fit(x_train, y_train, epochs=1000, verbose=0)

# Get the final weights and bias
weights, bias = model.layers[0].get_weights()
print(f"Final weights: {weights}, bias: {bias}")
```
