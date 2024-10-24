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

In the manual implementation 

```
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



we did the following:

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

4. **Applying gradients**: The idea is to move the parameters in the direction that reduces the loss.

   ```python
   optimizer.apply_gradients(zip(gradients, [w, b]))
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