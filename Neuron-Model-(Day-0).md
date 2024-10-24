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

6. **Gradient Calculation**: Using `tf.GradientTape`, you compute the gradients of the loss function with respect to the model parameters. This tells you how much each parameter contributed to the loss.
  
7. **Parameter Update**: The optimizer uses these gradients to update the parameters (`w` and `b`) in a way that aims to minimize the loss function. This process is repeated iteratively during training until convergence or until a specified number of epochs is reached.



## 

The two-step process—computing gradients and applying updates—is the essence of training a neural network and is repeated for many iterations across batches of training data.


### 1. **Compute the Gradients of Loss**

```python
gradients = tape.gradient(loss, [w, b])
```

- **`tape`**: In TensorFlow, `tf.GradientTape` is used to record operations for automatic differentiation. This means that TensorFlow will keep track of the operations you perform on the variables (in this case, the weights `w` and bias `b`) to compute gradients during the forward pass.

- **`loss`**: This is the computed value of the loss function, which quantifies how well the model's predictions match the true labels. The loss is a scalar value that we want to minimize during training.

- **`[w, b]`**: This is a list of the model parameters (the weights and biases) for which we want to compute gradients. The `tape.gradient` function will compute the partial derivatives of the loss with respect to each of these parameters.

#### What Happens Internally?

- TensorFlow uses the chain rule of calculus to compute gradients. When you call `tape.gradient(loss, [w, b])`, it calculates the following:
  - \(\frac{\partial \text{loss}}{\partial w}\): The gradient of the loss with respect to each weight \( w_i \).
  - \(\frac{\partial \text{loss}}{\partial b}\): The gradient of the loss with respect to the bias \( b \).

- The resulting `gradients` will be a list containing these gradients, corresponding to the order of the parameters provided.

### 2. **Apply the Gradients to Update `w` and `b`**

```python
optimizer.apply_gradients(zip(gradients, [w, b]))
```

- **`optimizer`**: This is an instance of an optimizer class (like Adam, SGD, etc.) that manages the update of parameters based on their gradients. Optimizers use different strategies to adjust the parameters to minimize the loss.

- **`apply_gradients`**: This method updates the model parameters using the computed gradients. The idea is to move the parameters in the direction that reduces the loss.

#### The `zip(gradients, [w, b])`

- The `zip` function pairs each gradient with its corresponding parameter. For example:
  - If `gradients` contains \([\frac{\partial \text{loss}}{\partial w}, \frac{\partial \text{loss}}{\partial b}]\), then `zip(gradients, [w, b])` will create pairs like:
    - \((\frac{\partial \text{loss}}{\partial w}, w)\)
    - \((\frac{\partial \text{loss}}{\partial b}, b)\)

#### How the Update Works

1. **Learning Rate**: Each optimizer has a learning rate, which is a hyperparameter that determines how large a step to take in the parameter space during each update. A smaller learning rate might lead to more stable convergence but can take longer to converge, while a larger learning rate might speed up training but risk overshooting the minimum.

2. **Gradient Descent**: The optimizer uses the gradients to update the parameters:
   - For each parameter \( \theta \) (where \( \theta \) can be \( w \) or \( b \)):
     \[
     \theta_{\text{new}} = \theta_{\text{old}} - \text{learning rate} \times \frac{\partial \text{loss}}{\partial \theta}
     \]
   - This effectively moves each parameter in the direction that reduces the loss.

