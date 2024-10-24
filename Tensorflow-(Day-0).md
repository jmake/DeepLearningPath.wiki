TensorFlow is an open-source machine learning framework developed by Google. It allows users to build and train neural networks for various applications, including deep learning, natural language processing, and computer vision.

## Minimization operations 
They are typically used in optimization problems, particularly for training machine learning models. Some common minimization operations include:

1. **Gradient Descent**:
   - `tf.keras.optimizers.SGD()`: Stochastic Gradient Descent
   - `tf.keras.optimizers.Adam()`: Adam optimizer (adaptive learning rates)
   - `tf.keras.optimizers.RMSprop()`: RMSprop optimizer
   - `tf.keras.optimizers.Adagrad()`: Adagrad optimizer

2. **Loss Functions** (to minimize):
   - `tf.keras.losses.MeanSquaredError()`: Mean Squared Error (MSE)
   - `tf.keras.losses.BinaryCrossentropy()`: Binary cross-entropy loss
   - `tf.keras.losses.CategoricalCrossentropy()`: Categorical cross-entropy
   - `tf.keras.losses.Hinge()`: Hinge loss (for SVMs)

3. **Automatic Differentiation**:
   - `tf.GradientTape()`: For computing gradients of a loss function with respect to variables.
     Example: 
     ```python
     with tf.GradientTape() as tape:
         loss = compute_loss()
     gradients = tape.gradient(loss, model.trainable_variables)
     ```

4. **Minimization APIs**:
   - `optimizer.minimize()`: Minimizes a loss function by updating variables based on gradients.
     Example:
     ```python
     optimizer = tf.keras.optimizers.Adam()
     optimizer.minimize(loss_fn, var_list=model.trainable_variables)
     ```


## Example 1 

It is possible to minimize a function that contains derivatives. You can define a function that includes derivative terms and then minimize it using TensorFlow. For example, you can define a function where the loss depends on the derivative of another function.

Here's a simple example where we minimize a function $f(x) = (x - 1)^2 + \frac{1}{2} \cdot (g'(x))^2$, 
where $g(x) = x^3$ and $g'(x)$ is the derivative of $g(x)$.

### Example Code

```python
import tensorflow as tf

# Define variable to optimize
x = tf.Variable(0.0)

# Define the function g(x) and its derivative
def g(x):
    return x ** 3

def g_derivative(x):
    return tf.gradients(g(x), x)[0]  # Derivative of g(x)

# Define the loss function to minimize
def loss_fn():
    g_prime = g_derivative(x)  # Compute the derivative
    return (x - 1) ** 2 + 0.5 * (g_prime ** 2)  # f(x) = (x - 1)^2 + 1/2 * (g'(x))^2

# Use an optimizer (e.g., Gradient Descent)
optimizer = tf.keras.optimizers.SGD(learning_rate=0.1)

# Minimize the loss function for a few steps
for step in range(100):
    with tf.GradientTape() as tape:
        loss = loss_fn()  # Compute the loss
    gradients = tape.gradient(loss, [x])  # Compute the gradient
    optimizer.apply_gradients(zip(gradients, [x]))  # Update variable

# Output the optimized value of x
x.numpy()
```

### Explanation:
1. **Function Definition**: 
   - `g(x)` is defined as $x^3$.
   - `g_derivative(x)` calculates the derivative of $g(x)$ using `tf.gradients()`.
   
2. **Loss Function**:
   - The loss function $f(x)$  includes both the term $(x - 1)^2$ and the derivative term $\frac{1}{2} \cdot (g'(x))^2$.

3. **Optimization**:
   - The optimization loop uses `tf.GradientTape()` to track gradients of the loss function with respect to `x`.
   - It updates `x` based on its gradient.

After running this code, the value of `x` will converge towards a value that minimizes the function $f(x)$, considering both the quadratic term and the contribution from the derivative of $g(x)$.


## Example 2

Here is an example of implementing **Mean Squared Error (MSE)** for **Linear Regression** . 
It is used a simple dataset and optimize the parameters (weights and bias) to minimize the MSE.

### Problem Setup:
We have a linear relationship:  
$$
y = wx + b
$$
Our goal is to learn the parameters $w$ (weight) and $b$ (bias) by minimizing the **MSE** between the predicted and actual values.

### Example Code:

```python
import tensorflow as tf

# Sample data: input (x) and actual output (y_true)
x_train = tf.constant([1.0, 2.0, 3.0, 4.0], dtype=tf.float32)
y_true = tf.constant([2.0, 4.0, 6.0, 8.0], dtype=tf.float32)  # Actual outputs (linear relationship)

# Initialize variables for weight (w) and bias (b)
w = tf.Variable(0.0)
b = tf.Variable(0.0)

# Define the linear regression model: y_pred = w * x + b
def linear_model(x):
    return w * x + b

# Define the Mean Squared Error (MSE) loss function
def mse_loss():
    y_pred = linear_model(x_train)
    return tf.reduce_mean(tf.square(y_true - y_pred))

# Use Gradient Descent optimizer
optimizer = tf.optimizers.SGD(learning_rate=0.01)

# Train the model
for step in range(1000):
    with tf.GradientTape() as tape:
        loss = mse_loss()
    
    # Compute the gradients of loss with respect to w and b
    gradients = tape.gradient(loss, [w, b])
    
    # Apply the gradients to update w and b
    optimizer.apply_gradients(zip(gradients, [w, b]))
    
    if step % 100 == 0:
        print(f"Step {step}, Loss: {loss.numpy()}, w: {w.numpy()}, b: {b.numpy()}")

# Final results
print(f"Final parameters - w: {w.numpy()}, b: {b.numpy()}")
```

### Key Points:
1. **Model**: The linear regression model is $y = wx + b$.

2. **MSE Loss**: The loss function is the mean of squared differences between the predicted and actual values:
   $$
   \text{MSE} = \frac{1}{n} \sum_{i=1}^{n} (y_{\text{true}, i} - y_{\text{pred}, i})^2
   $$
3. **Optimizer**: We're using Stochastic Gradient Descent (SGD) with a learning rate of 0.01.

4. **Training**: The parameters $w$ and $b$ are updated iteratively to minimize the loss.




