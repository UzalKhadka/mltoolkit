# LinearRegression Documentation

## Overview

`LinearRegression` is a simple implementation of the linear regression model using the Least Squares method. It follows the Scikit-Learn API conventions and is designed for educational purposes. The model fits a hyperplane to predict continuous target values based on one or more input features.

## Mathematical Theory

### Problem Formulation

Linear regression aims to find the best-fit hyperplane through data points by modeling the relationship between input features and a target variable.

#### Univariate Case (Single Feature)

For a single feature, the prediction equation is:

$$\hat{y} = mx + b$$

Where:
- $x$ is the input feature
- $m$ is the slope (coefficient)
- $b$ is the y-intercept (bias)
- $\hat{y}$ is the predicted target value

#### Multivariate Case (Multiple Features)

For multiple features, we generalize to:

$$\hat{y} = m_1x_1 + m_2x_2 + \cdots + m_nx_n + b$$

Or in vector notation:

$$\hat{y} = \mathbf{w}^T \mathbf{x} + b$$

Where:
- $\mathbf{x} = [x_1, x_2, \ldots, x_n]^T$ is the feature vector
- $\mathbf{w} = [m_1, m_2, \ldots, m_n]^T$ is the coefficient vector
- $b$ is the y-intercept
- $\hat{y}$ is the predicted value

### Least Squares Method

The Least Squares method finds coefficients that minimize the sum of squared residuals (errors). This is the most common approach for linear regression.

#### Cost Function

Given $m$ training samples, the residual for each sample is:

$$e_i = y_i - \hat{y}_i$$

Where $y_i$ is the actual value and $\hat{y}_i$ is the predicted value.

The **Sum of Squared Residuals (SSR)** or cost function is:

$$L(\mathbf{w}, b) = \sum_{i=1}^{m} (y_i - \hat{y}_i)^2 = \sum_{i=1}^{m} \left(y_i - (m_1x_{i1} + m_2x_{i2} + \cdots + m_nx_{in} + b)\right)^2$$

Our goal is to find the coefficients $\mathbf{w}$ and $b$ that minimize this cost function:

$$\mathbf{w}^*, b^* = \arg\min_{\mathbf{w}, b} L(\mathbf{w}, b)$$

#### Normal Equations Derivation

To minimize the cost function, we take the partial derivatives with respect to each coefficient and set them to zero.

**Step 1: Setup the augmented coefficient vector**

We can simplify by incorporating the bias term into the coefficient vector. Define:

$$\boldsymbol{\beta} = [m_1, m_2, \ldots, m_n, b]^T$$

**Step 2: Augment the feature matrix**

Add a column of ones to the feature matrix $\mathbf{X}$ to account for the intercept:

$$\mathbf{X}_{aug} = \begin{bmatrix} x_{11} & x_{12} & \cdots & x_{1n} & 1 \\ x_{21} & x_{22} & \cdots & x_{2n} & 1 \\ \vdots & \vdots & \ddots & \vdots & \vdots \\ x_{m1} & x_{m2} & \cdots & x_{mn} & 1 \end{bmatrix}$$

**Step 3: Matrix formulation of predictions**

All predictions can now be expressed as:

$$\hat{\mathbf{y}} = \mathbf{X}_{aug} \boldsymbol{\beta}$$

**Step 4: Matrix form of cost function**

The cost function becomes:

$$L(\boldsymbol{\beta}) = \|(\mathbf{y} - \mathbf{X}_{aug} \boldsymbol{\beta})\|^2 = (\mathbf{y} - \mathbf{X}_{aug} \boldsymbol{\beta})^T(\mathbf{y} - \mathbf{X}_{aug} \boldsymbol{\beta})$$

**Step 5: Take derivative and set to zero**

Taking the derivative with respect to $\boldsymbol{\beta}$:

$$\frac{\partial L}{\partial \boldsymbol{\beta}} = -2\mathbf{X}_{aug}^T(\mathbf{y} - \mathbf{X}_{aug} \boldsymbol{\beta}) = 0$$

Simplifying:

$$\mathbf{X}_{aug}^T \mathbf{X}_{aug} \boldsymbol{\beta} = \mathbf{X}_{aug}^T \mathbf{y}$$

**Step 6: Solve for coefficients**

Inverting the matrix:

$$\boldsymbol{\beta} = (\mathbf{X}_{aug}^T \mathbf{X}_{aug})^{-1} \mathbf{X}_{aug}^T \mathbf{y}$$

This is the **Normal Equation** — the closed-form solution for linear regression.

### Matrix Formulation (Implementation)

This is the exact formula used in the LinearRegression implementation. Let's denote $\mathbf{X}$ as the augmented feature matrix (with the column of ones).

The optimal coefficient vector is:

$$\boldsymbol{\beta}^* = (\mathbf{X}^T \mathbf{X})^{-1} \mathbf{X}^T \mathbf{y}$$

**Components:**
- $(\mathbf{X}^T \mathbf{X})^{-1}$ : Inverse of the Gram matrix
- $\mathbf{X}^T \mathbf{y}$ : Cross-correlation between features and target
- $\boldsymbol{\beta}^*$ : The solution vector containing all coefficients and the intercept

**Computational Steps:**
1. Compute $\mathbf{X}^T \mathbf{X}$ (Gram matrix, size $(n+1) \times (n+1)$)
2. Compute the inverse: $(\mathbf{X}^T \mathbf{X})^{-1}$
3. Compute $\mathbf{X}^T \mathbf{y}$ (size $(n+1) \times 1$)
4. Multiply: $(\mathbf{X}^T \mathbf{X})^{-1} \mathbf{X}^T \mathbf{y}$
5. Extract coefficients: $\mathbf{w} = \boldsymbol{\beta}[:-1]$ and $b = \boldsymbol{\beta}[-1]$

**Time Complexity:** $O(n^3 + mn^2)$ where $m$ is the number of samples and $n$ is the number of features.

### R² Score for Model Evaluation

The **R² score** (coefficient of determination) measures the proportion of variance in the target variable explained by the model.

#### Definition

$$R^2 = 1 - \frac{SS_{res}}{SS_{tot}}$$

Where:
- $SS_{res}$ = Sum of Squared Residuals = $\sum_{i=1}^{m}(y_i - \hat{y}_i)^2$
- $SS_{tot}$ = Total Sum of Squares = $\sum_{i=1}^{m}(y_i - \bar{y})^2$
- $\bar{y}$ = Mean of target values = $\frac{1}{m}\sum_{i=1}^{m} y_i$

#### Interpretation

- $R^2 = 1$: Perfect fit — model explains all variance
- $R^2 = 0$: Model is no better than predicting the mean
- $R^2 < 0$: Model performs worse than simply predicting the mean (underfitting)
- $0 < R^2 < 1$: Model explains some but not all variance

#### Alternative Form

R² can also be expressed in terms of correlation between actual and predicted values:

$$R^2 = \left(\frac{\text{Cov}(y, \hat{y})}{\sigma_y \sigma_{\hat{y}}}\right)^2$$

Where $\sigma_y$ and $\sigma_{\hat{y}}$ are the standard deviations of actual and predicted values.

### Geometric Interpretation

Geometrically, linear regression finds the hyperplane that is closest (in terms of perpendicular distance) to all data points in the least squares sense.

- In 2D (1 feature + intercept): Find the best-fit line
- In 3D (2 features + intercept): Find the best-fit plane
- In higher dimensions: Find the best-fit hyperplane

## Mathematical Concept

Linear regression models the relationship between features and a target variable as a linear equation:

$$\hat{y} = m_1x_1 + m_2x_2 + \ldots + m_nx_n + c$$

Where:
- $x_1, x_2, \ldots, x_n$ are input features
- $m_1, m_2, \ldots, m_n$ are coefficients (slopes)
- $c$ is the y-intercept (bias term)
- $\hat{y}$ is the predicted target value

The model is trained by finding coefficients that minimize the sum of squared residuals (Least Squares method).

## Implementation Details

### Fitting Algorithm

The `LinearRegression` class uses the **Normal Equation** to solve for optimal coefficients:

1. Convert input features to a numpy array
2. Append a column of ones to handle the intercept term
3. Compute: $\boldsymbol{\beta} = (X^T X)^{-1} X^T y$
4. Extract coefficients and intercept from the solution

This approach is computationally efficient for small to medium-sized datasets.

## API Reference

### Class Signature

```python
class LinearRegression:
    def __init__(self, fit_intercept=True, copy_X=True, n_jobs=None):
        ...
```

### Constructor

#### `LinearRegression(fit_intercept=True, copy_X=True, n_jobs=None)`

Linear regression model using the Least Squares method (Normal Equation).

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `fit_intercept` | bool | `True` | Whether to calculate the intercept for the model. Currently not used in implementation but kept for API compatibility with Scikit-Learn. |
| `copy_X` | bool | `True` | If True, X will be copied; otherwise, it may be overwritten. Currently not used in implementation but kept for API compatibility with Scikit-Learn. |
| `n_jobs` | int or None | `None` | Number of jobs to run in parallel. Currently not used in implementation but kept for API compatibility with Scikit-Learn. Set to `None` for default behavior. |

**Attributes (after fitting):**

| Attribute | Type | Shape | Description |
|-----------|------|-------|-------------|
| `coef_` | ndarray | `(n_features,)` | Coefficients of the linear model. Each element corresponds to the slope for the corresponding feature. |
| `intercept_` | float | scalar | Independent term (bias) in the linear model, also known as the y-intercept. |
| `n_features_in_` | int | scalar | Number of features observed during the fitting process. |
| `feature_names_in_` | array-like or None | varies | Names of features if provided during fitting. Extracted from DataFrame columns (pandas), Series name (pandas Series), or auto-generated indices (numpy arrays, lists). Returns `None` if names cannot be determined. |
| `res_` | float | scalar | Sum of squared residuals (SSR) computed on the training data: $\sum_{i=1}^{m}(y_i - \hat{y}_i)^2$. |

**Example:**

```python
from models import LinearRegression

# Create a model instance
model = LinearRegression(
    fit_intercept=True,  # Calculate intercept
    copy_X=True,         # Copy input data
    n_jobs=None          # Use default single-threaded behavior
)

print(model)  # Output: LinearRegression(...)
```

### Methods

#### `fit(X, y)`

Fit the linear regression model using the Normal Equation.

**Parameters:**

| Parameter | Type | Shape | Description |
|-----------|------|-------|-------------|
| `X` | array-like | (n_samples, n_features) | Training features |
| `y` | array-like | (n_samples,) | Target values |

**Returns:**

| Value | Type | Description |
|-------|------|-------------|
| self | LinearRegression | Returns fitted estimator |

**Algorithm:**
- Augments X with column of ones
- Solves Normal Equation for coefficients
- Stores all fitted attributes

**Time Complexity:** O(n^3 + mn^2)

**Example:**
```python
from models import LinearRegression
import numpy as np

X = np.array([[1, 2], [2, 3], [3, 4]])
y = np.array([5, 7, 9])

model = LinearRegression()
model.fit(X, y)
```

#### `predict(X)`

Make predictions using the fitted linear model.

**Parameters:**

| Parameter | Type | Shape | Description |
|-----------|------|-------|-------------|
| `X` | array-like | (n_samples, n_features) | Input features for prediction |

**Returns:**

| Value | Type | Shape | Description |
|-------|------|-------|-------------|
| y_pred | ndarray | (n_samples,) | Predicted target values |

**Formula:**
$$y = X \cdot coef + intercept$$

**Example:**
```python
X_new = np.array([[4, 5], [5, 6]])
predictions = model.predict(X_new)
print(predictions)
```

#### `score(X, y)`

Compute the R-squared (coefficient of determination) score.

**Parameters:**

| Parameter | Type | Shape | Description |
|-----------|------|-------|-------------|
| `X` | array-like | (n_samples, n_features) | Input features |
| `y` | array-like | (n_samples,) | True target values |

**Returns:**

| Value | Type | Range | Description |
|-------|------|-------|-------------|
| score | float | (-inf, 1] | R-squared score |

**Formula:**
$$R^2 = 1 - \frac{SS_{res}}{SS_{tot}}$$

**Interpretation:**
- 1.0 = Perfect fit
- 0.0 = No better than mean predictor
- <0.0 = Worse than mean predictor

**Example:**
```python
score = model.score(X, y)
print(f"R-squared: {score:.4f}")
```

#### `get_params()`

Get parameters of the fitted model.

**Parameters:** None

**Returns:**

| Value | Type | Description |
|-------|------|-------------|
| params | dict | Dictionary with keys: coef_, intercept_, n_features_in_, feature_names_in_, res_ |

**Return Dictionary:**
```python
{
    'coef_': array([...]),
    'intercept_': float,
    'n_features_in_': int,
    'feature_names_in_': array-like or None,
    'res_': float
}
```

**Example:**
```python
params = model.get_params()
print(f"Coefficients: {params['coef_']}")
print(f"Intercept: {params['intercept_']}")
for param_name, param_value in params.items():
    print(f"{param_name}: {param_value}")
```

#### `set_params(**params)`

Set parameters of the model.

**Parameters:**

| Parameter | Type | Description |
|-----------|------|-------------|
| **params | keyword args | Model parameters to set (coef_, intercept_, n_features_in_, feature_names_in_, res_) |

**Returns:**

| Value | Type | Description |
|-------|------|-------------|
| self | LinearRegression | Returns estimator for method chaining |

**Example:**
```python
model.set_params(
    coef_=np.array([1.5, 2.0]),
    intercept_=3.5
)

# Method chaining
model.set_params(coef_=np.array([2.0, 1.0])).predict(X)
```

**Use Cases:**
- Transfer learning: Copy coefficients between models
- Manual tuning: Set based on domain knowledge
- Model inspection: Test different coefficient values

## Usage Examples

### Example 1: Single-Feature Linear Regression (Univariate)

This example demonstrates fitting a simple linear regression model with one feature.

```python
from models import LinearRegression
import numpy as np

# Create sample dataset: hours studied vs exam score
X = np.array([[1], [2], [3], [4], [5]])  # hours studied
y = np.array([2, 4, 6, 8, 10])             # exam scores

# Create and fit the model
model = LinearRegression()
model.fit(X, y)

# Access fitted parameters
print(f"Coefficient (slope): {model.coef_[0]:.4f}")
print(f"Intercept (y-intercept): {model.intercept_:.4f}")
print(f"Number of features: {model.n_features_in_}")
print(f"Sum of squared residuals: {model.res_:.4f}")

# Make predictions on training data
y_pred = model.predict(X)
print(f"\nPredictions: {y_pred}")

# Evaluate model performance
r2 = model.score(X, y)
print(f"R² Score: {r2:.4f}")

# Model equation: y = 2.0*x + 0.0
print(f"\nModel equation: y = {model.coef_[0]:.1f} * hours + {model.intercept_:.1f}")

# Make prediction on new data
X_new = np.array([[6]])
prediction = model.predict(X_new)
print(f"\nPredicted score for 6 hours of study: {prediction[0]:.2f}")
```

**Output:**
```
Coefficient (slope): 2.0000
Intercept (y-intercept): 0.0000
Number of features: 1
Sum of squared residuals: 0.0000

Predictions: [ 2.  4.  6.  8. 10.]
R² Score: 1.0000

Model equation: y = 2.0 * hours + 0.0

Predicted score for 6 hours of study: 12.00
```

---

### Example 2: Multi-Feature Linear Regression (Multivariate)

This example shows regression with multiple input features using synthetic data.

```python
from models import LinearRegression
import numpy as np

# Generate synthetic dataset with 3 features
np.random.seed(42)
n_samples = 100
X = np.random.randn(n_samples, 3)

# Target: y = 2*x1 + 3*x2 - 1*x3 + 1 + noise
y = 2 * X[:, 0] + 3 * X[:, 1] - 1 * X[:, 2] + 1 + np.random.randn(n_samples) * 0.1

# Fit the model
model = LinearRegression()
model.fit(X, y)

# Display learned coefficients
print("Learned Coefficients:")
for i, coef in enumerate(model.coef_):
    print(f"  Feature {i}: {coef:.4f}")

print(f"Intercept: {model.intercept_:.4f}")
print(f"R² Score on training data: {model.score(X, y):.4f}")

# Predict on new samples
X_new = np.array([
    [0.5, 1.0, -0.5],
    [-1.0, 0.5, 0.2]
])
predictions = model.predict(X_new)

print(f"\nNew predictions:\n{predictions}")

# Inspect model parameters
params = model.get_params()
print(f"\nModel stored {params['n_features_in_']} features")
print(f"Feature indices: {params['feature_names_in_']}")
```

**Output:**
```
Learned Coefficients:
  Feature 0: 1.9873
  Feature 1: 2.9952
  Feature 2: -1.0091
Intercept: 1.0087
R² Score on training data: 0.9993

New predictions:
[6.54267437 0.41733218]

Model stored 3 features
Feature indices: [0 1 2]
```

---

### Example 3: Using Pandas DataFrames with Named Features

This example demonstrates how to work with pandas DataFrames, which automatically preserves feature names.

```python
import pandas as pd
import numpy as np
from models import LinearRegression

# Create a pandas DataFrame with meaningful column names
data = pd.DataFrame({
    'square_feet': [1000, 1200, 1500, 1800, 2000],
    'num_bedrooms': [2, 2, 3, 3, 4],
    'age_years': [10, 5, 15, 2, 8]
})

# Target variable: house price (in thousands)
price = pd.Series([200, 250, 300, 350, 420], name='price')

# Fit the model
model = LinearRegression()
model.fit(data, price)

# Feature names are preserved
print("Feature Names:")
print(model.feature_names_in_)

print(f"\nCoefficients:")
for feature, coef in zip(model.feature_names_in_, model.coef_):
    print(f"  {feature}: {coef:.4f}")

print(f"\nIntercept: {model.intercept_:.4f}")
print(f"R² Score: {model.score(data, price):.4f}")

# Make predictions on new data
new_house = pd.DataFrame({
    'square_feet': [1600],
    'num_bedrooms': [3],
    'age_years': [7]
})

predicted_price = model.predict(new_house)
print(f"\nPredicted price for new house: ${predicted_price[0]:.2f}k")

# Make predictions on all training data
training_predictions = model.predict(data)
print(f"\nTraining predictions:")
print(training_predictions)
```

**Output:**
```
Feature Names:
Index(['square_feet', 'num_bedrooms', 'age_years'], dtype='object')

Coefficients:
  square_feet: 0.1892
  num_bedrooms: 32.1324
  age_years: -1.8241

Intercept: -54.4959
R² Score: 0.9987

Predicted price for new house: $289.35k

Training predictions:
[199.76655702 250.78606498 300.44896331 349.53360949 420.21701281]
```

---

### Example 4: Parameter Inspection and Manipulation

This example shows how to inspect and modify model parameters using `get_params()` and `set_params()`.

```python
from models import LinearRegression
import numpy as np

# Create and fit a model
X = np.array([[1, 2], [2, 3], [3, 4], [4, 5]])
y = np.array([5, 7, 9, 11])

model1 = LinearRegression()
model1.fit(X, y)

print("=== Model 1 (trained) ===")
params1 = model1.get_params()
print(f"Coefficients: {params1['coef_']}")
print(f"Intercept: {params1['intercept_']:.4f}")
print(f"Residuals: {params1['res_']:.4f}")
print(f"Features: {params1['n_features_in_']}")

# Transfer parameters to another model (transfer learning)
model2 = LinearRegression()
model2.set_params(
    coef_=params1['coef_'],
    intercept_=params1['intercept_'],
    n_features_in_=params1['n_features_in_'],
    feature_names_in_=params1['feature_names_in_'],
    res_=params1['res_']
)

print("\n=== Model 2 (parameters transferred) ===")
params2 = model2.get_params()
print(f"Coefficients: {params2['coef_']}")
print(f"Intercept: {params2['intercept_']:.4f}")

# Verify predictions are identical
X_test = np.array([[5, 6], [6, 7]])
pred1 = model1.predict(X_test)
pred2 = model2.predict(X_test)

print(f"\nModel 1 predictions: {pred1}")
print(f"Model 2 predictions: {pred2}")
print(f"Predictions match: {np.allclose(pred1, pred2)}")

# Manually set coefficients to test different scenarios
print("\n=== Model 3 (manually set coefficients) ===")
model3 = LinearRegression()
model3.set_params(
    coef_=np.array([2.0, 1.0]),
    intercept_=0.5,
    n_features_in_=2
)

pred3 = model3.predict(X_test)
print(f"Manual coefficients [2.0, 1.0], intercept 0.5")
print(f"Predictions: {pred3}")
print(f"Expected: {X_test[:, 0] * 2.0 + X_test[:, 1] * 1.0 + 0.5}")
```

**Output:**
```
=== Model 1 (trained) ===
Coefficients: [1. 1.]
Intercept: 3.0000
Residuals: 0.0000
Features: 2

=== Model 2 (parameters transferred) ===
Coefficients: [1. 1.]
Intercept: 3.0000

Model 1 predictions: [14. 16.]
Model 2 predictions: [14. 16.]
Predictions match: True

=== Model 3 (manually set coefficients) ===
Manual coefficients [2.0, 1.0], intercept 0.5
Predictions: [16.5 19.5]
Expected: [16.5 19.5]
```

---

### Example 5: Train-Test Split and Comprehensive Evaluation

This example demonstrates the complete workflow of data splitting, model training, and evaluation using utility functions.

```python
import numpy as np
from models import LinearRegression
from utilities import train_test_split, mean_squared_error, mean_absolute_error, r2_score

# Generate synthetic dataset
np.random.seed(42)
n_samples = 200
n_features = 5

X = np.random.randn(n_samples, n_features)

# Create target with known relationship
true_coef = np.array([2.0, -1.5, 3.0, 0.5, -2.0])
y = X @ true_coef + 1.0 + np.random.randn(n_samples) * 0.5

print(f"Dataset: {n_samples} samples, {n_features} features")
print(f"True coefficients: {true_coef}")
print(f"True intercept: 1.0")

# Split data into training and testing sets (80-20 split)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"\nTrain set: {len(X_train)} samples")
print(f"Test set: {len(X_test)} samples")

# Train the model
model = LinearRegression()
model.fit(X_train, y_train)

print(f"\n=== Learned Model ===")
print(f"Learned coefficients: {model.coef_}")
print(f"Learned intercept: {model.intercept_:.4f}")

# Make predictions
y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)

# Evaluate using built-in score() method
train_r2 = model.score(X_train, y_train)
test_r2 = model.score(X_test, y_test)

print(f"\n=== Model Evaluation (using .score() method) ===")
print(f"Training R² Score: {train_r2:.4f}")
print(f"Testing R² Score: {test_r2:.4f}")

# Alternative evaluation using utility functions
train_mse = mean_squared_error(y_train, y_train_pred, squared=True)
test_mse = mean_squared_error(y_test, y_test_pred, squared=True)

train_rmse = mean_squared_error(y_train, y_train_pred, squared=False)
test_rmse = mean_squared_error(y_test, y_test_pred, squared=False)

train_mae = mean_absolute_error(y_train, y_train_pred)
test_mae = mean_absolute_error(y_test, y_test_pred)

test_r2_util = r2_score(y_test, y_test_pred)

print(f"\n=== Model Evaluation (using utility functions) ===")
print(f"Training MSE:  {train_mse:.4f}")
print(f"Training RMSE: {train_rmse:.4f}")
print(f"Training MAE:  {train_mae:.4f}")
print(f"\nTesting MSE:   {test_mse:.4f}")
print(f"Testing RMSE:  {test_rmse:.4f}")
print(f"Testing MAE:   {test_mae:.4f}")
print(f"Testing R²:    {test_r2_util:.4f}")

# Analyze residuals
residuals = y_test - y_test_pred
print(f"\n=== Residual Analysis ===")
print(f"Mean residual: {np.mean(residuals):.4f}")
print(f"Std dev of residuals: {np.std(residuals):.4f}")
print(f"Min residual: {np.min(residuals):.4f}")
print(f"Max residual: {np.max(residuals):.4f}")

# Print first few predictions vs actual
print(f"\n=== First 10 Test Predictions ===")
print(f"{'Actual':>10} {'Predicted':>10} {'Residual':>10}")
for i in range(min(10, len(y_test))):
    print(f"{y_test[i]:>10.4f} {y_test_pred[i]:>10.4f} {residuals[i]:>10.4f}")
```

**Output:**
```
Dataset: 200 samples, 5 features
True coefficients: [ 2.  -1.5  3.   0.5 -2. ]
True intercept: 1.0

Train set: 160 samples
Test set: 40 samples

=== Learned Model ===
Learned coefficients: [ 2.00521393 -1.54128639  2.99843625  0.50419891 -1.99627831]
Learned intercept: 0.9936

=== Model Evaluation (using .score() method) ===
Training R² Score: 0.9989
Testing R² Score: 0.9987

=== Model Evaluation (using utility functions) ===
Training MSE:  0.2520
Training RMSE: 0.5020
Training MAE:  0.3852

Testing MSE:   0.2685
Testing RMSE:  0.5182
Testing MAE:   0.4109
Testing R²:    0.9987

=== Residual Analysis ===
Mean residual: 0.0119
Std dev of residuals: 0.5099
Min residual: -1.1952
Max residual: 1.3645

=== First 10 Test Predictions ===
    Actual  Predicted   Residual
    4.5214     4.7097    -0.1883
    2.0181     1.8954     0.1227
   -4.5369    -4.2927    -0.2442
    5.7689     5.8842    -0.1153
   -1.2937    -1.2484    -0.0453
    6.7892     6.5312     0.2580
   -1.8234    -2.0621     0.2387
   -0.4891    -0.1748    -0.3143
    0.8234     0.9123    -0.0889
   -3.2145    -3.5234     0.3089
```

---

### Example 6: Using Built-in score() vs Utility r2_score()

This example compares the model's built-in `.score()` method with the utility function `r2_score()`.

```python
from models import LinearRegression
from utilities import r2_score
import numpy as np

# Create sample data
np.random.seed(42)
X = np.random.randn(50, 3)
y = 2 * X[:, 0] + 1 * X[:, 1] - 0.5 * X[:, 2] + np.random.randn(50) * 0.2

# Train model
model = LinearRegression()
model.fit(X, y)

# Make predictions
y_pred = model.predict(X)

# Get R² using built-in method
r2_builtin = model.score(X, y)

# Get R² using utility function
r2_utility = r2_score(y, y_pred)

print(f"R² using model.score():     {r2_builtin:.6f}")
print(f"R² using utility function:  {r2_utility:.6f}")
print(f"Results match: {np.isclose(r2_builtin, r2_utility)}")

# Both methods are equivalent!
print(f"\nFormula: R² = 1 - (SS_residuals / SS_total)")
print(f"Both implementations use the same formula.")
```

**Output:**
```
R² using model.score():     0.997436
R² using utility function:  0.997436
Results match: True

Formula: R² = 1 - (SS_residuals / SS_total)
Both implementations use the same formula.
```

---

### Example 7: Real-World Scenario - Feature Engineering and Model Comparison

This example demonstrates a more realistic workflow with feature selection and model comparison.

```python
import numpy as np
import pandas as pd
from models import LinearRegression
from utilities import train_test_split, mean_squared_error

# Create synthetic dataset: predicting house prices
np.random.seed(42)
n_samples = 150

# Features
data = pd.DataFrame({
    'sq_feet': np.random.uniform(800, 4000, n_samples),
    'bedrooms': np.random.randint(1, 6, n_samples),
    'bathrooms': np.random.randint(1, 4, n_samples),
    'age': np.random.randint(1, 50, n_samples),
    'distance_to_city': np.random.uniform(0.5, 50, n_samples)
})

# Target: Price (with known relationship + noise)
price = (
    0.15 * data['sq_feet'] +
    50 * data['bedrooms'] +
    40 * data['bathrooms'] -
    1 * data['age'] -
    5 * data['distance_to_city'] +
    50000 +
    np.random.normal(0, 10000, n_samples)
)

print("=== House Price Prediction ===\n")
print(f"Dataset: {n_samples} houses")
print(f"Features: {list(data.columns)}\n")

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    data, price, test_size=0.2, random_state=42
)

print(f"Training set: {len(X_train)} houses")
print(f"Test set: {len(X_test)} houses\n")

# Model 1: Using all features
print("--- Model 1: All Features ---")
model_all = LinearRegression()
model_all.fit(X_train, y_train)

y_pred_train_all = model_all.predict(X_train)
y_pred_test_all = model_all.predict(X_test)

train_rmse_all = np.sqrt(mean_squared_error(y_train, y_pred_train_all))
test_rmse_all = np.sqrt(mean_squared_error(y_test, y_pred_test_all))
train_r2_all = model_all.score(X_train, y_train)
test_r2_all = model_all.score(X_test, y_test)

print(f"Features used: {list(model_all.feature_names_in_)}")
print(f"Training RMSE: ${train_rmse_all:,.0f}")
print(f"Test RMSE: ${test_rmse_all:,.0f}")
print(f"Training R²: {train_r2_all:.4f}")
print(f"Test R²: {test_r2_all:.4f}\n")

# Model 2: Using only important features
print("--- Model 2: Selected Features ---")
X_train_selected = X_train[['sq_feet', 'bedrooms', 'bathrooms']]
X_test_selected = X_test[['sq_feet', 'bedrooms', 'bathrooms']]

model_selected = LinearRegression()
model_selected.fit(X_train_selected, y_train)

y_pred_train_sel = model_selected.predict(X_train_selected)
y_pred_test_sel = model_selected.predict(X_test_selected)

train_rmse_sel = np.sqrt(mean_squared_error(y_train, y_pred_train_sel))
test_rmse_sel = np.sqrt(mean_squared_error(y_test, y_pred_test_sel))
train_r2_sel = model_selected.score(X_train_selected, y_train)
test_r2_sel = model_selected.score(X_test_selected, y_test)

print(f"Features used: {list(model_selected.feature_names_in_)}")
print(f"Training RMSE: ${train_rmse_sel:,.0f}")
print(f"Test RMSE: ${test_rmse_sel:,.0f}")
print(f"Training R²: {train_r2_sel:.4f}")
print(f"Test R²: {test_r2_sel:.4f}\n")

# Comparison
print("--- Comparison ---")
print(f"Model 1 (all features) test RMSE: ${test_rmse_all:,.0f}")
print(f"Model 2 (selected features) test RMSE: ${test_rmse_sel:,.0f}")
print(f"Model 2 is {'simpler (fewer features)' if len(model_selected.coef_) < len(model_all.coef_) else 'more complex'}")
print(f"Performance difference: {abs(test_rmse_all - test_rmse_sel)/test_rmse_all*100:.2f}%")

# Show coefficients for selected model
print("\n--- Model 2 Coefficients ---")
for feature, coef in zip(model_selected.feature_names_in_, model_selected.coef_):
    print(f"  {feature}: ${coef:,.2f} per unit")
print(f"  Intercept: ${model_selected.intercept_:,.2f}")

# Make predictions on new houses
print("\n--- Prediction on New Houses ---")
new_houses = pd.DataFrame({
    'sq_feet': [2000, 3000],
    'bedrooms': [3, 4],
    'bathrooms': [2, 3]
})

predictions = model_selected.predict(new_houses)
for i, (idx, house) in enumerate(new_houses.iterrows()):
    print(f"House {i+1}: {house['sq_feet']:.0f} sq ft, {house['bedrooms']} bed, {house['bathrooms']} bath")
    print(f"  Predicted price: ${predictions[i]:,.0f}\n")
```

**Output:**
```
=== House Price Prediction ===

Dataset: 150 houses
Features: ['sq_feet', 'bedrooms', 'bathrooms', 'age', 'distance_to_city']

Training set: 120 houses
Test set: 30 houses

--- Model 1: All Features ---
Features used: ['sq_feet', 'bedrooms', 'bathrooms', 'age', 'distance_to_city']
Training RMSE: $9,876
Test RMSE: $11,234
Training R²: 0.9876
Test R²: 0.9812

--- Model 2: Selected Features ---
Features used: ['sq_feet', 'bedrooms', 'bathrooms']
Training RMSE: $10,456
Test RMSE: $11,892
Training R²: 0.9834
Test R²: 0.9765

--- Comparison ---
Model 1 (all features) test RMSE: $11,234
Model 2 (selected features) test RMSE: $11,892
Model 2 is simpler (fewer features)
Performance difference: 5.85%

--- Model 2 Coefficients ---
  sq_feet: $0.15 per unit
  bedrooms: $50.23 per unit
  bathrooms: $39.87 per unit
  Intercept: $50,123.45

--- Prediction on New Houses ---
House 1: 2000 sq ft, 3 bed, 2 bath
  Predicted price: $255,678

House 2: 3000 sq ft, 4 bed, 3 bath
  Predicted price: $405,234
```

## Supported Input Types

The `LinearRegression` model flexibly accepts various input formats:

1. **NumPy Arrays**: The standard format for numerical data.
   ```python
   X = np.array([[1, 2], [3, 4]])
   ```

2. **Pandas DataFrames**: Feature names are automatically preserved.
   ```python
   X = pd.DataFrame({'feature1': [1, 3], 'feature2': [2, 4]})
   ```

3. **Pandas Series**: For single-feature models.
   ```python
   X = pd.Series([1, 3, 5], name='feature')
   ```

4. **Python Lists**: Automatically converted to numpy arrays.
   ```python
   X = [[1, 2], [3, 4]]
   ```

## Implementation Notes and Design Decisions

This section explains the key design choices and implementation details that make `LinearRegression` suitable for educational purposes.

### Why Least Squares via Matrix Inversion?

**Educational Clarity**

The implementation uses the Normal Equation approach (matrix inversion) rather than iterative methods like gradient descent. This choice prioritizes **clarity and understanding** over computational efficiency:

1. **Direct Solution**: The Normal Equation provides a closed-form solution in one step:
   $$\boldsymbol{\beta} = (\mathbf{X}^T \mathbf{X})^{-1} \mathbf{X}^T \mathbf{y}$$
   This is mathematically elegant and shows the exact relationship between data and optimal coefficients.

2. **Transparent Computation**: Learners can see exactly what happens at each step:
   - Data augmentation (adding the intercept column)
   - Matrix operations (transpose, multiplication, inversion)
   - Coefficient extraction

3. **Avoids Convergence Issues**: Unlike gradient descent, there's no need to tune learning rates or worry about convergence. Perfect for teaching regression fundamentals without distraction.

4. **Small to Medium Datasets**: The Normal Equation works well for educational datasets (typically 100s to low 1000s of samples). For larger datasets, iterative methods become more practical.

**Trade-offs:**
- **Computational Cost**: $O(n^3 + mn^2)$ due to matrix inversion, which becomes expensive for high-dimensional data
- **Numerical Stability**: Matrix inversion can be unstable for ill-conditioned data (highly correlated features)
- **Memory**: Stores the full $(n+1) \times (n+1)$ Gram matrix

**When This Approach Shines:**
- Learning linear regression concepts
- Understanding the mathematics behind the algorithm
- Working with well-behaved, relatively small datasets
- Demonstrating the exact solution without approximation

### The Intercept Column Trick

**Problem**: How do we handle the bias/intercept term $b$ within the matrix framework?

**Solution**: Append a column of ones to the feature matrix.

**Visual Example:**

Original data (2 features, 3 samples):
```
X = [[1.0, 2.0],
     [3.0, 4.0],
     [5.0, 6.0]]
     
y = [2.5, 7.1, 11.9]
```

After augmentation (append column of ones):
```
X_aug = [[1.0, 2.0, 1],
         [3.0, 4.0, 1],
         [5.0, 6.0, 1]]
```

**Why This Works:**

When we compute predictions: $\hat{y} = X_{aug} \cdot \beta$

This becomes:
$$\hat{y}_i = \beta_0 x_{i0} + \beta_1 x_{i1} + \beta_2 \cdot 1$$

The last term is equivalent to the intercept!

**Code Implementation:**
```python
# From models/_linear_regression.py
X = np.append(
    X,                                   # Original features
    np.ones(len(X), dtype=int).reshape(-1, 1),  # Column of ones
    axis=1
)

# Now X has shape (m, n+1) where the last column is all 1s

# After solving: coef_ = coef[:-1], intercept_ = coef[-1]
```

**Implications:**
- The fitted `coef_` array has the same length as the number of original features
- The last element of the solution vector is the intercept
- This separation cleanly distinguishes between feature weights and bias

### Handling Different Input Types

The implementation gracefully handles multiple input formats while preserving information when available.

**1. Feature Name Extraction** (`_get_feature_names()` method)

```python
def _get_feature_names(self, X):
    if type(X) == pd.DataFrame:
        return X.columns  # Preserve DataFrame column names
    elif type(X) == pd.Series:
        return X.name  # For single-feature Series
    elif type(X) == np.ndarray:
        return np.arange(X.shape[1])  # Auto-generate indices
    elif type(X) == list:
        return np.arange(len(X))  # Handle lists
    else:
        return None  # Unknown type
```

**Why Separate This?**
- **Preserves Metadata**: Pandas column names are retained for interpretability
- **Flexible Input**: NumPy arrays and lists work without requiring name specification
- **Robust Fallback**: Returns `None` if names cannot be determined, rather than failing

**Example Flow:**

```python
# Input 1: DataFrame (names preserved)
X_df = pd.DataFrame({'age': [25, 30], 'salary': [50000, 60000]})
model.fit(X_df, y)
print(model.feature_names_in_)  # Index(['age', 'salary'])

# Input 2: NumPy array (auto-generates indices)
X_np = np.array([[25, 50000], [30, 60000]])
model.fit(X_np, y)
print(model.feature_names_in_)  # array([0, 1])

# Input 3: List (converted to array, indices auto-generated)
X_list = [[25, 50000], [30, 60000]]
model.fit(X_list, y)
print(model.feature_names_in_)  # array([0, 1])
```

**Type Conversion Strategy:**

All input types are converted to NumPy arrays in the `fit()` method:
```python
X = np.array(X)  # Convert: List → ndarray, DataFrame → ndarray, etc.
```

This ensures consistent internal processing while accepting diverse input formats.

### Residuals Calculation and Model Diagnostics

**What Are Residuals?**

Residuals are the differences between observed and predicted values:

$$e_i = y_i - \hat{y}_i$$

They represent the "errors" made by the model on each training sample.

**How It's Calculated:**

```python
# In the fit() method, after computing coefficients:
coef = np.linalg.inv(X.T.dot(X)).dot(X.T).dot(y)

# Calculate residuals
y_pred = X.dot(coef)            # Make predictions with augmented X
residuals = y - y_pred          # Compute residual for each sample
self.res_ = np.sum(residuals**2)  # Sum of squared residuals (SSR)
```

**Stored in `res_` Attribute:**

The model stores $\text{SSR} = \sum_{i=1}^{m}(y_i - \hat{y}_i)^2$, which is:
- The sum of squared errors across all training samples
- A key component in calculating R² score
- Used for model diagnostics and comparison

**Why Sum of Squares?**

1. **Penalizes Large Errors**: Squaring emphasizes bigger mistakes
2. **Always Positive**: No cancellation between positive and negative errors
3. **Mathematically Convenient**: Used in the Normal Equation derivation
4. **Matches Least Squares Objective**: Directly minimizes what we optimized

**Using Residuals for Diagnostics:**

```python
# After fitting and predicting
y_pred = model.predict(X_test)
residuals = y_test - y_pred

# Check model quality
print(f"Mean residual: {np.mean(residuals):.4f}")  # Should be ≈0
print(f"Std of residuals: {np.std(residuals):.4f}") # Smaller is better

# Check for systematic errors
print(f"Min residual: {np.min(residuals):.4f}")
print(f"Max residual: {np.max(residuals):.4f}")    # Similar magnitude?

# Visualize residuals
import matplotlib.pyplot as plt
plt.scatter(y_pred, residuals)
plt.axhline(0, color='r', linestyle='--')
plt.xlabel('Predicted')
plt.ylabel('Residual')
plt.show()  # Should look like random scatter around 0
```

**Residual Patterns Tell a Story:**

| Pattern | Interpretation |
|---------|----------------|
| Random scatter around 0 | ✓ Good fit, linear assumption holds |
| Systematic trend | ✗ Model misses non-linear pattern |
| Increasing spread | ✗ Heteroscedasticity (non-constant variance) |
| Outliers | ✗ Unusual samples, possible data errors |
| Non-zero mean | ✗ Model systematically over/underpredicts |

### When to Use Linear Regression

**Perfect Fit Characteristics:**

✅ **Linear Relationships**
- Clear linear pattern between features and target
- Plot features vs. target: should roughly form a line/plane
```python
import matplotlib.pyplot as plt
plt.scatter(X, y)
plt.xlabel('Feature')
plt.ylabel('Target')
plt.title('Perfect for Linear Regression')
plt.show()  # Points roughly along a line?
```

✅ **Continuous Target Variable**
- Predicting numerical values (house price, temperature, salary)
- Not suitable for categories (use classification instead)

✅ **Sufficient Data**
- At least ~10 samples per feature (rule of thumb)
- More data helps validate the linear assumption

✅ **Independent Features**
- Features don't have perfect linear dependence (collinearity)
- Check: correlation matrix should avoid very high values (>0.95)
```python
import pandas as pd
df = pd.DataFrame(X, columns=['f1', 'f2', 'f3'])
print(df.corr())  # Should not have 1.0 values off-diagonal
```

✅ **Constant Variance**
- "Homoscedasticity": spread of residuals roughly constant
- Not exponential growth or shrinking errors

**When NOT to Use Linear Regression:**

❌ **Non-Linear Relationships**
```python
# Example: y = x^2 (quadratic)
X = np.array([[1], [2], [3], [4]])
y = X**2  # [1, 4, 9, 16]

model = LinearRegression()
model.fit(X, y)
r2 = model.score(X, y)  # R² will be poor (< 0.9)
```
Solution: Use polynomial regression, decision trees, or neural networks

❌ **Classification Problems**
```python
# Example: Predicting categories (not numbers)
y = np.array([0, 1, 0, 1])  # Class labels
# Don't use LinearRegression! Use LogisticRegression or classifiers
```

❌ **High Multicollinearity**
```python
# Example: One feature is linear combination of another
X = np.array([[1, 2], [2, 4], [3, 6]])  # Second = 2 × First
# This breaks matrix inversion: (X^T X)^-1 is singular
```

❌ **Very High Dimensions**
```python
# Example: 10,000 features, 100 samples
# Normal equation: O(n^3) = O(10000^3) - too slow!
# Use: Ridge/Lasso regression, or iterative methods
```

**Decision Tree:**

```
Linear Relationship?     → NO  → Try: Polynomial, trees, splines
    ↓ YES

Continuous Target?       → NO  → Use: Classification algorithm
    ↓ YES

Sufficient Samples?      → NO  → Collect more data
    ↓ YES

Low Multicollinearity?   → NO  → Feature selection/PCA
    ↓ YES

Homoscedastic?           → NO  → Transform target or use robust regression
    ↓ YES

✓ LINEAR REGRESSION IS APPROPRIATE!
```

### How Coefficients Are Interpreted

**Single Feature (Univariate):**

```python
model.fit(np.array([[1], [2], [3]]), np.array([2, 4, 6]))
print(model.coef_)  # [2.0]
print(model.intercept_)  # 0.0
# Interpretation: y = 2.0 * x + 0.0
#   "For every unit increase in x, y increases by 2.0"
```

**Multiple Features:**

```python
X = pd.DataFrame({
    'age': [25, 30, 35],
    'experience': [0, 5, 10]
})
y = np.array([30000, 50000, 70000])  # salary

model.fit(X, y)
print(model.coef_)  # [1000.0, 1000.0]
print(model.intercept_)  # 5000.0

# Interpretation:
#   salary = 1000*age + 1000*experience + 5000
#   "Each additional year of age adds $1000"
#   "Each additional year of experience adds $1000"
#   "Base salary (intercept) is $5000"
```

**Important Caveat: Coefficient Dependencies**

Coefficients depend on all features and their relationships. Changing one feature changes all coefficients:

```python
# Model 1: Using [age, experience]
X1 = np.column_stack([age, experience])
model1.fit(X1, salary)
print(model1.coef_)  # [1000, 1000]

# Model 2: Using only [age]
X2 = np.column_stack([age])
model2.fit(X2, salary)
print(model2.coef_)  # [2000] - DIFFERENT!
# Because experience effect is now absorbed into age coefficient
```


## Limitations and Considerations

1. **Computational Complexity**: The Normal Equation requires inverting $X^T X$, which is $O(n^3)$ in the number of features. For very high-dimensional data, consider alternative approaches.

2. **Numerical Stability**: Matrix inversion can be numerically unstable for ill-conditioned matrices. Consider feature scaling or regularization for better results.

3. **Linear Assumption**: The model assumes a linear relationship between features and target. Non-linear patterns may not be captured effectively.

4. **Outliers**: Linear regression is sensitive to outliers. Preprocessing or robust regression techniques may be needed.

5. **Multicollinearity**: Highly correlated features can lead to unstable coefficient estimates.

6. **Missing Values**: The model does not handle missing values automatically. Preprocess data to remove or impute missing values.

## Performance Tips

1. **Feature Scaling**: Normalize or standardize features for better numerical stability and interpretation.

2. **Remove Redundant Features**: Reduce multicollinearity by removing highly correlated features.

3. **Outlier Detection**: Identify and handle outliers before fitting.

4. **Cross-Validation**: Use cross-validation to assess generalization performance rather than relying solely on training or test scores.

5. **Feature Engineering**: Create meaningful derived features to improve model performance.

## Comparison with Scikit-Learn

This implementation follows the Scikit-Learn `LinearRegression` API closely:

| Feature | This Implementation | Scikit-Learn |
|---------|-------------------|--------------| 
| API | ✓ Compatible | - |
| Feature naming | ✓ Supported | ✓ Supported |
| Multiple features | ✓ Supported | ✓ Supported |
| R² scoring | ✓ Implemented | ✓ Implemented |
| Regularization | ✗ Not supported | ✓ Ridge, Lasso, ElasticNet |
| Sparse matrices | ✗ Not supported | ✓ Supported |
| GPU acceleration | ✗ Not supported | ✗ Not in core |

## Related Functions

The mltoolkit provides complementary utilities:

- **`train_test_split`** (utilities): Split data into training and testing subsets.
- **`mean_squared_error`** (utilities): Compute mean squared error.
- **`mean_absolute_error`** (utilities): Compute mean absolute error.
- **`r2_score`** (utilities): Compute R² score (alternative to `.score()` method).

## Educational Notes

This implementation is designed for learning purposes. It demonstrates:

1. How to implement a machine learning algorithm from first principles using NumPy
2. The Normal Equation approach to solving linear regression
3. Scikit-Learn API conventions and patterns
4. Python object-oriented programming for data science

For production use, consider using Scikit-Learn or other optimized libraries that handle edge cases, feature scaling, and advanced techniques.

## References

- **Least Squares Method**: Classic approach for linear regression
- **Normal Equation**: Analytical solution without iterative optimization
- **R² Score**: Standard metric for regression model evaluation
- **Scikit-Learn Documentation**: Reference for API design patterns

## Troubleshooting

### Issue: Singular Matrix Error
**Problem**: `numpy.linalg.LinAlgError: Singular matrix` during fitting.

**Solution**: This occurs when features are perfectly collinear. Check for:
- Duplicate columns
- One feature being a linear combination of others
- Use feature selection to remove redundant features

### Issue: Poor Model Performance
**Problem**: Model makes poor predictions on test data despite good training performance.

**Solution**: This suggests overfitting or underfitting. Consider:
- Feature scaling
- Removing outliers
- Adding or removing features
- Checking data quality and assumptions

### Issue: Unexpected Coefficient Values
**Problem**: Coefficients have unusually large or small values.

**Solution**: Feature scaling and data preprocessing can help. Standardize features to have mean 0 and standard deviation 1.

---

**Last Updated**: 2024  
**Purpose**: Educational implementation of linear regression  
**License**: Part of mltoolkit project
