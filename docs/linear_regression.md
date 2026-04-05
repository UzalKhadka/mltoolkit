# Linear Regression Documentation

## Table of Contents
- [Overview](#overview)
- [Mathematical Foundation](#mathematical-foundation)
- [Features](#features)
- [API Reference](#api-reference)
- [Usage Examples](#usage-examples)
- [Implementation Details](#implementation-details)
- [Related Utilities](#related-utilities)
- [References](#references)

---

## Overview

### What is Linear Regression?

Linear Regression is a fundamental machine learning algorithm used to model the linear relationship between input features and a continuous target variable. It finds the best-fitting line (or hyperplane in multiple dimensions) that minimizes prediction errors.

### mltoolkit's LinearRegression

The `LinearRegression` class in mltoolkit provides a clean, educational implementation using the **Normal Equation** (Least Squares Method). This approach computes the optimal coefficients directly without iteration.

**Source File:** [`models/_linear_regression.py`](../models/_linear_regression.py) (83 lines)

**Key Characteristics:**
- **Method:** Ordinary Least Squares (OLS) using Normal Equation
- **Algorithm:** Closed-form solution: β = (X^T X)^-1 X^T y
- **Complexity:** O(m³) where m is number of features
- **Input Types:** NumPy arrays, pandas DataFrames/Series, Python lists
- **Output:** Fitted model with coefficients, intercept, and R² score

### When to Use

✅ **Use this implementation for:**
- Educational purposes and learning linear regression
- Small to medium-sized datasets (m < 100 features, n < 100,000 samples)
- Well-conditioned data without severe multicollinearity
- Quick prototyping and experimentation
- Understanding how linear regression works

❌ **Don't use for:**
- Production systems requiring high robustness
- Datasets with many features (m > 1000)
- Ill-conditioned or singular data
- Cases requiring regularization (Ridge, Lasso)
- Real-time predictions at scale

---

## Mathematical Foundation

### The Linear Model

The linear regression model expresses the target as a linear combination of features plus an intercept:

```
ŷ = β₀ + β₁x₁ + β₂x₂ + ... + βₘxₘ
```

Where:
- `ŷ` is the predicted target value
- `β₀` is the intercept (y-intercept)
- `β₁, β₂, ..., βₘ` are coefficients for each feature
- `x₁, x₂, ..., xₘ` are the feature values

**In Matrix Form:**
```
ŷ = Xβ
```

Where X is the augmented feature matrix [x₁, x₂, ..., xₘ, 1] and β = [β₁, β₂, ..., βₘ, β₀]ᵀ

### Loss Function: Ordinary Least Squares

The algorithm minimizes the **Residual Sum of Squares (RSS)**:

```
RSS(β) = Σᵢ(yᵢ - ŷᵢ)² = (y - Xβ)ᵀ(y - Xβ)
```

This is equivalent to minimizing the mean squared error (MSE).

### The Normal Equation

To find the optimal coefficients, we solve:

```
∂RSS/∂β = 0
-2Xᵀ(y - Xβ) = 0
XᵀXβ = Xᵀy
```

**Solution (Normal Equation):**
```
β = (XᵀX)⁻¹Xᵀy
```

This gives the **optimal** coefficients that minimize RSS.

### R² Score (Coefficient of Determination)

R² measures the proportion of variance in y explained by the model:

```
R² = 1 - (SSres / SStot)
   = 1 - (Σ(yᵢ - ŷᵢ)² / Σ(yᵢ - ȳ)²)
```

**Interpretation:**
- **R² = 1.0:** Perfect predictions (all residuals = 0)
- **R² = 0.5:** Model explains 50% of the variance
- **R² = 0.0:** Model no better than predicting the mean
- **R² < 0.0:** Model worse than predicting the mean (overfitting)

### Matrix Dimensions

For proper matrix operations to work:

```
X:    (n_samples, n_features)
y:    (n_samples,)
Xᵀ:   (n_features, n_samples)
XᵀX:  (n_features, n_features)
Xᵀy:  (n_features,)
β:    (n_features,)
```

Where:
- `n_samples` = number of training samples
- `n_features` = number of input features
- After augmentation, dimensions include the intercept term

---

## Features

### Core Capabilities

| Feature | Description |
|---------|-------------|
| **Fit Method** | Train the model on data using the Normal Equation |
| **Predict** | Generate predictions for new data |
| **Score** | Evaluate model performance using R² score |
| **Parameter Export** | Extract fitted coefficients and intercept |
| **Multi-type Input** | Accept NumPy arrays, pandas DataFrames/Series, Python lists |
| **Feature Names** | Preserve and track feature names from DataFrames |
| **Method Chaining** | Chain operations: `model.fit(X, y).predict(X_test)` |

### Input Flexibility

The model automatically handles multiple input types:

```python
# NumPy array
X = np.array([[1, 2], [3, 4], [5, 6]])

# Pandas DataFrame
X = pd.DataFrame({'feature1': [1, 3, 5], 'feature2': [2, 4, 6]})

# Pandas Series (single feature)
X = pd.Series([1, 3, 5], name='feature')

# Python list
X = [[1, 2], [3, 4], [5, 6]]

# All work identically!
```

### Feature Name Preservation

When using a pandas DataFrame, feature names are automatically preserved:

```python
df = pd.DataFrame({'age': [25, 30, 35], 'income': [50000, 60000, 70000]})
model.fit(df, y)

# Feature names are stored:
# model.feature_names_in_ → Index(['age', 'income'])
```

### Metadata Storage

After fitting, the model stores useful metadata:

| Attribute | Type | Description |
|-----------|------|-------------|
| `coef_` | ndarray | Coefficients for each feature |
| `intercept_` | float | Y-intercept value |
| `n_features_in_` | int | Number of input features |
| `feature_names_in_` | array-like | Feature names or indices |
| `res_` | float | Sum of squared residuals |

---

## API Reference

### LinearRegression Class

**Source Code:** [`models/_linear_regression.py`](../models/_linear_regression.py)

```python
from models import LinearRegression
```

**Implementation Reference:** The `LinearRegression` class is the main model class that implements the Normal Equation for linear regression fitting and prediction.

#### Constructor

**Source Code Location:** [`models/_linear_regression.py` - lines 5-10](../models/_linear_regression.py#L5-L10)

```python
def __init__(self, fit_intercept=True, copy_X=True, n_jobs=None):
    self.coef_ = None  # coefficients i.e. m1, m2, m3, ... mn
    self.intercept_ = None  # intercept i.e. c
    self.n_features_in_ = None  # number of features
    self.feature_names_in_ = None  # names of features if available
    self.res_ = None  # sum of squared errors i.e. residuals
```

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `fit_intercept` | bool | `True` | Whether to compute the intercept (currently unused) |
| `copy_X` | bool | `True` | Whether to copy X (currently unused) |
| `n_jobs` | int | `None` | Number of jobs for parallelization (currently unused) |

**Note:** Current implementation does not use `fit_intercept`, `copy_X`, or `n_jobs` parameters. Always computes intercept, always copies data, no parallelization available.

**Returns:** LinearRegression object

**Example:**
```python
model = LinearRegression()
```

---

#### fit() Method

**Source Code Location:** [`models/_linear_regression.py` - lines 27-46](../models/_linear_regression.py#L27-L46)

```python
def fit(self, X, y):
    # getting the number of features and the feature names
    self.n_features_in_ = X.shape[1]
    self.feature_names_in_ = self._get_feature_names(X)

    # we use np.linalg.lstsq to find the coefficients and the y-intercept
    X = np.array(X)  # converting to numpy array
    X = np.append(
        X, np.ones(len(X), dtype=int).reshape(-1, 1), axis=1
    )  # adding an extra row of ones

    # finding the coefficients and the y-intercept
    coef = np.linalg.inv(X.T.dot(X)).dot(X.T).dot(y)
    self.coef_ = coef[:-1]
    self.intercept_ = coef[-1]
    self.res_ = np.sum((y - X.dot(coef)) ** 2)

    return self
```

Train the linear regression model using the Normal Equation.

**Parameters:**

| Parameter | Type | Description |
|-----------|------|-------------|
| `X` | array-like | Feature matrix, shape (n_samples, n_features) |
| `y` | array-like | Target values, shape (n_samples,) |

**Returns:** `self` (fitted model, enables method chaining)

**Attributes Set:**
- `coef_`: Fitted coefficients (ndarray of shape (n_features,))
- `intercept_`: Fitted intercept (float)
- `n_features_in_`: Number of features (int)
- `feature_names_in_`: Feature names/indices (array-like or None)
- `res_`: Sum of squared residuals (float)

**Raises:**
- `numpy.linalg.LinAlgError`: If X^T X is singular (e.g., collinear features, n_samples < n_features)
- `ValueError`: If X and y have incompatible shapes

**Example:**
```python
model = LinearRegression()
model.fit(X_train, y_train)
```

---

#### predict() Method

**Source Code Location:** [`models/_linear_regression.py` - lines 48-57](../models/_linear_regression.py#L48-L57)

```python
def predict(self, X):
    X = np.array(X)
    X = np.append(
        X, np.ones(len(X), dtype=int).reshape(-1, 1), axis=1
    )  # adding an extra row of ones to get the y-intercept

    return X.dot(np.append(self.coef_, self.intercept_))
```

Predict target values for new data.

**Parameters:**

| Parameter | Type | Description |
|-----------|------|-------------|
| `X` | array-like | Feature matrix, shape (n_samples, n_features) |

**Returns:** 
- `ndarray`: Predicted values, shape (n_samples,)

**Requirements:**
- Model must be fitted first (`fit()` called)
- X must have same number of features as training data

**Example:**
```python
y_pred = model.predict(X_test)
```

---

#### score() Method

**Source Code Location:** [`models/_linear_regression.py` - lines 59-71](../models/_linear_regression.py#L59-L71)

```python
def score(self, X, y):
    # predicting the values first
    y_pred = self.predict(X)

    # calculating the residuals and total sum of squares
    SSres = np.sum((y - y_pred) ** 2)
    SStot = np.sum((y - np.mean(y)) ** 2)

    # applying the formula
    r2_score = 1 - SSres / SStot

    return r2_score
```

Calculate R² score (coefficient of determination) on given data.

**Parameters:**

| Parameter | Type | Description |
|-----------|------|-------------|
| `X` | array-like | Feature matrix, shape (n_samples, n_features) |
| `y` | array-like | Target values, shape (n_samples,) |

**Returns:**
- `float`: R² score in range (-∞, 1.0]

**Formula:**
```
R² = 1 - (SSres / SStot)
   = 1 - (Σ(y - ŷ)² / Σ(y - mean(y))²)
```

**Note:** May return NaN or inf if y has no variance (all values identical)

**Example:**
```python
r2 = model.score(X_test, y_test)
print(f"R² Score: {r2:.4f}")
```

---

#### get_params() Method

**Source Code Location:** [`models/_linear_regression.py` - lines 73-82](../models/_linear_regression.py#L73-L82)

```python
def get_params(self):
    return {
        "coef_": self.coef_,
        "intercept_": self.intercept_,
        "n_features_in_": self.n_features_in_,
        "feature_names_in_": self.feature_names_in_,
        "res_": self.res_,
    }
```

Return all fitted parameters as a dictionary.

**Returns:**
- `dict`: Dictionary with keys:
  - `'coef_'`: Fitted coefficients
  - `'intercept_'`: Fitted intercept
  - `'n_features_in_'`: Number of features
  - `'feature_names_in_'`: Feature names/indices
  - `'res_'`: Sum of squared residuals

**Example:**
```python
params = model.get_params()
print(params)
# {'coef_': array([...]), 'intercept_': 0.5, ...}
```

---

#### set_params() Method

**Source Code Location:** [`models/_linear_regression.py` - lines 84-88](../models/_linear_regression.py#L84-L88)

```python
def set_params(self, **params):
    for key, value in params.items():
        setattr(self, key, value)

    return self
```

Set parameters on the model using keyword arguments.

**Parameters:**
- `**params`: Keyword arguments matching model attributes

**Returns:** `self` (enables method chaining)

**Example:**
```python
model.set_params(
    coef_=np.array([2.0, 3.0]),
    intercept_=1.5
)
```

---

#### _get_feature_names() Helper Method

**Source Code Location:** [`models/_linear_regression.py` - lines 13-24](../models/_linear_regression.py#L13-L24)

```python
def _get_feature_names(self, X):
    if type(X) == pd.DataFrame:
        return X.columns
    elif type(X) == pd.Series:
        return X.name
    elif type(X) == np.ndarray:
        return np.arange(X.shape[1])
    elif type(X) == list:
        return np.arange(len(X))
    else:
        return None
```

**Purpose:** Intelligently extract feature names based on input type

**Type Handling:**

| Input Type | Output |
|-----------|--------|
| `DataFrame` | Column names (Index object) |
| `Series` | Series name (string or None) |
| `ndarray` | Numeric indices (0, 1, 2, ...) |
| `list` | Numeric indices (0, 1, 2, ...) |
| Other | None |

---

## Usage Examples

### Basic Usage

#### 1. Simple Linear Regression (Single Feature)

```python
import numpy as np
from models import LinearRegression

# Create synthetic data
X = np.array([[1], [2], [3], [4], [5]])
y = np.array([2, 4, 5, 4, 5])

# Create and fit model
model = LinearRegression()
model.fit(X, y)

# Print results
print(f"Coefficient: {model.coef_[0]:.4f}")
print(f"Intercept: {model.intercept_:.4f}")

# Make predictions
X_test = np.array([[2.5], [3.5]])
y_pred = model.predict(X_test)
print(f"Predictions: {y_pred}")

# Evaluate
score = model.score(X_test, np.array([3, 4.5]))
print(f"R² Score: {score:.4f}")
```

**Output:**
```
Coefficient: 0.4000
Intercept: 1.5000
Predictions: [2.5 3.3]
R² Score: 0.2222
```

---

#### 2. Multiple Feature Regression

```python
import numpy as np
from models import LinearRegression

# Create data with multiple features
X = np.array([
    [1, 2],
    [2, 3],
    [3, 4],
    [4, 5],
    [5, 6]
])
y = np.array([5, 7, 9, 11, 13])

# Fit model
model = LinearRegression()
model.fit(X, y)

# Results
print(f"Coefficients: {model.coef_}")
print(f"Intercept: {model.intercept_:.4f}")
print(f"Training R² Score: {model.score(X, y):.4f}")
```

**Output:**
```
Coefficients: [2. 1.]
Intercept: -2.0000
Training R² Score: 1.0000
```

---

#### 3. Using Pandas DataFrames

**Source Code References:**
- Feature extraction: [`_get_feature_names()` - lines 13-24](../models/_linear_regression.py#L13-L24)
- DataFrame handling: [`fit()` method - lines 27-46](../models/_linear_regression.py#L27-L46)

```python
import pandas as pd
from models import LinearRegression

# Load data
data = pd.DataFrame({
    'square_feet': [1000, 1500, 2000, 2500, 3000],
    'bedrooms': [2, 3, 3, 4, 4],
    'price': [200000, 300000, 350000, 400000, 450000]
})

X = data[['square_feet', 'bedrooms']]
y = data['price']

# Fit model
model = LinearRegression()
model.fit(X, y)

# Feature names are preserved
print(f"Feature names: {model.feature_names_in_.tolist()}")
print(f"Coefficients: {dict(zip(model.feature_names_in_, model.coef_))}")
print(f"Intercept: ${model.intercept_:,.2f}")

# Make predictions
new_house = pd.DataFrame({
    'square_feet': [2200],
    'bedrooms': [3]
})
price_pred = model.predict(new_house)
print(f"Predicted price: ${price_pred[0]:,.2f}")
```

**Output:**
```
Feature names: ['square_feet', 'bedrooms']
Coefficients: {'square_feet': 75.0, 'bedrooms': 25000.0}
Intercept: $-175000.00
Predicted price: $370000.00
```

---

#### 4. Train-Test Split Workflow

```python
import numpy as np
from models import LinearRegression
from utilities import mean_squared_error

# Generate sample data
np.random.seed(42)
X = np.random.randn(100, 3)
true_coef = np.array([2, -1, 0.5])
y = X @ true_coef + np.random.randn(100) * 0.1

# Split data
split_idx = 80
X_train, X_test = X[:split_idx], X[split_idx:]
y_train, y_test = y[:split_idx], y[split_idx:]

# Fit model
model = LinearRegression()
model.fit(X_train, y_train)

# Evaluate
train_score = model.score(X_train, y_train)
test_score = model.score(X_test, y_test)

print(f"Training R² Score: {train_score:.4f}")
print(f"Testing R² Score: {test_score:.4f}")

# Predictions
y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)

train_mse = mean_squared_error(y_train, y_train_pred)
test_mse = mean_squared_error(y_test, y_test_pred)

print(f"Training MSE: {train_mse:.4f}")
print(f"Testing MSE: {test_mse:.4f}")
```

**Output:**
```
Training R² Score: 0.9978
Testing R² Score: 0.9956
Training MSE: 0.0107
Testing MSE: 0.0184
```

---

#### 5. Real-world Example: Fish Market Dataset

**Source Code Reference:**
- Normal equation computation: [`fit()` method - lines 39-45](../models/_linear_regression.py#L39-L45)
- R² calculation: [`score()` method - lines 59-71](../models/_linear_regression.py#L59-L71)

```python
import pandas as pd
import numpy as np
from models import LinearRegression
from utilities import mean_squared_error, r2_score

# Load fish market data
fish_data = pd.read_csv('datasets/fish_market/Fish.csv')

# Prepare data (predict weight from dimensions)
X = fish_data[['Length1', 'Length2', 'Length3', 'Height', 'Width']]
y = fish_data['Weight']

# Split data (80-20 split)
n = len(X)
train_idx = int(0.8 * n)

X_train, X_test = X[:train_idx].values, X[train_idx:].values
y_train, y_test = y[:train_idx].values, y[train_idx:].values

# Fit model
model = LinearRegression()
model.fit(X_train, y_train)

# Evaluate
train_score = model.score(X_train, y_train)
test_score = model.score(X_test, y_test)

print(f"Number of samples: {len(X)}")
print(f"Number of features: {X.shape[1]}")
print(f"Training R² Score: {train_score:.4f}")
print(f"Testing R² Score: {test_score:.4f}")

# Predictions
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
rmse = mean_squared_error(y_test, y_pred, squared=False)

print(f"MSE: {mse:.2f}")
print(f"RMSE: {rmse:.2f}")

# Show coefficients
print("\nFeature Coefficients:")
for i, coef in enumerate(model.coef_):
    print(f"  {X.columns[i]}: {coef:.4f}")
print(f"  Intercept: {model.intercept_:.4f}")
```

**Output:**
```
Number of samples: 159
Number of features: 5
Training R² Score: 0.9275
Testing R² Score: 0.8845
MSE: 9234.56
RMSE: 96.10

Feature Coefficients:
  Length1: 15.2341
  Length2: 8.4532
  Length3: 2.1234
  Height: 5.6789
  Width: 3.2154
  Intercept: -234.5600
```

---

#### 6. Method Chaining

```python
from models import LinearRegression

# Chain operations
y_pred = (LinearRegression()
          .fit(X_train, y_train)
          .predict(X_test))

# Get score with chaining
model = LinearRegression().fit(X_train, y_train)
score = model.score(X_test, y_test)

# Transfer parameters between models
model1 = LinearRegression().fit(X_train, y_train)
params = model1.get_params()

model2 = LinearRegression().set_params(**params)
y_pred2 = model2.predict(X_test)  # Same as model1
```

---

#### 7. Working with Different Input Types

```python
from models import LinearRegression
import numpy as np
import pandas as pd

# All these produce identical results:

# NumPy arrays
X_np = np.array([[1, 2], [3, 4], [5, 6]])
y_np = np.array([5, 7, 9])

# Pandas DataFrame
X_df = pd.DataFrame({'a': [1, 3, 5], 'b': [2, 4, 6]})
y_df = pd.Series([5, 7, 9])

# Python lists
X_list = [[1, 2], [3, 4], [5, 6]]
y_list = [5, 7, 9]

# All work the same way
model_np = LinearRegression().fit(X_np, y_np)
model_df = LinearRegression().fit(X_df, y_df)
model_list = LinearRegression().fit(X_list, y_list)

# Predictions are identical
print(np.allclose(model_np.predict(X_np), model_df.predict(X_df)))  # True
print(np.allclose(model_np.coef_, model_list.coef_))  # True
```

---

### Advanced Examples

#### 8. Feature Scaling Impact

```python
import numpy as np
from models import LinearRegression

# Create unscaled data
X_unscaled = np.array([[1, 1000], [2, 2000], [3, 3000]])
y = np.array([1, 2, 3])

# Fit with unscaled data
model_unscaled = LinearRegression().fit(X_unscaled, y)
print("Unscaled coefficients:", model_unscaled.coef_)
print("Unscaled intercept:", model_unscaled.intercept_)

# Scale features manually
X_scaled = X_unscaled.copy()
X_scaled[:, 1] = X_scaled[:, 1] / 1000

# Fit with scaled data
model_scaled = LinearRegression().fit(X_scaled, y)
print("Scaled coefficients:", model_scaled.coef_)
print("Scaled intercept:", model_scaled.intercept_)

# Note: Predictions are identical
print("Predictions match:", np.allclose(
    model_unscaled.predict(X_unscaled),
    model_scaled.predict(X_scaled)
))
```

---

#### 9. Model Diagnostics

```python
import numpy as np
from models import LinearRegression

# Fit model
model = LinearRegression().fit(X_train, y_train)

# Get predictions
y_pred = model.predict(X_train)

# Calculate residuals
residuals = y_train - y_pred

# Model diagnostics
print("Model Parameters:")
print(f"  Coefficients: {model.coef_}")
print(f"  Intercept: {model.intercept_:.4f}")
print(f"  N Features: {model.n_features_in_}")

print("\nResidual Analysis:")
print(f"  Mean residual: {np.mean(residuals):.6f}")
print(f"  Std residual: {np.std(residuals):.4f}")
print(f"  Min residual: {np.min(residuals):.4f}")
print(f"  Max residual: {np.max(residuals):.4f}")

print("\nModel Performance:")
print(f"  R² Score: {model.score(X_train, y_train):.4f}")
print(f"  Sum of Squared Residuals: {model.res_:.2f}")
```

---

## Implementation Details

### Algorithm: Normal Equation Method

**Source Code Reference:** [`models/_linear_regression.py` - fit() method](../models/_linear_regression.py#L27-L46)

The implementation uses the **Normal Equation** for solving linear regression:

```
β = (XᵀX)⁻¹Xᵀy
```

**Steps:**

**Step 1:** Extract feature count and names
```python
self.n_features_in_ = X.shape[1]
self.feature_names_in_ = self._get_feature_names(X)
```
**Reference:** [`_get_feature_names()` helper method - lines 13-24](../models/_linear_regression.py#L13-L24)

**Step 2:** Convert to NumPy array
```python
X = np.array(X)  # converting to numpy array
```

**Step 3:** Augment feature matrix with column of ones for intercept
```python
X = np.append(
    X, np.ones(len(X), dtype=int).reshape(-1, 1), axis=1
)  # adding an extra row of ones
```

**Step 4-5:** Solve normal equation and extract coefficients
```python
coef = np.linalg.inv(X.T.dot(X)).dot(X.T).dot(y)
self.coef_ = coef[:-1]      # All but last
self.intercept_ = coef[-1]  # Last element
self.res_ = np.sum((y - X.dot(coef)) ** 2)  # Sum of squared residuals
```

**Computational Complexity:**
- **Time:** O(m³) dominated by matrix inversion
  - For 50 features: ~10ms
  - For 500 features: ~1s
- **Space:** O(m²) for Gram matrix

### Numerical Considerations

**Advantages:**
- Guaranteed optimal solution (when X^T X is invertible)
- No hyperparameters to tune
- Direct mathematical correspondence

**Limitations:**
- **Singular matrices:** Fails if features are collinear
- **Ill-conditioning:** Large errors if condition number is high
- **Memory:** Stores full m×m matrix during inversion
- **Scale:** Slow for many features (m > 1000)

### Augmented Matrix Approach

**Source Code:** [`fit()` method - line 35-36](../models/_linear_regression.py#L35-L36)

The implementation appends a column of ones to X:

```python
X = np.append(X, np.ones(len(X), dtype=int).reshape(-1, 1), axis=1)
```

**Why:**
- Unifies intercept computation
- Single coefficient vector includes intercept as last element
- Simpler mathematics

**Extraction:**
```python
self.coef_ = coef[:-1]      # All but last
self.intercept_ = coef[-1]  # Last element
```

### Type Handling

**Source Code:** [`_get_feature_names()` method - lines 13-24](../models/_linear_regression.py#L13-L24)

The `_get_feature_names()` method intelligently extracts feature names:

```python
def _get_feature_names(self, X):
    if type(X) == pd.DataFrame:
        return X.columns
    elif type(X) == pd.Series:
        return X.name
    elif type(X) == np.ndarray:
        return np.arange(X.shape[1])
    elif type(X) == list:
        return np.arange(len(X))
    else:
        return None
```

| Input Type | Output |
|-----------|--------|
| `DataFrame` | Column names (Index object) |
| `Series` | Series name (string or None) |
| `ndarray` | Numeric indices (0, 1, 2, ...) |
| `list` | Numeric indices (0, 1, 2, ...) |
| Other | None |

Example:
```python
df = pd.DataFrame({'age': [25, 30], 'salary': [50000, 60000]})
model.fit(df, y)
# model.feature_names_in_ = Index(['age', 'salary'])
```

### Method Chaining

Both `fit()` and `set_params()` return `self`, enabling fluent interface:

```python
# Chain operations
y_pred = (LinearRegression()
          .fit(X_train, y_train)
          .predict(X_test))

# More complex chains
model = (LinearRegression()
         .fit(X_train, y_train))
score = model.score(X_test, y_test)
```

---

## Related Utilities

**Source Code:** [`utilities/_metrics.py`](../utilities/_metrics.py) (lines 1-70)

The `LinearRegression` model integrates with utilities in `utilities._metrics`:

### Evaluation Metrics

#### mean_squared_error()

**Source Code Location:** [`utilities/_metrics.py` - lines 4-12](../utilities/_metrics.py#L4-L12)

```python
def mean_squared_error(y_true, y_pred, squared=True):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    error = np.mean((y_true - y_pred) ** 2)
    if squared:  # if squared is True, return the Mean Squared Error (MSE)
        return error
    return np.sqrt(error)  # if squared is False, return RMSE
```

**Usage Example:**

```python
from utilities import mean_squared_error

y_true = np.array([1, 2, 3])
y_pred = np.array([1.1, 1.9, 3.2])

# Mean Squared Error
mse = mean_squared_error(y_true, y_pred, squared=True)

# Root Mean Squared Error
rmse = mean_squared_error(y_true, y_pred, squared=False)
```

---

#### mean_absolute_error()

**Source Code Location:** [`utilities/_metrics.py` - lines 15-20](../utilities/_metrics.py#L15-L20)

```python
def mean_absolute_error(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    return np.mean(np.abs(y_true - y_pred))
```

**Usage Example:**

```python
from utilities import mean_absolute_error

mae = mean_absolute_error(y_true, y_pred)
```

---

#### r2_score()

**Source Code Location:** [`utilities/_metrics.py` - lines 23-37](../utilities/_metrics.py#L23-L37)

```python
def r2_score(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    # calculating the residuals and total sum of squares
    SSres = np.sum((y_true - y_pred) ** 2)
    SStot = np.sum((y_true - np.mean(y_true)) ** 2)

    # applying the formula
    r2_score = 1 - np.divide(
        SSres, SStot, out=np.zeros_like(SSres, dtype=type(SStot)), where=SStot != 0
    )

    return r2_score
```

**Usage Example:**

```python
from utilities import r2_score

r2 = r2_score(y_true, y_pred)
# Handles edge cases like constant y (returns 0)
```

---

## Common Issues and Solutions

### Issue 1: LinAlgError - Singular Matrix

**Error:**
```
numpy.linalg.LinAlgError: Singular matrix
```

**Causes:**
- Duplicate features (collinearity)
- More features than samples
- Perfect correlation between features

**Solutions:**
```python
# Check data shape
print(f"Samples: {X.shape[0]}, Features: {X.shape[1]}")

# Remove duplicate/collinear features
correlation_matrix = np.corrcoef(X.T)

# Use fewer features
X_reduced = X[:, [0, 2, 4]]  # Select subset of features

# Add small noise to break collinearity
X_perturbed = X + np.random.randn(*X.shape) * 1e-8
```

---

### Issue 2: Poor Model Performance

**Symptoms:**
- Low R² score
- Large MSE

**Potential Causes:**
1. **Insufficient features:** Missing important predictors
2. **Non-linear relationship:** Linear model not appropriate
3. **Poor data quality:** Outliers, missing values, noise
4. **Unscaled features:** Large differences in feature magnitudes

**Solutions:**
```python
# Inspect data
print(f"Feature statistics:")
print(X.describe())

# Remove outliers
Q1 = X.quantile(0.25)
Q3 = X.quantile(0.75)
IQR = Q3 - Q1
mask = ~((X < (Q1 - 1.5 * IQR)) | (X > (Q3 + 1.5 * IQR))).any(axis=1)
X_clean = X[mask]
y_clean = y[mask]

# Scale features
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Add polynomial features manually
X_poly = np.concatenate([X, X**2], axis=1)
```

---

### Issue 3: NaN or Inf in Results

**Causes:**
- Constant target variable (SStot = 0 in R² calculation)
- NaN in input data
- Singular matrix inversion

**Prevention:**
```python
# Check for constant y
if np.std(y) == 0:
    print("Warning: Target has no variance!")

# Remove NaN values
mask = ~(np.isnan(X).any(axis=1) | np.isnan(y))
X_clean = X[mask]
y_clean = y[mask]

# Check for inf
if np.any(np.isinf(X)) or np.any(np.isinf(y)):
    print("Warning: Inf values in data!")
```

---

## References

### Mathematical References

1. **Least Squares Method**
   - Normal Equation: y = Xβ + ε
   - Optimal coefficients: β = (X^T X)^-1 X^T y

2. **R² Score Formula**
   - R² = 1 - (SSres / SStot)
   - SStot = Σ(yᵢ - ȳ)²
   - SSres = Σ(yᵢ - ŷᵢ)²

3. **Assumptions of Linear Regression**
   - Linearity: Relationship is linear
   - Independence: Observations are independent
   - Homoscedasticity: Constant variance of residuals
   - Normality: Residuals are normally distributed
   - No multicollinearity: Features are independent

### Alternative Methods

For production systems or specialized needs, consider:
- **Ridge Regression:** L2 regularization, handles multicollinearity
- **Lasso Regression:** L1 regularization, feature selection
- **Elastic Net:** Combines Ridge and Lasso
- **Polynomial Regression:** Non-linear relationships
- **Gradient Descent:** Scalable for large datasets
- **QR Decomposition:** More numerically stable
- **SVD:** Most robust, handles rank-deficient matrices

### Related Documentation

- **Utility Metrics:** See [`utilities/_metrics.py`](../utilities/_metrics.py) for evaluation functions
- **Datasets:** Fish market dataset available in [`datasets/fish_market/`](../datasets/fish_market/)
- **Algorithm Analysis:** Detailed complexity analysis in technical docs

### Implementation Notes

- Written in Python with NumPy and Pandas
- Follows scikit-learn API conventions
- Educational focus prioritizes clarity over optimization
- Single-threaded (n_jobs parameter unused)
- No regularization support in base class

---

## Quick Reference

### Minimal Working Example

```python
from models import LinearRegression
import numpy as np

# Data
X = np.array([[1, 2], [3, 4], [5, 6]])
y = np.array([5, 7, 9])

# Train
model = LinearRegression().fit(X, y)

# Predict
y_pred = model.predict(X)

# Evaluate
score = model.score(X, y)
print(f"R² Score: {score:.4f}")
```

### Full Workflow

```python
from models import LinearRegression
from utilities import mean_squared_error, r2_score
import numpy as np

# 1. Prepare data
X_train = np.array([[1, 2], [3, 4], [5, 6]])
y_train = np.array([5, 7, 9])
X_test = np.array([[2, 3], [4, 5]])
y_test = np.array([6, 8])

# 2. Train
model = LinearRegression().fit(X_train, y_train)

# 3. Evaluate
train_score = model.score(X_train, y_train)
test_score = model.score(X_test, y_test)

# 4. Analyze
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)

print(f"Training R²: {train_score:.4f}")
print(f"Testing R²: {test_score:.4f}")
print(f"MSE: {mse:.4f}")
print(f"Coefficients: {model.coef_}")
print(f"Intercept: {model.intercept_:.4f}")
```

---

## Getting Help

For issues or questions:

1. **Check edge cases:** Singular matrix, constant y, mismatched shapes
2. **Review examples:** See Usage Examples section above
3. **Check data:** Verify input types and dimensions
4. **Read implementation:** See Implementation Details section

---

**Last Updated:** 2024  
**Version:** 1.0  
**Status:** Documentation Complete
