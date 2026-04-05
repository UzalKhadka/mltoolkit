# Implementation Deep Dive: Code Walkthroughs and Analysis

## Part 1: Complete Fit Method Walkthrough

### 1.1 Full fit() Method Source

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

### 1.2 Line-by-Line Execution Example

**Example Dataset:**
```python
X_input = [[1, 2],
           [2, 3],
           [3, 4],
           [4, 5]]

y = [5, 7, 9, 11]

# Expected: y = 2*X1 + 1*X2 + 0 (intercept=0)
# Check: 2*1+1*2=4, 2*2+1*3=7, 2*3+1*4=10, 2*4+1*5=13
# But y is [5,7,9,11] so not exact fit
```

**Line 1: Extract Feature Count**
```python
self.n_features_in_ = X.shape[1]
# X_input has shape (4, 2)
# Result: n_features_in_ = 2
```

**Line 2: Extract Feature Names**
```python
self.feature_names_in_ = self._get_feature_names(X_input)
# X_input is a list
# Returns: np.arange(len(X_input)) → [0, 1]
# Result: feature_names_in_ = [0, 1]
```

**Line 3: Convert to NumPy Array**
```python
X = np.array(X_input)
# Before: X_input = [[1,2], [2,3], [3,4], [4,5]]
# After:  X = array([[1, 2],
#                    [2, 3],
#                    [3, 4],
#                    [4, 5]])
# Shape: (4, 2)
# dtype: int64
```

**Line 4-6: Append Intercept Column**
```python
np.ones(len(X), dtype=int)
# Creates: [1, 1, 1, 1] (length 4)

.reshape(-1, 1)
# Reshapes to: [[1],
#               [1],
#               [1],
#               [1]]
# Shape: (4, 1)

np.append(X, ..., axis=1)
# Appends as rightmost column:
# X = array([[1, 2, 1],
#            [2, 3, 1],
#            [3, 4, 1],
#            [4, 5, 1]])
# Shape: (4, 3)

# Note: Comment says "row" but it's actually a column!
```

**Line 7: Compute Normal Equation**

This is the most complex line. Breaking it down:

```python
# Step A: Transpose X
X.T = [[1, 2, 3, 4],
       [2, 3, 4, 5],
       [1, 1, 1, 1]]
# Shape: (3, 4)

# Step B: Compute X.T.dot(X) - Gram Matrix
X.T.dot(X) = [[1*1+2*2+3*3+4*4, 1*2+2*3+3*4+4*5, 1*1+2*1+3*1+4*1],
              [2*1+3*2+4*3+5*4, 2*2+3*3+4*4+5*5, 2*1+3*1+4*1+5*1],
              [1*1+1*2+1*3+1*4, 1*2+1*3+1*4+1*5, 1*1+1*1+1*1+1*1]]

             = [[30, 40, 10],
                [40, 54, 14],
                [10, 14,  4]]
# Shape: (3, 3)

# Step C: Compute Inverse
np.linalg.inv(X.T.dot(X))
# Solves for (X.T.X)^-1
# This is a 3×3 matrix inversion

# Step D: Multiply by X.T - Create Pseudo-Inverse
(X.T.X)^-1 . X.T
# Shape: (3, 3) × (3, 4) = (3, 4)

# Step E: Multiply by y - Final Coefficients
coef = (X.T.X)^-1 . X.T . y
# Shape: (3, 4) × (4,) = (3,)
# coef = [coef1, coef2, intercept]
```

**Mathematical Verification:**
```
Using actual computation (symbolic):
For a perfect y = 2*x1 + x2 solution:
coef would approximately be [2, 1, 0]
```

**Line 8-9: Extract Coefficients**
```python
self.coef_ = coef[:-1]
# coef = [c1, c2, c0]
# coef[:-1] = [c1, c2]
# Result: coef_ = [2, 1] (approximately)

self.intercept_ = coef[-1]
# coef[-1] = c0
# Result: intercept_ = 0
```

**Line 10: Calculate Residuals**
```python
y_predicted = X.dot(coef)
# Compute: y_hat = X @ [coef1, coef2, intercept]
# For each sample: y_hat[i] = x[i,0]*coef1 + x[i,1]*coef2 + 1*intercept

residuals = y - y_predicted
# Element-wise difference: [y1 - y_hat1, y2 - y_hat2, ...]

self.res_ = np.sum((y - X.dot(coef)) ** 2)
# Sum of squared residuals
# Single scalar value representing model fit
```

**Line 11: Return Self**
```python
return self
# Enables method chaining:
# model = LinearRegression().fit(X, y).predict(X_test)
```

---

## Part 2: Complete Predict Method Walkthrough

### 2.1 Full predict() Method Source

```python
def predict(self, X):
    X = np.array(X)
    X = np.append(
        X, np.ones(len(X), dtype=int).reshape(-1, 1), axis=1
    )  # adding an extra row of ones to get the y-intercept

    return X.dot(np.append(self.coef_, self.intercept_))
```

### 2.2 Execution Example

**Setup:**
```python
# After fitting on previous data, model has:
model.coef_ = [2, 1]
model.intercept_ = 0

# New data for prediction:
X_test = [[5, 6],
          [6, 7]]
```

**Line 1: Convert to Array**
```python
X = np.array([[5, 6],
              [6, 7]])
# Shape: (2, 2)
```

**Line 2-4: Append Ones**
```python
np.ones(len(X)) = [1, 1]

.reshape(-1, 1) = [[1],
                   [1]]

Result: X = [[5, 6, 1],
             [6, 7, 1]]
# Shape: (2, 3)
```

**Line 5: Compute Predictions**
```python
# Create full coefficient vector:
np.append(self.coef_, self.intercept_)
# np.append([2, 1], 0) = [2, 1, 0]

# Matrix-vector multiplication:
X.dot([2, 1, 0])
# = [[5*2 + 6*1 + 1*0],
#    [6*2 + 7*1 + 1*0]]
# = [10+6+0, 12+7+0]
# = [16, 19]

return np.array([16, 19])
```

**Alternative Interpretation:**
```python
# Equivalent to:
# For each sample i:
#   y_pred[i] = coef_[0]*x[i,0] + coef_[1]*x[i,1] + intercept_
#             = 2*x[i,0] + 1*x[i,1] + 0

# Sample 1: 2*5 + 1*6 + 0 = 16
# Sample 2: 2*6 + 1*7 + 0 = 19
```

---

## Part 3: Complete Score Method Walkthrough

### 3.1 Full score() Method Source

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

### 3.2 Execution Example

**Setup:**
```python
# Test data (using previous example):
X_test = [[5, 6],
          [6, 7]]
y_test = [16, 20]  # Second value slightly off

# Model predictions from previous example:
# y_pred = [16, 19]
```

**Line 1: Get Predictions**
```python
y_pred = self.predict(X_test)
# Returns: [16, 19]
```

**Line 2: Calculate Sum of Squared Residuals**
```python
y - y_pred = [16, 20] - [16, 19]
           = [0, 1]

(y - y_pred) ** 2 = [0, 1]

SSres = np.sum([0, 1])
      = 1

# Total squared error: 1
```

**Line 3: Calculate Mean Target**
```python
np.mean(y) = np.mean([16, 20])
           = (16 + 20) / 2
           = 18
```

**Line 4: Calculate Total Sum of Squares**
```python
y - np.mean(y) = [16, 20] - 18
               = [-2, 2]

(y - np.mean(y)) ** 2 = [4, 4]

SStot = np.sum([4, 4])
      = 8

# Total variance: 8
```

**Line 5: Calculate R²**
```python
r2_score = 1 - SSres / SStot
         = 1 - 1 / 8
         = 1 - 0.125
         = 0.875

# Model explains 87.5% of variance
```

**Line 6: Return**
```python
return 0.875
```

---

## Part 4: Parameter Management Walkthrough

### 4.1 get_params() Example

```python
# After fitting a model:
model = LinearRegression()
model.fit(X_train, y_train)

# Get parameters:
params = model.get_params()

# Returns:
params = {
    'coef_': np.array([2, 1]),           # Fitted coefficients
    'intercept_': 0.5,                   # Fitted intercept
    'n_features_in_': 2,                 # Number of features
    'feature_names_in_': np.array([0, 1]),  # Feature names
    'res_': 2.5                          # Sum of squared residuals
}
```

### 4.2 set_params() Example

```python
# Transfer parameters between models:
params = model1.get_params()

model2 = LinearRegression()
model2.set_params(**params)
# Equivalent to:
# model2.set_params(coef_=np.array([2, 1]),
#                   intercept_=0.5,
#                   n_features_in_=2,
#                   feature_names_in_=np.array([0, 1]),
#                   res_=2.5)

# Now model2 has the same parameters as model1
y_pred2 = model2.predict(X_test)
# Produces same predictions as model1
```

**Method Chaining:**
```python
model = LinearRegression().set_params(
    coef_=np.array([2, 1]),
    intercept_=0.5
).predict(X_test)

# Chaining works because set_params returns self
```

---

## Part 5: Feature Name Extraction Walkthrough

### 5.1 _get_feature_names() with Different Types

**Case 1: pandas DataFrame**
```python
import pandas as pd

X = pd.DataFrame({'age': [25, 30, 35],
                   'salary': [50000, 60000, 70000]})

result = model._get_feature_names(X)
# type(X) == pd.DataFrame: True
# Returns: X.columns
# Result: Index(['age', 'salary'], dtype='object')
```

**Case 2: pandas Series**
```python
X = pd.Series([1, 2, 3], name='my_feature')

result = model._get_feature_names(X)
# type(X) == pd.Series: True
# Returns: X.name
# Result: 'my_feature'
```

**Case 3: numpy ndarray**
```python
X = np.array([[1, 2],
              [3, 4]])

result = model._get_feature_names(X)
# type(X) == np.ndarray: True
# Returns: np.arange(X.shape[1])
# X.shape[1] = 2
# Result: np.array([0, 1])
```

**Case 4: Python list**
```python
X = [[1, 2],
     [3, 4]]

result = model._get_feature_names(X)
# type(X) == list: True
# Returns: np.arange(len(X))
# len(X) = 2
# Result: np.array([0, 1])
```

**Case 5: Other type**
```python
X = "invalid input"

result = model._get_feature_names(X)
# No type matches
# Returns: None
# Result: None
```

---

## Part 6: Matrix Operations Deep Dive

### 6.1 The Normal Equation in Detail

**Mathematical Expression:**
```
β = (X^T X)^-1 X^T y
```

**Step-by-step in code:**
```python
# Given:
X = [[1, 2, 1],
     [2, 3, 1],
     [3, 4, 1],
     [4, 5, 1]]  # Shape: (4, 3)

y = [5, 7, 9, 11]  # Shape: (4,)

# Step 1: Compute X^T
X_T = [[1, 2, 3, 4],
       [2, 3, 4, 5],
       [1, 1, 1, 1]]  # Shape: (3, 4)

# Step 2: Compute X^T X (Gram matrix)
X_T_X = X_T @ X  # (3, 4) @ (4, 3) = (3, 3)

# Detailed computation:
X_T_X[0,0] = 1*1 + 2*2 + 3*3 + 4*4 = 1+4+9+16 = 30
X_T_X[0,1] = 1*2 + 2*3 + 3*4 + 4*5 = 2+6+12+20 = 40
X_T_X[0,2] = 1*1 + 2*1 + 3*1 + 4*1 = 1+2+3+4 = 10
X_T_X[1,0] = 2*1 + 3*2 + 4*3 + 5*4 = 2+6+12+20 = 40
X_T_X[1,1] = 2*2 + 3*3 + 4*4 + 5*5 = 4+9+16+25 = 54
X_T_X[1,2] = 2*1 + 3*1 + 4*1 + 5*1 = 2+3+4+5 = 14
X_T_X[2,0] = 1*1 + 1*2 + 1*3 + 1*4 = 1+2+3+4 = 10
X_T_X[2,1] = 1*2 + 1*3 + 1*4 + 1*5 = 2+3+4+5 = 14
X_T_X[2,2] = 1*1 + 1*1 + 1*1 + 1*1 = 4

# Result:
X_T_X = [[30, 40, 10],
         [40, 54, 14],
         [10, 14,  4]]

# Step 3: Compute (X^T X)^-1
# For 3x3 matrix, requires determinant calculation
# det(X_T_X) = 30*(54*4 - 14*14) - 40*(40*4 - 14*10) + 10*(40*14 - 54*10)
#            = 30*(216 - 196) - 40*(160 - 140) + 10*(560 - 540)
#            = 30*20 - 40*20 + 10*20
#            = 600 - 800 + 200
#            = 0  (or close to 0, meaning singular or near-singular)

# Step 4: Compute X^T y
X_T_y = X_T @ y
# Shape: (3, 4) @ (4,) = (3,)

X_T_y[0] = 1*5 + 2*7 + 3*9 + 4*11 = 5+14+27+44 = 90
X_T_y[1] = 2*5 + 3*7 + 4*9 + 5*11 = 10+21+36+55 = 122
X_T_y[2] = 1*5 + 1*7 + 1*9 + 1*11 = 5+7+9+11 = 32

X_T_y = [90, 122, 32]

# Step 5: Solve (X^T X) β = X^T y for β
β = (X_T_X)^-1 @ X_T_y
```

### 6.2 Why Matrix Inversion is Used

**Current implementation:**
```python
coef = np.linalg.inv(X.T.dot(X)).dot(X.T).dot(y)
```

**What's happening:**
```
1. Compute (X^T X)^-1 explicitly
2. Multiply by X^T
3. Multiply by y
```

**Alternative (better):**
```python
coef = np.linalg.solve(X.T.dot(X), X.T.dot(y))
```

**Why alternative is better:**
- Direct solver optimized for solving Ax=b
- Doesn't compute inverse explicitly
- More numerically stable
- Faster for typical cases (~20%)

**Trade-off:**
- Current approach: Simple, shows mathematics directly
- Better approach: More robust, requires different formula

---

## Part 7: Numerical Stability Issues

### 7.1 Ill-Conditioned Matrices

**Example of problematic data:**
```python
# Features are nearly collinear:
X = [[1, 2],
     [2, 4.00001],  # Almost 2*first row
     [3, 6],
     [4, 8]]

y = [5, 10, 15, 20]

# When converted to augmented:
X_aug = [[1, 2, 1],
         [2, 4.00001, 1],
         [3, 6, 1],
         [4, 8, 1]]

# X^T X will be nearly singular
# (X^T X)^-1 will have very large values
# Small errors in computation compound
# Final coefficients unreliable
```

**Numerical indicators:**
```python
import numpy as np

# Check condition number (measure of ill-conditioning):
cond_number = np.linalg.cond(X.T.dot(X))
# cond_number >> 1 means ill-conditioned

# For reference:
# cond_number = 1: Perfect conditioning
# cond_number = 100: Moderately ill-conditioned
# cond_number = 10^12: Severely ill-conditioned (numerical error likely)
```

### 7.2 Rank Deficiency

**Example: More features than samples**
```python
X = [[1, 2, 3, 4, 5]]  # 1 sample, 5 features
y = [10]

# After augmentation:
X_aug = [[1, 2, 3, 4, 5, 1]]  # Shape: (1, 6)

# X_aug^T X_aug will be (6, 6) but rank ≤ 1
# Matrix is singular, not invertible

# Current implementation:
np.linalg.inv(X_aug.T.dot(X_aug))
# Raises: numpy.linalg.LinAlgError: Singular matrix
```

---

## Part 8: Execution Flow Diagrams

### 8.1 Training Flow

```
┌──────────────────────────────────────┐
│ model.fit(X_train, y_train)          │
└─────────────┬────────────────────────┘
              │
              ├─→ [EXTRACT]
              │   n_features_in_ = X.shape[1]
              │   feature_names_in_ = _get_feature_names(X)
              │
              ├─→ [CONVERT]
              │   X = np.array(X)
              │
              ├─→ [AUGMENT]
              │   X ← [X | ones]
              │
              ├─→ [SOLVE]
              │   XᵀX = X.T @ X
              │   (XᵀX)⁻¹ = inv(XᵀX)
              │   coef = (XᵀX)⁻¹ @ X.T @ y
              │
              ├─→ [EXTRACT]
              │   coef_ = coef[:-1]
              │   intercept_ = coef[-1]
              │
              ├─→ [RESIDUALS]
              │   y_pred = X @ coef
              │   res_ = Σ(y - y_pred)²
              │
              └─→ return self (fitted)
```

### 8.2 Prediction Flow

```
┌──────────────────────┐
│ model.predict(X)     │
└─────────┬────────────┘
          │
          ├─→ [CONVERT]
          │   X = np.array(X)
          │
          ├─→ [AUGMENT]
          │   X ← [X | ones]
          │
          ├─→ [COMPUTE]
          │   β = [coef_ | intercept_]
          │   y_pred = X @ β
          │
          └─→ return y_pred
```

### 8.3 Evaluation Flow

```
┌──────────────────────┐
│ model.score(X, y)    │
└─────────┬────────────┘
          │
          ├─→ [PREDICT]
          │   y_pred = predict(X)
          │
          ├─→ [RESIDUALS]
          │   SSres = Σ(y - y_pred)²
          │
          ├─→ [VARIANCE]
          │   ȳ = mean(y)
          │   SStot = Σ(y - ȳ)²
          │
          ├─→ [CALCULATE]
          │   R² = 1 - SSres/SStot
          │
          └─→ return R²
```

---

## Part 9: Memory and Computational Trace

### 9.1 Memory Usage During Training

```
For X: (1000, 50), y: (1000,)

Operation                Memory    Retained?
─────────────────────────────────────────────
1. np.array(X)           400 KB    Yes (X)
2. np.ones(1000)         8 KB      Temporary
3. Augmented X            600 KB    Yes (X updated)
4. X.T computation       600 KB    Temporary
5. X.T @ X              ~10 KB     Temporary
6. (X^T X)^-1            ~10 KB    Temporary
7. Coefficients vector   ~1 KB     Yes (coef)
8. y_pred                ~8 KB     Temporary

Retained after fit():
- X (augmented): 600 KB
- coef_: < 1 KB
- intercept_: < 1 KB
- Other attributes: < 1 KB

Total permanent memory: ~605 KB (not stored!)
Model size: ~10 KB (just coefficients and metadata)
```

### 9.2 Computation Cost

```
For typical case: n=1000 samples, m=50 features

Operation                Flops        Time
──────────────────────────────────────────
1. Convert to array     0            instant
2. Ones and append      1K           <1ms
3. Transpose            50K          <1ms
4. X^T @ X              2.5M         ~10ms
5. Inversion            125K (m³/6)  ~5ms
6. (X^T X)^-1 @ X^T     2.5M         ~10ms
7. Product by y         50K          <1ms
8. Residuals            50K          <1ms

Total: ~5.125M FLOPs → ~20ms on modern CPU
```

---

## Part 10: Error Propagation

### 10.1 Numerical Error Propagation

**When computation involves:**
```python
coef = np.linalg.inv(X.T.dot(X)).dot(X.T).dot(y)
```

**Each operation introduces floating-point error:**

```
Error in X^T: δX_T
Error in X^T X: δ(X^T X) (depends on error in X_T and X)
Error in (X^T X)^-1: Amplified! (proportional to condition number)
Error in (X^T X)^-1 X^T: Further amplified
Error in final coef: Significant for ill-conditioned data
```

**Condition number amplification:**
```
If condition number of X is κ(X):
- Condition number of X^T X ≈ (κ(X))²
- Errors can be amplified by factor of (κ(X))²

Example:
κ(X) = 100
κ(X^T X) ≈ 10,000
Numerical errors amplified by ~10,000x!
```

---

## Part 11: Edge Cases and Boundary Conditions

### 11.1 Single Feature

```python
X = [[1], [2], [3], [4], [5]]
y = [2, 4, 6, 8, 10]

# After augmentation:
X_aug = [[1, 1],
         [2, 1],
         [3, 1],
         [4, 1],
         [5, 1]]

# X^T X is 2×2 (easy to invert)
# Coefficients: [coef_for_x, intercept]
# Expected: coef_≈2, intercept_≈0
```

### 11.2 Many Features

```python
X = # 10 samples, 20 features
y = # 10 values

# After augmentation: (10, 21)
# X^T X is 21×21

# Rank of X^T X ≤ min(10, 21) = 10 < 21
# Matrix is singular!
# np.linalg.inv raises error
```

### 11.3 Constant Features

```python
X = [[1, 5, 2],
     [2, 5, 3],   # Feature 2 is always 5
     [3, 5, 4],
     [4, 5, 5]]

# Feature 2 (always 5) adds no information
# Makes matrix nearly singular
# Can cause numerical issues
```

---

## Part 12: Optimization Opportunities

### 12.1 Current Inefficiency

```python
# CURRENT (inefficient):
coef = np.linalg.inv(X.T.dot(X)).dot(X.T).dot(y)
# Computes inverse explicitly (expensive)
# Computes intermediate matrices
```

### 12.2 Optimization #1: Use solver

```python
# BETTER:
XtX = X.T.dot(X)
Xty = X.T.dot(y)
coef = np.linalg.solve(XtX, Xty)
# ~20% faster
# Better numerical stability
```

### 12.3 Optimization #2: QR Decomposition

```python
# BETTER:
Q, R = np.linalg.qr(X)
coef = np.linalg.solve(R, Q.T.dot(y))
# Avoids computing X^T X
# Better condition number
# O(nm²) but with better constant
```

### 12.4 Optimization #3: Caching Predictions

```python
# CURRENT:
def predict(self, X):
    # Recomputes augmentation every time
    X = np.array(X)
    X = np.append(X, ...)
    return X.dot(np.append(self.coef_, self.intercept_))

# BETTER:
def __init__(self, ...):
    # ...
    self.beta_ = None  # [coef_, intercept_]

def fit(self, X, y):
    # ... fit code ...
    self.beta_ = np.append(self.coef_, self.intercept_)
    return self

def predict(self, X):
    X = np.array(X)
    X = np.append(X, ones_column)
    return X.dot(self.beta_)
```

---

## Conclusion

The implementation is a straightforward, educational application of the normal equation. While simple and clear, it prioritizes readability over:
- Numerical stability
- Computational efficiency
- Error handling
- Edge case management

For learning and small-scale applications, this is ideal. For production use, consider more robust implementations.
