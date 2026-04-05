# Linear Regression: Algorithm & Implementation Analysis

## Part 1: Mathematical Foundations

### 1.1 Linear Regression Problem Statement

Linear regression seeks to find the linear relationship between input features and target values by minimizing prediction errors. For a dataset with n samples and m features:

**Given:**
- Feature matrix X of shape (n, m): X = [x₁, x₂, ..., xₙ]ᵀ
- Target vector y of shape (n,): y = [y₁, y₂, ..., yₙ]ᵀ
- Where each sample i has features xᵢ = [xᵢ₁, xᵢ₂, ..., xᵢₘ]

**Find:**
- Coefficient vector β = [β₁, β₂, ..., βₘ, β₀]ᵀ

**That minimizes:**
- Residual sum of squares (RSS): Σ(yᵢ - ŷᵢ)²

### 1.2 The Linear Model

The fitted model produces predictions as:

```
ŷ = β₀ + β₁x₁ + β₂x₂ + ... + βₘxₘ
```

In matrix form:
```
ŷ = Xβ
```

Where:
- ŷ is the prediction vector
- X is the augmented feature matrix [X | 1] (with intercept column)
- β is the full coefficient vector [β₁, β₂, ..., βₘ, β₀]ᵀ

### 1.3 Loss Function: Ordinary Least Squares (OLS)

The objective is to minimize the residual sum of squares:

```
L(β) = Σᵢ(yᵢ - (β₀ + β₁xᵢ₁ + ... + βₘxᵢₘ))²
     = Σᵢ(yᵢ - ŷᵢ)²
     = (y - Xβ)ᵀ(y - Xβ)
     = ||y - Xβ||₂²
```

### 1.4 Normal Equation Solution

To find the minimum, take the derivative with respect to β and set to zero:

```
∂L/∂β = -2Xᵀ(y - Xβ) = 0
     = -2Xᵀy + 2XᵀXβ = 0
     = XᵀXβ = Xᵀy
```

Solving for β:
```
β = (XᵀX)⁻¹Xᵀy
```

This is the **Normal Equation** - the closed-form solution for linear regression.

**Key insight:** This solution is optimal when:
1. XᵀX is invertible (full rank)
2. The linear model is the true relationship
3. Errors are normally distributed with constant variance

### 1.5 Matrix Dimensions Analysis

```
X shape: (n, m+1)      - augmented with intercept column
y shape: (n,)          - target values
Xᵀ shape: (m+1, n)     - transpose of X
XᵀX shape: (m+1, m+1)  - Gram matrix
(XᵀX)⁻¹ shape: (m+1, m+1) - inverse of Gram matrix
Xᵀy shape: (m+1,)      - cross product
β shape: (m+1,)        - all coefficients including intercept
```

### 1.6 Residuals and Sum of Squared Residuals

**Residuals:** The errors between predicted and actual values
```
e = y - ŷ = y - Xβ
```

**Sum of Squared Residuals (SSres):** Total squared error
```
SSres = Σ(yᵢ - ŷᵢ)² = ||y - Xβ||₂²
```

**Total Sum of Squares (SStot):** Total variation in y
```
SStot = Σ(yᵢ - ȳ)² where ȳ = mean(y)
```

### 1.7 R² Score (Coefficient of Determination)

R² measures the proportion of variance explained by the model:

```
R² = 1 - (SSres / SStot)
   = 1 - (Σ(yᵢ - ŷᵢ)² / Σ(yᵢ - ȳ)²)
```

**Interpretation:**
- R² = 1.0: Perfect predictions
- R² = 0.5: Model explains 50% of variance
- R² = 0.0: Model no better than predicting mean
- R² < 0.0: Model worse than predicting mean (overfitting)

---

## Part 2: Algorithm Implementation

### 2.1 Overall Algorithm Flow

```
┌─────────────────────────────────────────────┐
│ INPUT: Training data (X, y)                 │
└────────────┬────────────────────────────────┘
             │
             ▼
┌─────────────────────────────────────────────┐
│ Step 1: Data Conversion                     │
│ • Convert X to numpy array                  │
│ • Store feature count: n_features_in_      │
│ • Extract feature names                     │
└────────────┬────────────────────────────────┘
             │
             ▼
┌─────────────────────────────────────────────┐
│ Step 2: Augmentation                        │
│ • Append column of ones to X                │
│ • Shape: (n_samples, n_features + 1)        │
└────────────┬────────────────────────────────┘
             │
             ▼
┌─────────────────────────────────────────────┐
│ Step 3: Normal Equation Computation         │
│ • Compute: β = (XᵀX)⁻¹Xᵀy                   │
│ • Step 3a: XᵀX (Gram matrix)                │
│ • Step 3b: (XᵀX)⁻¹ (Matrix inversion)      │
│ • Step 3c: (XᵀX)⁻¹Xᵀ (Pseudo-inverse)      │
│ • Step 3d: β = (XᵀX)⁻¹Xᵀy                   │
└────────────┬────────────────────────────────┘
             │
             ▼
┌─────────────────────────────────────────────┐
│ Step 4: Coefficient Extraction              │
│ • coef_ = β[:-1] (all but last)             │
│ • intercept_ = β[-1] (last element)         │
└────────────┬────────────────────────────────┘
             │
             ▼
┌─────────────────────────────────────────────┐
│ Step 5: Residual Calculation                │
│ • res_ = Σ(y - Xβ)²                         │
└────────────┬────────────────────────────────┘
             │
             ▼
┌─────────────────────────────────────────────┐
│ OUTPUT: Fitted model with coef_, intercept_ │
└─────────────────────────────────────────────┘
```

### 2.2 Detailed Step-by-Step Algorithm

#### **STEP 1: Feature Extraction and Validation**

```python
# Line 27-28 in fit()
self.n_features_in_ = X.shape[1]
self.feature_names_in_ = self._get_feature_names(X)
```

**Purpose:** Store metadata about the input
- `n_features_in_`: Number of features (m)
- `feature_names_in_`: Feature names/indices for interpretability

**Details:**
- Shape access: `X.shape[1]` extracts the number of columns
- Feature names extracted based on input type (DataFrame, array, etc.)

#### **STEP 2: Data Type Conversion**

```python
# Line 31
X = np.array(X)
```

**Purpose:** Ensure X is a numpy array for efficient matrix operations
- Converts DataFrame, Series, list, or array to numpy array
- Enables use of numpy's linear algebra functions

**Why necessary:**
- Numpy arrays support efficient element-wise operations
- Matrix operations (dot product, transpose) are optimized
- Uniform interface for all input types

#### **STEP 3: Augmentation with Intercept Column**

```python
# Line 32-34
X = np.append(
    X, np.ones(len(X), dtype=int).reshape(-1, 1), axis=1
)
```

**Purpose:** Add column of ones for intercept computation

**Breakdown:**
1. `np.ones(len(X), dtype=int)`: Create array of n ones
2. `.reshape(-1, 1)`: Reshape to column vector (n × 1)
3. `np.append(..., axis=1)`: Append as rightmost column
4. Result: X shape changes from (n, m) to (n, m+1)

**Mathematical insight:**
- This allows intercept to be computed as the last element of β
- Without this, fitting would require solving a different problem
- The augmented matrix X becomes: [x₁₁ ... x₁ₘ 1]
                                  [x₂₁ ... x₂ₘ 1]
                                  [...    ...  ...]
                                  [xₙ₁ ... xₙₘ 1]

#### **STEP 4: Normal Equation Solution**

```python
# Line 37
coef = np.linalg.inv(X.T.dot(X)).dot(X.T).dot(y)
```

This line computes β = (XᵀX)⁻¹Xᵀy through ordered matrix operations:

**Substep 4a: Transpose X**
```
X.T: (m+1, n) matrix (transpose)
```

**Substep 4b: Compute XᵀX (Gram Matrix)**
```
X.T.dot(X): (m+1, m+1) matrix
= [Σx₁²   Σx₁x₂  ... Σx₁]
  [Σx₁x₂  Σx₂²   ... Σx₂]
  [...     ...    ... ...]
  [Σx₁    Σx₂    ... n  ]
```

**Substep 4c: Invert the Gram Matrix**
```
np.linalg.inv(X.T.dot(X)): (m+1, m+1) matrix
Computes (XᵀX)⁻¹
```

**Critical Point:** This step can fail if XᵀX is singular (not invertible)
- Occurs when features are linearly dependent (multicollinearity)
- Also fails with perfect collinearity
- No error handling in current implementation

**Substep 4d: Multiply by Xᵀ**
```
(X.T.dot(X)).dot(X.T): (m+1, n) matrix
= (XᵀX)⁻¹Xᵀ
This is the pseudo-inverse of X (Moore-Penrose inverse)
```

**Substep 4e: Multiply by y**
```
coef = (XᵀX)⁻¹Xᵀy: (m+1,) vector
This is the final coefficient vector β
```

**Computational Order Analysis:**
```
Without proper matrix algebra:
A = X.T              # O(nm) transpose
B = A.dot(X)         # O(n m²) matrix multiplication
C = np.linalg.inv(B) # O(m³) inversion
D = C.dot(A)         # O(m² n) matrix multiplication
E = D.dot(y)         # O(m n) vector multiplication
Total: O(n m² + m³)
```

#### **STEP 5: Coefficient Extraction**

```python
# Line 38-39
self.coef_ = coef[:-1]
self.intercept_ = coef[-1]
```

**Purpose:** Separate coefficients from intercept

**Details:**
- `coef_`: All elements except last = [β₁, β₂, ..., βₘ]
- `intercept_`: Last element = β₀
- Shape: coef_ is (m,), intercept_ is scalar

#### **STEP 6: Residual Calculation**

```python
# Line 40
self.res_ = np.sum((y - X.dot(coef)) ** 2)
```

**Purpose:** Calculate sum of squared residuals

**Breakdown:**
1. `X.dot(coef)`: Compute predictions ŷ = Xβ
2. `y - X.dot(coef)`: Compute residuals e = y - ŷ
3. `(...)² `: Square each residual
4. `np.sum(...)`: Sum all squared residuals

**Formula:** res_ = Σ(yᵢ - ŷᵢ)² = SSres

**Uses:**
- Stored for model diagnostics
- Used in R² calculation
- Measure of model fit quality

---

## Part 3: Prediction Algorithm

### 3.1 Prediction Process

```python
def predict(self, X):
    # Line 47-48
    X = np.array(X)
    X = np.append(
        X, np.ones(len(X), dtype=int).reshape(-1, 1), axis=1
    )
    
    # Line 50
    return X.dot(np.append(self.coef_, self.intercept_))
```

**Algorithm:**

```
1. Convert X to numpy array
2. Append column of ones (same as in fit)
3. Create full coefficient vector: [coef₁, coef₂, ..., coefₘ, intercept]
4. Compute: ŷ = X · β
5. Return ŷ
```

**Mathematical Formula:**
```
For each sample i:
ŷᵢ = coef₁ · xᵢ₁ + coef₂ · xᵢ₂ + ... + coefₘ · xᵢₘ + intercept
```

**Computation:**
```
ŷ = X · β where:
  - X is (k, m+1) for k samples
  - β is (m+1,) for m features + intercept
  - ŷ is (k,) predictions
```

**Matrix Operation Efficiency:**
- Single dot product: O(k · m)
- No need to recompute coefficients
- Fast even for large test sets

---

## Part 4: Evaluation Algorithm (R² Score)

### 4.1 R² Score Calculation

```python
def score(self, X, y):
    # Line 57
    y_pred = self.predict(X)
    
    # Line 60-61
    SSres = np.sum((y - y_pred) ** 2)
    SStot = np.sum((y - np.mean(y)) ** 2)
    
    # Line 64
    r2_score = 1 - SSres / SStot
    
    return r2_score
```

**Algorithm Steps:**

```
1. Generate predictions: ŷ = predict(X)

2. Calculate residuals: e = y - ŷ

3. Sum squared residuals: SSres = Σeᵢ²
   This is the unexplained variance

4. Calculate mean of target: ȳ = mean(y)

5. Calculate total sum of squares: SStot = Σ(yᵢ - ȳ)²
   This is the total variance

6. Compute R²: R² = 1 - (SSres / SStot)
   Proportion of variance explained
```

**Mathematical Decomposition:**

The total variance can be decomposed as:
```
SStot = SSres + SSreg

Where:
- SStot: Total sum of squares (total variance)
- SSres: Residual sum of squares (unexplained variance)
- SSreg: Regression sum of squares (explained variance)

Therefore:
R² = SSreg / SStot = (SStot - SSres) / SStot = 1 - SSres/SStot
```

**Computational Complexity:**
```
- Predict: O(k·m)
- SSres: O(k) element-wise operations
- Mean: O(k)
- SStot: O(k)
- R² division: O(1)
Total: O(k·m)
```

---

## Part 5: Helper Functions

### 5.1 Feature Name Extraction: _get_feature_names()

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

**Purpose:** Extract feature names based on input type

**Behavior Matrix:**

| Input Type | Returned Value | Usage |
|-----------|----------------|-------|
| DataFrame | Column names (Index) | Descriptive names |
| Series | Series name | Single feature name |
| ndarray | [0, 1, 2, ..., m-1] | Numeric indices |
| list | [0, 1, 2, ..., m-1] | Numeric indices |
| Other | None | No names available |

**Code Flow:**
1. Check input type with `type(X) == <type>`
2. Return appropriate feature names
3. Enables interpretability by preserving column names

**Important Note:** Uses `type()` for comparison, not `isinstance()`
- Exact type matching only
- Subclasses won't match
- More restrictive but predictable

---

## Part 6: Parameter Management

### 6.1 get_params() Method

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

**Purpose:** Export all fitted parameters as dictionary

**Returns:**
- `coef_`: Fitted coefficients (ndarray or None)
- `intercept_`: Fitted intercept (float or None)
- `n_features_in_`: Number of features (int or None)
- `feature_names_in_`: Feature names/indices (array-like or None)
- `res_`: Sum of squared residuals (float or None)

**Use Cases:**
1. Model serialization
2. Parameter inspection
3. Transferring parameters between models
4. Saving for later use

### 6.2 set_params() Method

```python
def set_params(self, **params):
    for key, value in params.items():
        setattr(self, key, value)
    return self
```

**Purpose:** Set parameters using keyword arguments

**Algorithm:**
1. Iterate through provided keyword arguments
2. Use `setattr()` to set each attribute on the model
3. Return self for method chaining

**Example Usage:**
```python
params = model1.get_params()
model2 = LinearRegression()
model2.set_params(**params)  # Transfer all parameters
```

**Features:**
- Flexible: accepts any keyword argument
- No validation: trusts input correctness
- Returns self: enables method chaining
- Allows selective parameter setting

---

## Part 7: Numerical Properties and Edge Cases

### 7.1 Matrix Invertibility

**The Normal Equation requires (XᵀX) to be invertible:**

```python
coef = np.linalg.inv(X.T.dot(X)).dot(X.T).dot(y)
                    ↑
        Requires invertible matrix
```

**When (XᵀX) is NOT invertible:**

1. **Perfect Multicollinearity:** Two or more features are perfectly correlated
   ```
   X = [[1, 2],
        [2, 4],    # Feature 2 = 2 × Feature 1
        [3, 6]]
   
   Result: np.linalg.inv() raises LinAlgError
   ```

2. **More features than samples (m > n):**
   ```
   X shape: (5, 10)  # 5 samples, 10 features
   XᵀX shape: (10, 10)
   Rank of XᵀX ≤ min(5, 10) = 5 < 10
   Matrix is singular (not full rank)
   ```

3. **Numerical Issues:** Ill-conditioned matrix
   ```
   Very large condition number
   Floating point errors accumulate
   Results become unstable
   ```

**Current Implementation:** No error handling - will raise exception

### 7.2 Floating Point Precision

**Potential Issues:**

1. **Matrix Multiplication Accumulation:**
   ```
   X.T.dot(X).dot(X.T).dot(y)
   Each operation compounds rounding errors
   Especially problematic for large m
   ```

2. **Gram Matrix Conditioning:**
   ```
   XᵀX tends to amplify numerical errors
   Condition number of XᵀX ≈ (condition number of X)²
   ```

3. **Residual Calculation:**
   ```
   res_ = np.sum((y - X.dot(coef)) ** 2)
   Small errors in coef compound in residuals
   ```

### 7.3 Zero Variance in Target

**If all y values are identical:**
```python
y = [5, 5, 5, 5, 5]
SStot = np.sum((y - np.mean(y)) ** 2) = 0
r2_score = 1 - SSres / SStot
           = 1 - SSres / 0  # Division by zero!
```

**Current Implementation:**
- Raises `ZeroDivisionError` or produces `inf` or `nan`
- No check or handling
- Unlike utilities._metrics.r2_score() which handles this case

**Comparison with Utilities:**
```python
# In utilities/_metrics.py
r2_score = 1 - np.divide(
    SSres, SStot, out=np.zeros_like(SSres, dtype=type(SStot)), where=SStot != 0
)  # Handles division by zero gracefully
```

---

## Part 8: Computational Complexity Analysis

### 8.1 Fit Method Complexity

```
Operation                          Complexity    Details
────────────────────────────────────────────────────────
1. np.array(X)                    O(n·m)        Copy data
2. Append ones column             O(n)          Create and append column
3. X.T (transpose)                O(n·m)        Transpose matrix
4. X.T.dot(X) (Gram matrix)       O(n·m²)       Matrix multiplication
5. np.linalg.inv(XᵀX)             O(m³)         LU decomposition
6. (XᵀX)⁻¹.dot(Xᵀ)                O(m²·n)       Matrix multiplication
7. ((XᵀX)⁻¹Xᵀ).dot(y)             O(m·n)        Matrix-vector product
8. Residual calculation           O(n·m)        Prediction + residuals

DOMINANT TERM: O(m³) from matrix inversion
```

**For typical problems:**
- When n >> m: O(n·m²) dominates (from XᵀX.dot(X))
- When m large: O(m³) dominates (from inversion)
- Trade-off point: n ≈ m²

### 8.2 Prediction Complexity

```
Operation                          Complexity
────────────────────────────────────────────────────
1. np.array(X)                    O(k·m)
2. Append ones column             O(k)
3. X.dot(β)                       O(k·m)

Total: O(k·m)
```

Very efficient - linear in number of test samples and features

### 8.3 Score Method Complexity

```
Operation                          Complexity
────────────────────────────────────────────────────
1. predict(X)                     O(k·m)
2. y - y_pred                     O(k)
3. (...)²                         O(k)
4. np.sum(...) [SSres]            O(k)
5. np.mean(y)                     O(k)
6. (y - mean(y))²                 O(k)
7. np.sum(...) [SStot]            O(k)
8. R² = 1 - SSres/SStot           O(1)

Total: O(k·m)
```

---

## Part 9: Optimizations and Special Implementations

### 9.1 What's Already Optimized

1. **Vectorization:** Uses numpy for element-wise operations
   - No Python loops in main algorithm
   - Relies on optimized C code in numpy

2. **Matrix Operations:** Direct use of efficient linear algebra
   - np.dot() for matrix multiplication
   - np.linalg.inv() for inversion

3. **In-place Operations:** Minimal intermediate matrices
   - Operations chained together
   - Reduces memory allocation

### 9.2 Potential Optimizations NOT Implemented

1. **Efficient Matrix Inversion:**
   ```
   Current: np.linalg.inv(X.T.dot(X)).dot(X.T).dot(y)
   
   Better: np.linalg.solve(X.T.dot(X), X.T.dot(y))
   - Uses specialized solver instead of computing inverse
   - ~20% faster for typical problems
   - Better numerical stability
   ```

2. **Direct QR Decomposition:**
   ```
   Better: Q, R = np.linalg.qr(X)
           coef = np.linalg.solve(R, Q.T.dot(y))
   
   Advantages:
   - Better condition number
   - More numerically stable
   - Similar computational cost
   ```

3. **SVD for ill-conditioned cases:**
   ```
   Better: U, s, Vt = np.linalg.svd(X)
           coef = V.dot(np.diag(1/s)).dot(U.T).dot(y)
   
   Advantages:
   - Works for singular/near-singular matrices
   - Regularization possible
   - Most numerically stable
   ```

4. **Feature Scaling:**
   ```
   Missing: No automatic scaling
   - Can improve numerical stability
   - Prevents large coefficients issues
   - Would change interpretation
   ```

5. **Cholesky Decomposition:**
   ```
   Better: L = np.linalg.cholesky(X.T.dot(X))
           coef = np.linalg.solve(L.T, np.linalg.solve(L, X.T.dot(y)))
   
   Advantages:
   - Uses symmetric positive definite structure of XᵀX
   - ~40% faster than general inversion
   - Better numerically stable
   ```

### 9.3 What Could Be Optimized in Current Implementation

1. **Redundant Matrix Multiplication:**
   ```python
   # Current (two dot products):
   coef = np.linalg.inv(X.T.dot(X)).dot(X.T).dot(y)
   
   # Better (one intermediate):
   XtX = X.T.dot(X)
   Xty = X.T.dot(y)
   coef = np.linalg.solve(XtX, Xty)
   ```

2. **Residual Calculation Could Use Cache:**
   ```python
   # Current:
   y_pred = X.dot(coef)
   res_ = np.sum((y - y_pred) ** 2)
   
   # Better:
   y_pred = X.dot(coef)
   res_ = np.sum((y - y_pred) ** 2)  # Store y_pred for later
   self.y_pred_train_ = y_pred  # For diagnostics
   ```

---

## Part 10: Comparison with Alternative Methods

### 10.1 Normal Equation vs. Gradient Descent

| Aspect | Normal Equation | Gradient Descent |
|--------|-----------------|------------------|
| **Complexity** | O(m³) one-shot | O(k·iterations·m) iterative |
| **Requires tuning** | No | Yes (learning rate) |
| **Convergence** | Guaranteed (if invertible) | Asymptotic |
| **Vectorization** | Native | Can vectorize |
| **Memory** | O(m²) for matrix | O(m) coefficients |
| **Scalability** | Poor for large m | Better for large m |
| **Handles singularity** | No | Can add regularization |
| **Implementation** | Simpler | More complex |
| **Regularization** | Via pseudo-inverse | Via cost modification |

### 10.2 Normal Equation vs. QR Decomposition

| Aspect | Normal Equation | QR Decomposition |
|--------|-----------------|------------------|
| **Complexity** | O(m³) | O(n·m²) |
| **Condition number** | (κ(X))² | κ(X) |
| **Numerical stability** | Poor for ill-conditioned | Better |
| **Implementation** | Simple | Moderate |
| **Memory** | Higher | Lower |
| **For n >> m** | XᵀX is smaller | More efficient |

### 10.3 Why Normal Equation Here?

**Reasons for this implementation choice:**

1. **Simplicity:** Single equation, easy to understand
2. **Direct:** No iterations or hyperparameters
3. **Educational:** Clear mathematical relationship
4. **Small datasets:** Works well for typical ML problems (m < 100)
5. **Interpretability:** Solution directly from formula

---

## Part 11: Input Validation and Type Handling

### 11.1 Type Handling in fit()

```python
def fit(self, X, y):
    self.n_features_in_ = X.shape[1]  # Assumes 2D array-like
    self.feature_names_in_ = self._get_feature_names(X)
    
    X = np.array(X)  # Converts to numpy array
```

**Implicit Assumptions:**
1. X has `.shape` attribute (2D array-like)
2. X has at least 2 dimensions
3. y can be converted to array and used in arithmetic
4. All elements are numeric

**Potential Issues:**
1. X with 1 dimension causes error
2. X with non-numeric data causes error
3. y and X length mismatch not caught
4. NaN or inf values not validated

### 11.2 Type Handling in Prediction

```python
def predict(self, X):
    X = np.array(X)  # Same conversion as fit()
```

**Implicit Assumptions:**
1. X has same number of features as training X
2. X contains numeric data
3. No shape validation

**Potential Issues:**
1. Different feature count than training data
2. Shape mismatch raises cryptic numpy error
3. No validation before matrix multiplication

---

## Part 12: Special Cases and Limitations

### 12.1 Perfect Fit Case

**When model perfectly fits training data:**

```python
X = np.array([[1], [2], [3]])
y = np.array([2, 4, 6])  # y = 2*X exactly

# Fit perfectly: R² = 1.0
model.fit(X, y)
model.score(X, y)  # Returns 1.0
```

**Mathematically:**
- SSres = 0 (no prediction error)
- R² = 1 - 0/SStot = 1.0
- res_ = 0

### 12.2 Constant Target Case

**When target has no variance:**

```python
X = np.array([[1], [2], [3]])
y = np.array([5, 5, 5])  # All same value

# Problem: SStot = 0
model.fit(X, y)
model.score(X, y)  # R² = 1 - SSres/0 → nan or inf
```

### 12.3 Single Sample Case

**With only one training sample:**

```python
X = np.array([[1, 2]])
y = np.array([3])

# XᵀX is (3, 3) but rank ≤ 1
model.fit(X, y)  # LinAlgError: singular matrix
```

### 12.4 Underdetermined System (m > n)

**More features than samples:**

```python
X = np.array([[1, 2, 3, 4, 5]])  # 1 sample, 5 features
y = np.array([10])

# After augmentation: (1, 6) feature matrix
# (XᵀX)⁻¹ would be (6, 6) but rank ≤ 1
model.fit(X, y)  # LinAlgError: singular matrix
```

---

## Part 13: Implementation Details Summary

### 13.1 Key Design Decisions

1. **Augmented Matrix Approach:**
   - Appends ones to X instead of separate intercept handling
   - Simplifies mathematics but requires careful indexing

2. **Direct Matrix Inversion:**
   - Uses np.linalg.inv() directly
   - Simple but less numerically stable than solver

3. **Dictionary-based Parameters:**
   - get_params() returns dictionary
   - Enables easy serialization

4. **Type-based Feature Extraction:**
   - Uses exact type checking with `type()==`
   - Not isinstance() - excludes subclasses

5. **No Input Validation:**
   - Trusts input correctness
   - Fails late with numpy errors

### 13.2 Code Quality Observations

**Strengths:**
- Clean, readable code
- Good use of numpy vectorization
- Simple mathematical model
- Method chaining support

**Weaknesses:**
- No input validation
- No error messages
- No numerical stability measures
- No documentation in code
- Single matrix inversion approach
- Fails on singular matrices

**Educational Value:**
- Perfect for learning linear regression
- Shows the normal equation directly
- Easy to modify and experiment
- Clear correspondence with mathematics

---

## Part 14: Practical Performance Metrics

### 14.1 Timing Complexity Examples

For typical datasets:

```
n=100 samples, m=5 features:
- Fit time: ~1ms
- Predict time: <1ms per 1000 samples
- Score time: <1ms per 1000 samples

n=1000 samples, m=50 features:
- Fit time: ~10ms
- Predict time: <1ms per 1000 samples
- Score time: <1ms per 1000 samples

n=1000 samples, m=500 features:
- Fit time: ~1s (dominated by O(m³) inversion)
- Predict time: ~1ms per 1000 samples
- Score time: ~1ms per 1000 samples
```

### 14.2 Memory Usage

```
Storage of fitted model:
- coef_: 8 bytes × m
- intercept_: 8 bytes
- n_features_in_: 8 bytes
- feature_names_in_: depends on type
- res_: 8 bytes

Total: ~50 bytes + feature names
Very lightweight model
```

---

## Conclusion

The LinearRegression implementation uses the **Normal Equation** (closed-form solution) to directly compute optimal coefficients. While simple and elegant for educational purposes, it prioritizes clarity over numerical stability and efficiency. The implementation is suitable for:

- ✓ Educational purposes
- ✓ Small to medium datasets (n < 10,000, m < 100)
- ✓ Well-conditioned data
- ✓ Learning linear regression concepts

It's NOT suitable for:
- ✗ Production systems requiring robustness
- ✗ Ill-conditioned data
- ✗ Very large datasets
- ✗ Regularization or feature selection
- ✗ Problems with many features

For production use, consider:
- Ridge Regression (L2 regularization)
- Lasso Regression (L1 regularization)
- QR or SVD-based methods
- Iterative approaches like gradient descent
