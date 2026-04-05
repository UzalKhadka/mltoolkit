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
