# Linear Regression Implementation Summary

## Quick Reference

### Location
- **Main file:** `models/_linear_regression.py`
- **Export:** `from models import LinearRegression`

### Class Information
- **Class name:** `LinearRegression`
- **Method count:** 7 methods (5 public, 1 private, 1 constructor)
- **Total lines:** 83

---

## Class Methods At a Glance

| Method | Signature | Returns | Purpose |
|--------|-----------|---------|---------|
| `__init__` | `(fit_intercept=True, copy_X=True, n_jobs=None)` | None | Initialize model |
| `fit` | `(X, y)` | self | Train model |
| `predict` | `(X)` | ndarray | Make predictions |
| `score` | `(X, y)` | float | Calculate R² score |
| `get_params` | `()` | dict | Get fitted parameters |
| `set_params` | `(**params)` | self | Set parameters |
| `_get_feature_names` | `(X)` | array-like | Extract feature names (private) |

---

## Instance Attributes

### Before Fitting
```python
model = LinearRegression()
# All attributes are None until fit() is called
```

### After Fitting
```python
model.fit(X, y)

model.coef_              # numpy.ndarray of shape (n_features,)
model.intercept_         # float
model.n_features_in_    # int
model.feature_names_in_ # array-like (depends on input type)
model.res_              # float (sum of squared residuals)
```

---

## Input/Output Types

### fit(X, y)
| Parameter | Type | Shape | Notes |
|-----------|------|-------|-------|
| X | DataFrame, ndarray, Series, list | (n_samples, n_features) | Training features |
| y | Series, ndarray, list | (n_samples,) | Training target |
| Returns | LinearRegression | - | self for chaining |

### predict(X)
| Parameter | Type | Shape | Notes |
|-----------|------|-------|-------|
| X | DataFrame, ndarray, Series, list | (n_samples, n_features) | Features to predict |
| Returns | ndarray | (n_samples,) | Predictions |

### score(X, y)
| Parameter | Type | Shape | Notes |
|-----------|------|-------|-------|
| X | DataFrame, ndarray, Series, list | (n_samples, n_features) | Features to evaluate |
| y | Series, ndarray, list | (n_samples,) | True target values |
| Returns | float | - | R² score (-∞ to 1.0) |

### get_params()
| Return Key | Type | Notes |
|------------|------|-------|
| coef_ | ndarray | Regression coefficients |
| intercept_ | float | Y-intercept |
| n_features_in_ | int | Number of features |
| feature_names_in_ | array-like | Feature names/indices |
| res_ | float | Sum of squared residuals |

### set_params(**params)
| Parameter | Type | Notes |
|-----------|------|-------|
| coef_ | ndarray | Set coefficients |
| intercept_ | float | Set intercept |
| n_features_in_ | int | Set feature count |
| feature_names_in_ | array-like | Set feature names |
| res_ | float | Set residuals |
| Returns | LinearRegression | self for chaining |

---

## Implementation Algorithm

### Training (fit method)
```
1. Store X shape and extract feature names
2. Convert X to numpy array
3. Append column of ones to X
4. Solve: β = (X^T X)^-1 X^T y
5. Extract and store:
   - coef_ = β[:-1]
   - intercept_ = β[-1]
   - res_ = Σ(y - y_pred)²
```

### Prediction (predict method)
```
1. Convert X to numpy array
2. Append column of ones to X
3. Calculate: y_pred = X · [coef_, intercept_]
4. Return y_pred
```

### Evaluation (score method)
```
1. Get predictions: y_pred = predict(X)
2. Calculate residuals: SSres = Σ(y - y_pred)²
3. Calculate total: SStot = Σ(y - mean(y))²
4. Return: R² = 1 - (SSres / SStot)
```

---

## Feature Compatibility

### Input Type Handling
```python
from models import LinearRegression
import numpy as np
import pandas as pd

model = LinearRegression()

# All these work:
X_array = np.array([[1, 2], [3, 4]])
X_df = pd.DataFrame({'a': [1, 3], 'b': [2, 4]})
X_list = [[1, 2], [3, 4]]

model.fit(X_array, y)       # feature_names_in_ = [0, 1]
model.fit(X_df, y)          # feature_names_in_ = ['a', 'b']
model.fit(X_list, y)        # feature_names_in_ = [0, 1]
```

---

## Related Functions in Utilities

### Evaluation Metrics
- `r2_score(y_true, y_pred)` - Same calculation as model.score()
- `mean_squared_error(y_true, y_pred)` - MSE calculation
- `mean_absolute_error(y_true, y_pred)` - MAE calculation

### Data Preprocessing
- `train_test_split(X, y, test_size=0.2)` - Split data into train/test

### Feature Encoding
- `LabelEncoder` - Encode categorical features
- `OneHotEncoder` - One-hot encode features

---

## Common Usage Patterns

### Pattern 1: Basic Fit and Predict
```python
from models import LinearRegression

model = LinearRegression()
model.fit(X_train, y_train)
predictions = model.predict(X_test)
```

### Pattern 2: Model Evaluation
```python
train_r2 = model.score(X_train, y_train)
test_r2 = model.score(X_test, y_test)
```

### Pattern 3: Access Coefficients
```python
coef = model.coef_
intercept = model.intercept_
# Prediction: y = X @ coef + intercept
```

### Pattern 4: Copy Model Parameters
```python
model1 = LinearRegression()
model1.fit(X, y)

model2 = LinearRegression()
model2.set_params(**model1.get_params())
```

### Pattern 5: With Train-Test Split
```python
from models import LinearRegression
from utilities import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = LinearRegression()
model.fit(X_train, y_train)
score = model.score(X_test, y_test)
```

---

## Known Limitations

1. **Accepted but unused parameters:**
   - `fit_intercept` (always True)
   - `copy_X` (always copies)
   - `n_jobs` (no parallel processing)

2. **Numerical stability:**
   - Uses matrix inversion which can be unstable for ill-conditioned data
   - No automatic feature scaling

3. **Multicollinearity:**
   - No handling for correlated features
   - Coefficients may be unreliable with multicollinear data

4. **Matrix sizes:**
   - No explicit memory optimization
   - May be slow for very large datasets

---

## File Dependencies

```
models/_linear_regression.py
├── imports:
│   ├── numpy
│   └── pandas
└── no internal dependencies
```

```
models/__init__.py
└── imports: LinearRegression from _linear_regression.py
```

---

## Documentation Files

1. **`docs/linear_regression.md`** (Main Documentation)
   - Complete user guide
   - Method documentation with examples
   - Mathematical formulas
   - Usage patterns
   - API reference
   - ~481 lines

2. **`docs/linear_regression_structure.md`** (Developer Guide)
   - Codebase structure
   - Implementation details
   - Data flow diagrams
   - Testing considerations
   - Internal architecture
   - ~375 lines

3. **`docs/SUMMARY.md`** (This File)
   - Quick reference
   - At-a-glance methods
   - Common patterns
   - Quick lookup tables

---

## How to Get Started

### Installation
```python
from models import LinearRegression
```

### Basic Usage
```python
import numpy as np
from models import LinearRegression

# Create data
X = np.random.randn(100, 5)
y = np.random.randn(100)

# Create and fit model
model = LinearRegression()
model.fit(X, y)

# Make predictions
predictions = model.predict(X)

# Evaluate
r2 = model.score(X, y)
print(f"R² Score: {r2}")
```

### Check Coefficients
```python
print(f"Coefficients: {model.coef_}")
print(f"Intercept: {model.intercept_}")
```

---

## Testing Checklist

- [ ] Fit with different input types (array, DataFrame, list)
- [ ] Predictions match formula: y = X @ coef + intercept
- [ ] R² score calculation correct
- [ ] Feature names preserved from DataFrames
- [ ] get_params/set_params work for model copying
- [ ] Works with train_test_split utility
- [ ] Works with scoring utilities

---

## Version Information

- **Implementation version:** 1.0
- **API style:** scikit-learn compatible
- **Python support:** 3.x
- **Key dependencies:** numpy, pandas

