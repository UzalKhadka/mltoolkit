# Linear Regression Codebase Structure

## Overview

This document provides a comprehensive guide to locating and understanding the linear regression implementation in the mltoolkit repository.

---

## File Structure

```
mltoolkit/
├── models/
│   ├── __init__.py              # Module exports
│   └── _linear_regression.py    # LinearRegression class implementation
├── utilities/
│   ├── __init__.py              # Module exports
│   ├── _metrics.py              # Evaluation metrics (r2_score, MSE, MAE)
│   ├── _preprocessings.py       # Data preprocessing (train_test_split)
│   └── _encodings.py            # Feature encoding utilities
├── datasets/
│   └── fish_market/             # Sample dataset
├── docs/
│   └── linear_regression.md     # Comprehensive documentation (this document)
├── README.md                     # Project overview
└── __init__.py                   # Package root
```

---

## Linear Regression Implementation

### Main Class File
- **Location:** `models/_linear_regression.py`
- **Lines of Code:** 83 lines
- **Primary Class:** `LinearRegression`

### Class Structure

#### LinearRegression
A Least Squares linear regression model with scikit-learn compatible API.

**Imports:**
```python
import numpy as np
import pandas as pd
```

**Instance Variables (initialized in __init__):**
- `coef_`: Coefficients (None until fit)
- `intercept_`: Y-intercept (None until fit)
- `n_features_in_`: Number of features (None until fit)
- `feature_names_in_`: Feature names/indices (None until fit)
- `res_`: Sum of squared residuals (None until fit)

---

## Methods Reference

### Public Methods

1. **`fit(X, y) → self`** (Lines 26-43)
   - Fits the model to training data
   - Uses normal equation with matrix inversion
   - Returns self for method chaining
   - Side effects: Sets coef_, intercept_, n_features_in_, feature_names_in_, res_

2. **`predict(X) → numpy.ndarray`** (Lines 46-52)
   - Makes predictions on new data
   - Input: X (n_samples, n_features)
   - Output: y_pred (n_samples,)
   - Formula: ŷ = X · β

3. **`score(X, y) → float`** (Lines 55-66)
   - Computes R² (coefficient of determination) score
   - Input: X (n_samples, n_features), y (n_samples,)
   - Output: R² score (float)
   - Formula: R² = 1 - (SSres / SStot)

4. **`get_params() → dict`** (Lines 69-76)
   - Returns all fitted parameters
   - Keys: coef_, intercept_, n_features_in_, feature_names_in_, res_

5. **`set_params(**params) → self`** (Lines 79-83)
   - Sets parameters on the model
   - Accepts keyword arguments
   - Returns self for method chaining

### Private Methods

1. **`_get_feature_names(X) → array-like or None`** (Lines 14-24)
   - Extracts feature names from different input types
   - DataFrame → column names
   - Series → series name
   - ndarray/list → numeric indices
   - Other → None

### Constructor

**`__init__(fit_intercept=True, copy_X=True, n_jobs=None)`** (Lines 6-11)
- Parameters are accepted but not utilized in current implementation
- For scikit-learn API compatibility

---

## Data Flow

### Training Pipeline

```
X, y (input data)
    ↓
fit(X, y)
    ├→ Convert X to numpy array
    ├→ Append column of ones to X
    ├→ Solve: coef = (X^T X)^-1 X^T y
    ├→ Extract coefficients and intercept
    ├→ Calculate residuals
    └→ Return self
    ↓
Model fitted and ready for prediction
```

### Prediction Pipeline

```
X_new (input data)
    ↓
predict(X_new)
    ├→ Convert X_new to numpy array
    ├→ Append column of ones to X_new
    ├→ Calculate: y_pred = X_new · [coef_, intercept_]
    └→ Return y_pred
    ↓
y_pred (predictions)
```

### Evaluation Pipeline

```
X, y (test data)
    ↓
score(X, y)
    ├→ Get predictions: y_pred = predict(X)
    ├→ Calculate residuals: SSres = Σ(y - y_pred)²
    ├→ Calculate total sum: SStot = Σ(y - ȳ)²
    ├→ Calculate R²: R² = 1 - (SSres / SStot)
    └→ Return R²
    ↓
R² Score
```

---

## Input/Output Specifications

### fit() Method

**Inputs:**
- `X`: array-like (n_samples, n_features)
  - Accepted types: DataFrame, Series, ndarray, list
  - Must be 2D (n_samples, n_features)
  - Numeric values

- `y`: array-like (n_samples,)
  - Accepted types: Series, ndarray, list
  - Must match X's first dimension
  - Numeric values

**Outputs:**
- Returns: `self` (LinearRegression instance)
- Side effects: Modifies instance variables

### predict() Method

**Inputs:**
- `X`: array-like (n_samples, n_features)
  - Same format as fit()
  - Must have same n_features as training X
  - Any number of samples

**Outputs:**
- Returns: numpy.ndarray (n_samples,)
- Float predictions

### score() Method

**Inputs:**
- `X`: array-like (n_samples, n_features)
- `y`: array-like (n_samples,)

**Outputs:**
- Returns: float
- Range: (-∞, 1.0]
- Best value: 1.0

### get_params() Method

**Inputs:**
- None

**Outputs:**
- Returns: dict with keys:
  - `coef_`: numpy.ndarray
  - `intercept_`: float
  - `n_features_in_`: int
  - `feature_names_in_`: array-like
  - `res_`: float

### set_params() Method

**Inputs:**
- `**params`: keyword arguments
  - Valid keys: coef_, intercept_, n_features_in_, feature_names_in_, res_

**Outputs:**
- Returns: self (LinearRegression instance)

---

## Related Components

### Utilities Module

**Metrics (utilities/_metrics.py):**
- `r2_score(y_true, y_pred)`: Compute R² score
- `mean_squared_error(y_true, y_pred, squared=True)`: Compute MSE/RMSE
- `mean_absolute_error(y_true, y_pred)`: Compute MAE
- `confusion_matrix(y_true, y_pred, labels=None)`: Compute confusion matrix

**Preprocessing (utilities/_preprocessings.py):**
- `train_test_split(X, y, train_size=None, test_size=None, random_state=None, shuffle=True)`: Split data
- `_shuffle_train_test(X, y, random_state)`: Internal shuffle function
- `_get_train_test_len(X_len, train_size=None, test_size=None)`: Internal split calculation

**Encodings (utilities/_encodings.py):**
- `LabelEncoder`: Encode categorical features
- `OneHotEncoder`: One-hot encode categorical features

---

## Mathematical Details

### Normal Equation (Used in fit())

The model solves the normal equation to find optimal coefficients:

```
β = (X^T X)^-1 X^T y
```

Where:
- X is augmented with a column of ones: [X | 1]
- β contains [coef_1, coef_2, ..., coef_n, intercept_]
- y is the target vector

### R² Score Calculation (Used in score())

```
R² = 1 - (SSres / SStot)

Where:
- SSres = Σ(y_i - ŷ_i)²  (sum of squared residuals)
- SStot = Σ(y_i - ȳ)²    (total sum of squares)
- ȳ = mean(y)
```

### Residuals Calculation (Used in fit())

```
res_ = Σ(y_i - ŷ_i)²
```

---

## Dependencies

### External Libraries
- **numpy**: Array operations, linear algebra
- **pandas**: DataFrame/Series handling (optional, for better feature name support)

### Internal Dependencies
- None (LinearRegression is standalone)

---

## Usage Patterns

### Basic Usage
```python
from models import LinearRegression
import numpy as np

X = np.random.randn(100, 5)
y = np.random.randn(100)

model = LinearRegression()
model.fit(X, y)
predictions = model.predict(X)
score = model.score(X, y)
```

### With Train-Test Split
```python
from models import LinearRegression
from utilities import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = LinearRegression()
model.fit(X_train, y_train)
train_score = model.score(X_train, y_train)
test_score = model.score(X_test, y_test)
```

### Parameter Extraction and Transfer
```python
model1 = LinearRegression()
model1.fit(X_train, y_train)

# Extract parameters
params = model1.get_params()

# Transfer to another model
model2 = LinearRegression()
model2.set_params(**params)

# Now model2 has the same parameters as model1
```

---

## Testing Considerations

### Unit Test Areas
1. **Fitting**: Verify coefficients are computed correctly
2. **Prediction**: Verify predictions follow y = X·β + intercept
3. **Scoring**: Verify R² calculation
4. **Input Handling**: Test with different input types (ndarray, DataFrame, list)
5. **Edge Cases**: Single feature, single sample, perfect fit

### Integration Test Areas
1. **With train_test_split**: Full pipeline test
2. **With metrics**: Compare with utilities metrics
3. **With different data types**: pandas, numpy, lists
4. **Cross-validation scenarios**: Multiple fit/predict cycles

---

## Implementation Notes

1. **Matrix Inversion**: Uses `np.linalg.inv()` which may be numerically unstable for ill-conditioned matrices

2. **Type Handling**: Flexible input handling via `_get_feature_names()` preserves feature names when available

3. **Feature Names**: Automatically detects and stores feature names from DataFrames/Series

4. **Residuals**: Stored as scalar (`res_`) representing total sum of squared errors, not per-sample

5. **API Compatibility**: Follows scikit-learn conventions for ease of use and potential replacement

---

## File Modification History

- **_linear_regression.py**: Original implementation with all core methods

---

## References to This Implementation

- Main export: `models/__init__.py` (imports LinearRegression)
- Documentation: `docs/linear_regression.md` (detailed usage guide)
- Related utilities: `utilities/_metrics.py`, `utilities/_preprocessings.py`

