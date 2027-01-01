# bsscl-gbm Tutorial

Every example on this page runs as it stands, one after the other.

## 1. Two classes

```python
import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from bsscl_gbm import BSSCLClassifier

X, y = make_classification(n_samples=10000, n_features=20, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = BSSCLClassifier(random_state=0)      # every setting is chosen automatically
model.fit(X_train, y_train)

print(model.score(X_test, y_test))           # accuracy
print(model.predict_proba(X_test)[:3])       # one column per class, in the order of model.classes_
print(model.params_)                         # the settings that were used
```

`HybridHistGBMNumbaV1_0_1`, the name from version 1.0.1, still works. It finds out by itself whether `y` holds classes or numbers.

## 2. Numbers

```python
from sklearn.datasets import make_regression
from bsscl_gbm import BSSCLRegressor

Xr, yr = make_regression(n_samples=5000, n_features=10, n_informative=5, noise=5, random_state=0)
reg = BSSCLRegressor(random_state=0).fit(Xr[:4000], yr[:4000])
print(reg.score(Xr[4000:], yr[4000:]))       # R²

robust = BSSCLRegressor(loss='mae', random_state=0).fit(Xr[:4000], yr[:4000])   # absolute error: outliers count less
```

## 3. More than two classes

Nothing to do: a softmax model with one tree per class and round is trained as soon as `y` has more than two values. Labels can be numbers or text.

```python
X3, y3 = make_classification(n_samples=5000, n_features=20, n_classes=5, n_informative=10, random_state=42)
names = np.array(['red', 'green', 'blue', 'black', 'white'])[y3]
multi = BSSCLClassifier(n_estimators=100, random_state=0).fit(X3[:4000], names[:4000])
print(multi.classes_, multi.predict(X3[4000:4005]))
```

## 4. Early stopping

Training stops when the loss on the validation data has not improved for `early_stopping_rounds` rounds. The model keeps the best round.

```python
X_fit, X_val, y_fit, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=0)
model = BSSCLClassifier(n_estimators=1000, early_stopping_rounds=20, random_state=0)
model.fit(X_fit, y_fit, eval_set=[(X_val, y_val)])
print(model.best_iteration_, min(model.val_loss_history_))
```

Do not use the test data for this: their score would look better than it is.

## 5. Categories

Name the columns that hold categories, by position or, for a pandas table, by name. Text and numbers both work.

```python
import pandas as pd

r = np.random.default_rng(0)
shop = pd.DataFrame({'city': r.choice(['Erlangen', 'Fürth', 'Nürnberg', 'Bamberg'], 2000), 'size': r.normal(100, 20, 2000)})
sold = ((shop['city'].isin(['Fürth', 'Bamberg'])) ^ (shop['size'] > 100)).astype(int)

model = BSSCLClassifier(categorical_features=['city'], random_state=0).fit(shop[:1500], sold[:1500])
print(model.score(shop[1500:], sold[1500:]))
```

The 254 most frequent categories of a column are used one by one; all others, and categories that appear later, share one place. Pandas columns of type `category` are found without being listed.

## 6. Missing values

Leave `np.nan` or `None` in the table. At every split the model tries both sides for the rows without a value and keeps the better one.

```python
X_gap = X_train.copy()
X_gap[r.random(X_gap.shape) < 0.2] = np.nan
print(BSSCLClassifier(random_state=0).fit(X_gap, y_train).score(X_test, y_test))
```

## 7. Imbalanced classes and row weights

```python
rare = (r.random(len(y_train)) < 0.03) | (y_train == 0)          # keep all of class 0 and 3 % of class 1
Xi, yi = X_train[rare], y_train[rare]
BSSCLClassifier(class_weight='balanced_sqrt').fit(Xi, yi)         # default: weight = (n / (classes * n_class)) ** 0.35
BSSCLClassifier(class_weight='balanced').fit(Xi, yi)              # the same with power 1
BSSCLClassifier(class_weight={1: 10.0}).fit(Xi, yi)               # your own weights
BSSCLClassifier().fit(Xi, yi, sample_weight=np.ones(len(yi)))     # one weight per row
```

Weights change the probabilities. For probabilities that match the real frequencies use `class_weight=None`.

## 8. Rules

```python
# 1 = the prediction may only rise with this column, -1 = only fall, 0 = free
model = BSSCLRegressor(monotone_constraints={0: 1, 3: -1}, random_state=0).fit(Xr, yr)

# columns may only work together in one branch when they share a group
model = BSSCLRegressor(interaction_constraints=[[0, 1, 2], [3, 4]], random_state=0).fit(Xr, yr)
```

## 9. scikit-learn tools

```python
from sklearn.model_selection import GridSearchCV, cross_val_score

print(cross_val_score(BSSCLClassifier(random_state=0), X_train, y_train, cv=5, scoring='roc_auc'))
search = GridSearchCV(BSSCLClassifier(random_state=0), {'max_depth': [3, 6], 'learning_rate': [0.05, 0.1]}, cv=3)
print(search.fit(X_train, y_train).best_params_)
```

## 10. Ranking

`y` holds the grade of each row (0 = not relevant) and `group` the number of rows of each query.

```python
from bsscl_gbm import BSSCLRanker

Xq, grade = Xr[:4000], np.digitize(yr[:4000], np.quantile(yr, [0.5, 0.8]))
ranker = BSSCLRanker(random_state=0).fit(Xq, grade, group=[20] * 200)
print(ranker.predict(Xq[:20]))               # scores: sort the rows of one query by them
```

## 11. Look inside

```python
model = BSSCLClassifier(random_state=0).fit(X_train, y_train)
print(model.feature_importances_.round(3))   # share of the total gain
parts = model.predict_contributions(X_test)  # how much each column moves the raw score; the last column is the start value
```

With `pip install shap`: `model.get_shap_explainer().shap_values(X_test)`.

## 12. Save and use elsewhere

```python
model.save_model('model.json')               # text file, exact to the last digit
again = BSSCLClassifier.load_model('model.json')
assert (again.predict_proba(X_test) == model.predict_proba(X_test)).all()
```

`pickle` and `joblib` work too. `model.export_to_onnx('model.onnx')` writes a file for C++, C#, Java or Rust programs (`pip install onnx`). Add `dtype='float64'` when those programs send 64-bit numbers.

In a server call `model.warmup()` once at the start, and set `n_jobs=1` when several workers share one computer.

## 13. Speed

* The first training after the installation compiles the program (about 10 seconds, about 20 for large tables). The result is kept on the disk, so the next program starts at once.
* All cores are used when a table is big enough; `n_jobs` limits them. The number of cores never changes a result.
* Several trainings at the same time (threads, processes or other programs) do not block each other: the library measures now and then whether the other cores are free.
