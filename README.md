# Linear Regression Examples

Two short Python examples using scikit-learn and statsmodels. Each one reads a CSV file with a header row and the label in the last column.

```bash
pip install -r requirements.txt
```

## Simple linear regression

Fits a line to one feature (the first column), reports R² on held-out data, and plots the training and test sets.

```bash
python simple_linear_regression.py data.csv
```

## Multiple linear regression

Fits several features, then uses backward elimination to drop the ones that are not statistically significant. Text columns are one-hot encoded automatically.

```bash
python multiple_linear_regression.py data.csv --threshold 0.05
```

These were some of my first machine learning exercises, from 2017.
