# Multiple Linear Regression

A short example that fits a linear regression with several features, then uses backward elimination to drop the ones that are not statistically significant. It uses scikit-learn and statsmodels.

```bash
pip install -r requirements.txt
python multiple_linear_regression.py data.csv --threshold 0.05
```

The CSV needs a header row, with the label in the last column. Text columns are one-hot encoded automatically.

This was one of my first machine learning exercises, from 2017. See also [Simple Linear Regression](https://github.com/ashwani1310/Simple-Linear-Regression).
