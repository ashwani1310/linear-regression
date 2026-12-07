"""Fit a multi-feature linear regression from a CSV file, then simplify it.

The last column is the label. Text columns are one-hot encoded. Backward
elimination then removes features that are not statistically significant.
"""
import argparse

import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split


def backward_elimination(features, labels, threshold):
    """Drop the feature with the highest p-value until all are below threshold."""
    selected = sm.add_constant(features)
    while True:
        result = sm.OLS(labels, selected).fit()
        p_values = result.pvalues.drop("const", errors="ignore")
        if p_values.empty or p_values.max() <= threshold:
            return result
        selected = selected.drop(columns=p_values.idxmax())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", help="path to a CSV file with a header row")
    parser.add_argument("--threshold", type=float, default=0.05, help="p-value cutoff")
    args = parser.parse_args()

    data = pd.read_csv(args.csv)
    labels = data.iloc[:, -1]
    # Drop one dummy column per category so the columns are not collinear.
    features = pd.get_dummies(data.iloc[:, :-1], drop_first=True, dtype=float)

    x_train, x_test, y_train, y_test = train_test_split(
        features, labels, test_size=0.2, random_state=0
    )
    model = LinearRegression().fit(x_train, y_train)
    print(f"R^2 on the test set: {model.score(x_test, y_test):.3f}")
    print(backward_elimination(x_train, y_train, args.threshold).summary())


if __name__ == "__main__":
    main()
