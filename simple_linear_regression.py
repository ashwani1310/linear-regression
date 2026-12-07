"""Fit and plot a one-feature linear regression from a CSV file.

The first column is the feature and the last column is the label.
"""
import argparse

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split


def plot(features, labels, model, title):
    plt.figure()
    plt.scatter(features, labels, color="pink")
    plt.plot(features, model.predict(features), color="green")
    plt.title(title)
    plt.xlabel("Feature")
    plt.ylabel("Label")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", help="path to a two-column CSV file with a header row")
    args = parser.parse_args()

    data = pd.read_csv(args.csv)
    features = data.iloc[:, [0]].values
    labels = data.iloc[:, -1].values

    # Hold out 20% of the rows to test the model on data it has not seen.
    x_train, x_test, y_train, y_test = train_test_split(
        features, labels, test_size=0.2, random_state=0
    )
    model = LinearRegression().fit(x_train, y_train)
    print(f"R^2 on the test set: {model.score(x_test, y_test):.3f}")

    plot(x_train, y_train, model, "Training set")
    plot(x_test, y_test, model, "Test set")
    plt.show()


if __name__ == "__main__":
    main()
