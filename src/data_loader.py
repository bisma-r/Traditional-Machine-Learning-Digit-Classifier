"""MNIST data loader with deterministic subsampling.

The original MNIST dataset (LeCun et al., 1998) contains 60,000 training
and 10,000 testing 28x28 grayscale images of digits 0-9. We subsample to
keep the runtime of five classifiers + HOG extraction reasonable while
remaining statistically representative.
"""
from __future__ import annotations

import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split


def load_mnist(
    n_train: int = 10000,
    n_test: int = 2000,
    random_state: int = 42,
):
    """Return stratified (X_train, X_test, y_train, y_test) as 28x28 uint8."""
    mnist = fetch_openml("mnist_784", version=1, as_frame=False, parser="liac-arff")
    X = mnist.data.astype(np.uint8).reshape(-1, 28, 28)
    y = mnist.target.astype(np.int64)

    X_train_full, X_test_full, y_train_full, y_test_full = train_test_split(
        X, y, test_size=10000, random_state=random_state, stratify=y
    )

    X_train, _, y_train, _ = train_test_split(
        X_train_full,
        y_train_full,
        train_size=n_train,
        random_state=random_state,
        stratify=y_train_full,
    )
    X_test, _, y_test, _ = train_test_split(
        X_test_full,
        y_test_full,
        train_size=n_test,
        random_state=random_state,
        stratify=y_test_full,
    )
    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    Xtr, Xte, ytr, yte = load_mnist()
    print("train:", Xtr.shape, ytr.shape, " test:", Xte.shape, yte.shape)
    print("class distribution (train):", np.bincount(ytr))
