"""Feature extraction for MNIST digit images.

Two feature representations are produced:

* Raw flattened pixel intensities (scaled to [0, 1]) — baseline.
* Histogram of Oriented Gradients (HOG, Dalal & Triggs, 2005) — the
  canonical handcrafted descriptor for digit recognition.

HOG parameters follow the values used by Ebrahimzadeh & Jampour (2014)
for MNIST: 14x14 cell, 2x2 block, 9 orientation bins on the 28x28 image.
"""
from __future__ import annotations

import numpy as np
from skimage.feature import hog


def hog_features(images: np.ndarray) -> np.ndarray:
    feats = []
    for img in images:
        f = hog(
            img,
            orientations=9,
            pixels_per_cell=(7, 7),
            cells_per_block=(2, 2),
            block_norm="L2-Hys",
            feature_vector=True,
        )
        feats.append(f)
    return np.asarray(feats, dtype=np.float32)


def pixel_features(images: np.ndarray) -> np.ndarray:
    return (images.reshape(images.shape[0], -1).astype(np.float32)) / 255.0


if __name__ == "__main__":
    from data_loader import load_mnist
    Xtr, Xte, _, _ = load_mnist(n_train=200, n_test=50)
    hf = hog_features(Xtr)
    print("HOG feature shape:", hf.shape)
