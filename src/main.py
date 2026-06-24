
"""End-to-end pipeline: data → features → train 5 models → evaluate → save."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
PROJECT = SRC.parent
RESULTS = PROJECT / "results"
FIGURES = RESULTS / "figures"
MODELS_DIR = PROJECT / "saved_models"
FIGURES.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

from data_loader import load_mnist                            
from feature_extraction import hog_features, pixel_features   
from models import build_models                               
from evaluation import (                                      
    cm_from,
    compute_metrics,
    plot_confusion,
    plot_metric_comparison,
    plot_sample_grid,
)


def main() -> None:
    rng = 42
    print("[1/5] Loading MNIST …")
    X_train_img, X_test_img, y_train, y_test = load_mnist(
        n_train=10000, n_test=2000, random_state=rng)
    print("       train:", X_train_img.shape, " test:", X_test_img.shape)

    plot_sample_grid(X_train_img, y_train, FIGURES / "sample_digits.png")

    print("[2/5] Extracting HOG features …")
    t0 = time.time()
    X_train = hog_features(X_train_img)
    X_test  = hog_features(X_test_img)
    print(f"       HOG dim: {X_train.shape[1]}  "
          f"({time.time() - t0:.1f}s)")

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    print("[3/5] Training models …")
    models = build_models(random_state=rng)
    classes = np.arange(10)

    rows = []
    timings = {}
    for name, clf in models.items():
        t0 = time.time()
        clf.fit(X_train_s, y_train)
        train_t = time.time() - t0

        t0 = time.time()
        y_pred = clf.predict(X_test_s)
        pred_t = time.time() - t0

        if hasattr(clf, "predict_proba"):
            y_proba = clf.predict_proba(X_test_s)
        else:
            y_proba = None

        m = compute_metrics(y_test, y_pred, y_proba, classes=classes)
        m["Model"] = name
        m["TrainTime(s)"] = round(train_t, 2)
        m["PredictTime(s)"] = round(pred_t, 2)
        rows.append(m)
        timings[name] = (train_t, pred_t)

        plot_confusion(cm_from(y_test, y_pred), name,
                       FIGURES / f"cm_{name}.png")
        joblib.dump(clf, MODELS_DIR / f"{name}.joblib")
        print(f"       {name:13s} "
              f"acc={m['Accuracy']:.4f}  f1={m['F1']:.4f}  "
              f"auc={m['AUC']:.4f}  "
              f"train={train_t:.1f}s pred={pred_t:.2f}s")

    df = pd.DataFrame(rows)[["Model", "Accuracy", "Precision", "Recall",
                             "F1", "AUC", "TrainTime(s)", "PredictTime(s)"]]
    df = df.sort_values("Accuracy", ascending=False).reset_index(drop=True)

    print("[4/5] Saving metrics table …")
    df.to_csv(RESULTS / "metrics.csv", index=False)
    df.round(4).to_markdown(RESULTS / "metrics.md", index=False)
    print(df.round(4).to_string(index=False))

    print("[5/5] Saving comparison plot and scaler …")
    plot_metric_comparison(df, FIGURES / "comparison.png")
    joblib.dump(scaler, MODELS_DIR / "scaler.joblib")
    print("Done. Results in:", RESULTS)
    print("Models in:", MODELS_DIR)


if __name__ == "__main__":
    main()
