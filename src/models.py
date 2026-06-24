"""Definitions of the five traditional ML classifiers required by the brief.

Each entry in ``build_models`` returns a fresh ``sklearn``-compatible
estimator. Hyper-parameters are kept modest so the full pipeline runs
within a few minutes on a laptop, while still being representative of
the typical settings found in the literature.
"""
from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier


def build_models(random_state: int = 42) -> dict:
    return {
        "SVM":          SVC(kernel="rbf", C=5.0, gamma="scale",
                            probability=True, random_state=random_state),
        "RandomForest": RandomForestClassifier(n_estimators=300,
                                               max_depth=None,
                                               n_jobs=-1,
                                               random_state=random_state),
        "KNN":          KNeighborsClassifier(n_neighbors=3,
                                             weights="distance",
                                             n_jobs=-1),
        "NaiveBayes":   GaussianNB(),
        "XGBoost":      XGBClassifier(n_estimators=300,
                                      max_depth=6,
                                      learning_rate=0.1,
                                      objective="multi:softprob",
                                      tree_method="hist",
                                      eval_metric="mlogloss",
                                      n_jobs=-1,
                                      random_state=random_state),
    }
