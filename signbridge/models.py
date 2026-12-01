"""Classifier factory (scikit-learn) + common helpers. Torch models live in torch_models.py."""
from __future__ import annotations
import time, warnings
import numpy as np
warnings.filterwarnings("ignore", message="The `probability` parameter was deprecated")
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier


def make_sklearn(name: str, seed: int = 42, fast: bool = False):
    if name == "svm":
        return make_pipeline(StandardScaler(), SVC(C=10, kernel="rbf", gamma="scale", probability=True, random_state=seed))
    if name == "rf":
        return RandomForestClassifier(n_estimators=120 if fast else 300, class_weight="balanced", n_jobs=-1, random_state=seed)
    if name == "mlp":
        return make_pipeline(StandardScaler(), MLPClassifier((256, 128), batch_size=256, max_iter=100,
                                                              early_stopping=True, random_state=seed))
    if name == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=400, C=1.0))
    if name == "knn":
        return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=1))
    raise KeyError(name)


def fit_timed(model, X, y):
    t = time.perf_counter()
    model.fit(X, y)
    return time.perf_counter() - t


def full_proba(model, X, n_classes=26):
    """predict_proba padded to n_classes columns (a class missing from train gets 0)."""
    p = model.predict_proba(X)
    cls = np.asarray(getattr(model, "classes_", np.arange(p.shape[1])))
    if p.shape[1] == n_classes and np.array_equal(cls, np.arange(n_classes)):
        return p
    out = np.zeros((len(X), n_classes)); out[:, cls] = p
    return out


def accuracy(model, X, y):
    return float((model.predict(X) == y).mean())
