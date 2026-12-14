"""Isolation Forest anomaly model on the engineered features.

Input: a frame from ``engine.features.build_features``. The model sees ``FEATURE_COLUMNS``
only: never ``fraud_type``, IDs, coordinates or raw amounts, so it cannot learn the label
or memorise a shop.

Scoring: ``IsolationForest.score_samples`` gives a raw score where *lower* is more
anomalous. We flip it (``raw = -score_samples``) and map it to [0, 1] by its percentile
rank within the training distribution, stored on the artifact:

    ml_score = share of training rows with a raw score <= this row's raw score

So 0.99 means "more unusual than 99 % of the transactions the model was trained on". The
mapping is monotone, needs no tuned temperature, and is the same for any dataset scored
against one saved model.

Persistence: :func:`save` writes a joblib bundle holding the estimator, ``MODEL_VERSION``,
the ordered feature list, the sorted training raw scores and the training parameters.
:func:`load` refuses a bundle whose version or feature list does not match this code,
which stops a stale model from silently scoring a different feature layout.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import IsolationForest

from engine.features import FEATURE_COLUMNS, build_features, feature_matrix

MODEL_VERSION = "iforest-1.0.0"
ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = ROOT / "models" / "isolation_forest.joblib"


@dataclass(frozen=True)
class ModelParams:
    n_estimators: int = 300
    max_samples: int | str = 1024  # small subsamples isolate point anomalies better
    contamination: str | float = "auto"  # unused for scoring; we rank, not threshold
    random_state: int = 42


DEFAULT_PARAMS = ModelParams()


@dataclass
class ModelArtifact:
    estimator: IsolationForest
    version: str
    feature_columns: tuple[str, ...]
    train_raw_sorted: np.ndarray  # sorted -score_samples on the training rows
    params: dict = field(default_factory=dict)
    n_train: int = 0
    sklearn_version: str = sklearn.__version__

    def raw_score(self, features: pd.DataFrame) -> np.ndarray:
        """Higher = more anomalous (negated ``score_samples``)."""
        return -self.estimator.score_samples(feature_matrix(features))

    def score(self, features: pd.DataFrame) -> np.ndarray:
        """Anomaly score in [0, 1]: percentile rank of the raw score among training rows."""
        raw = self.raw_score(features)
        ref = self.train_raw_sorted
        return np.searchsorted(ref, raw, side="right") / len(ref)


def train(features: pd.DataFrame, params: ModelParams = DEFAULT_PARAMS) -> ModelArtifact:
    """Fit on ``FEATURE_COLUMNS`` of ``features`` (unsupervised; labels are ignored)."""
    if len(features) == 0:
        raise ValueError("cannot train on an empty frame")
    X = feature_matrix(features)
    est = IsolationForest(
        n_estimators=params.n_estimators,
        max_samples=min(params.max_samples, len(X)) if isinstance(params.max_samples, int) else params.max_samples,
        contamination=params.contamination,
        random_state=params.random_state,
        n_jobs=-1,
    )
    est.fit(X)
    raw = np.sort(-est.score_samples(X))
    return ModelArtifact(
        estimator=est,
        version=MODEL_VERSION,
        feature_columns=tuple(FEATURE_COLUMNS),
        train_raw_sorted=raw,
        params=asdict(params),
        n_train=len(X),
    )


def save(artifact: ModelArtifact, path: Path = DEFAULT_MODEL_PATH) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(asdict(artifact), path, compress=3)
    return path


def load(path: Path = DEFAULT_MODEL_PATH) -> ModelArtifact:
    bundle = joblib.load(Path(path))
    if bundle.get("version") != MODEL_VERSION:
        raise ValueError(f"model version {bundle.get('version')!r} != expected {MODEL_VERSION!r}; retrain")
    if tuple(bundle.get("feature_columns", ())) != tuple(FEATURE_COLUMNS):
        raise ValueError("model feature list does not match engine.features.FEATURE_COLUMNS; retrain")
    return ModelArtifact(**bundle)


def load_or_train(features: pd.DataFrame, path: Path = DEFAULT_MODEL_PATH) -> ModelArtifact:
    """Load the saved model if it is current, otherwise train on ``features`` and save."""
    try:
        return load(path)
    except (FileNotFoundError, ValueError, KeyError, TypeError):
        art = train(features)
        save(art, path)
        return art


def main() -> None:
    from engine.generate import DEFAULT_OUT

    f = build_features(pd.read_parquet(DEFAULT_OUT))
    art = train(f)
    path = save(art)
    loaded = load(path)
    s = loaded.score(f)
    assert np.allclose(s, art.score(f)), "reloaded model scores differently"
    f = f.assign(ml_score=s)
    print(f"saved {path.relative_to(ROOT)}  version={art.version}  n_train={art.n_train}")
    print(f"features: {', '.join(art.feature_columns)}")
    print(f.groupby("fraud_type", observed=True)["ml_score"].describe()[["count", "mean", "50%", "min"]].round(3).to_string())
    if "fraud_type" in f:
        from sklearn.metrics import average_precision_score, roc_auc_score

        y = (f["fraud_type"].astype(str) != "none").to_numpy()
        print(f"ROC-AUC={roc_auc_score(y, s):.3f}  avg precision={average_precision_score(y, s):.3f}  (base rate {y.mean():.3f})")


if __name__ == "__main__":
    main()
