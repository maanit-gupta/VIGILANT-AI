"""The scored dataset the API serves: built once at startup, then read-only.

``ScoredDataset.build`` runs the whole engine pipeline in one pass
(features -> rules + Isolation Forest -> blended risk -> leakage -> shop risk, peers,
trends, inspection queue, evaluation) and keeps every intermediate frame, so request
handlers only slice cached frames and never re-score.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from engine.evaluate import evaluate
from engine.features import build_features
from engine.inspection import QueueConfig, inspection_queue
from engine.leakage import transaction_leakage
from engine.model import load_or_train
from engine.peers import peer_scores
from engine.schema import FRAUD_TYPE
from engine.score import score
from engine.shop_risk import shop_scores
from engine.trends import rising_shops

log = logging.getLogger("vigilant.api")


@dataclass
class ScoredDataset:
    id: str
    name: str
    source: Path
    tx: pd.DataFrame  # scored transactions + leakage columns
    shops: pd.DataFrame  # engine.shop_risk.shop_scores
    peers: pd.DataFrame  # engine.peers.peer_scores
    rising: pd.DataFrame | None  # engine.trends.rising_shops (None if < 2 complete weeks)
    queue: pd.DataFrame  # engine.inspection.inspection_queue, every shop ranked
    metrics: dict | None  # engine.evaluate.evaluate (None when unlabelled)
    model_version: str
    scored_at: datetime
    build_seconds: float
    extra: dict = field(default_factory=dict)

    @classmethod
    def build(cls, path: Path, model_path: Path, dataset_id: str = "demo", name: str = "Synthetic Delhi PDS demo") -> "ScoredDataset":
        t0 = time.perf_counter()
        raw = pd.read_parquet(path)
        features = build_features(raw)
        model = load_or_train(features, model_path)
        tx = transaction_leakage(score(features, model=model))
        shops = shop_scores(tx)
        peers = peer_scores(tx)
        try:
            rising = rising_shops(tx)
        except ValueError as e:  # too few complete weeks for week-over-week trends
            log.warning("rising trends skipped: %s", e)
            rising = None
        queue = inspection_queue(tx, shops=shops, peers=peers, rising=rising, cfg=QueueConfig(top_n=0))
        metrics = evaluate(tx) if FRAUD_TYPE in tx else None
        elapsed = time.perf_counter() - t0
        log.info("scored %s (%d rows, %d shops) in %.1fs", dataset_id, len(tx), len(shops), elapsed)
        return cls(
            id=dataset_id,
            name=name,
            source=Path(path),
            tx=tx,
            shops=shops,
            peers=peers,
            rising=rising,
            queue=queue,
            metrics=metrics,
            model_version=model.version,
            scored_at=datetime.now(timezone.utc),
            build_seconds=round(elapsed, 2),
        )

    def summary(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "rows": int(len(self.tx)),
            "shops": int(len(self.shops)),
            "flagged": int(self.tx["flagged"].sum()),
            "labelled": self.metrics is not None,
            "model_version": self.model_version,
            "scored_at": self.scored_at.isoformat(),
            "build_seconds": self.build_seconds,
        }
