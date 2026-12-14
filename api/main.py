"""FastAPI app: CORS for the web origin, env settings, demo dataset scored once at startup.

Run locally::

    uvicorn api.main:app --reload            # http://localhost:8000/docs

Endpoints in this module are infrastructure only (``/health``, ``/datasets``); the
analytics endpoints are added on top of :func:`get_dataset`, which hands every handler
the cached :class:`api.state.ScoredDataset`.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

from api.settings import Settings, get_settings
from api.state import ScoredDataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

API_VERSION = "2.0.0"


@asynccontextmanager
async def lifespan(app: FastAPI):
    s: Settings = app.state.settings
    app.state.datasets = {"demo": ScoredDataset.build(s.dataset_path, s.model_path)}
    yield
    app.state.datasets.clear()


def get_dataset(request: Request, dataset: str = "demo") -> ScoredDataset:
    """Dependency: the cached scored dataset (``?dataset=`` selects one; default ``demo``)."""
    ds = getattr(request.app.state, "datasets", {}).get(dataset)
    if ds is None:
        raise HTTPException(status_code=404, detail=f"unknown dataset {dataset!r}")
    return ds


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    app = FastAPI(
        title="VIGILANT-AI API",
        version=API_VERSION,
        summary="PDS fraud detection: scored transactions, shop risk, inspection queue and model evaluation.",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_origin_regex=settings.cors_origin_regex,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    @app.get("/health", tags=["meta"])
    def health(request: Request) -> dict:
        ready = bool(getattr(request.app.state, "datasets", None))
        return {"status": "ok" if ready else "starting", "version": API_VERSION}

    @app.get("/datasets", tags=["meta"])
    def datasets(request: Request) -> list[dict]:
        return [d.summary() for d in request.app.state.datasets.values()]

    @app.get("/datasets/{dataset_id}", tags=["meta"])
    def dataset(dataset_id: str, request: Request) -> dict:
        return get_dataset(request, dataset_id).summary()

    return app


app = create_app()
