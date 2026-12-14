"""FastAPI app: CORS for the web origin, env settings, demo dataset scored once at startup.

Run locally::

    uvicorn api.main:app --reload            # http://localhost:8000/docs

Infrastructure endpoints (``/health``, ``/datasets``) plus the analytics endpoints
(``/overview``, ``/shops``, ``/shops/{id}``, ``/metrics``, ``/queue``, ``/map``, ``/alerts``). Every analytics handler gets the cached
:class:`api.state.ScoredDataset` from :func:`get_dataset` and slices it via :mod:`api.views`.
Responses are typed by the Pydantic models in :mod:`api.schemas`; verify the contract with
``python -m api.check_openapi`` (add ``--write docs/openapi.json`` to export it).
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware

from api.settings import Settings, get_settings
from api import schemas as S, views
from api.state import ScoredDataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

API_VERSION = "2.0.0"
NOT_FOUND = {404: {"model": S.ErrorDetail, "description": "Unknown dataset, shop or district"}}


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
    def health(request: Request) -> S.Health:
        ready = bool(getattr(request.app.state, "datasets", None))
        return {"status": "ok" if ready else "starting", "version": API_VERSION}

    @app.get("/datasets", tags=["meta"])
    def datasets(request: Request) -> list[S.DatasetSummary]:
        return [d.summary() for d in request.app.state.datasets.values()]

    @app.get("/datasets/{dataset_id}", tags=["meta"], responses=NOT_FOUND)
    def dataset(dataset_id: str, request: Request) -> S.DatasetSummary:
        return get_dataset(request, dataset_id).summary()

    @app.get("/overview", tags=["analytics"], responses=NOT_FOUND)
    def overview(
        ds: ScoredDataset = Depends(get_dataset),
        district: str | None = Query(None, description="Scope to one district; omit or 'all' for every district"),
    ) -> S.Overview:
        """KPIs, integrity gauge, flagged cases by cause, monthly/weekly/daily trend and weekday x hour heatmap."""
        return _call(views.overview, ds, district)

    @app.get("/shops", tags=["analytics"], responses=NOT_FOUND)
    def shops(
        ds: ScoredDataset = Depends(get_dataset),
        district: str | None = None,
        band: Literal["high", "elevated", "low"] | None = None,
        cause: str | None = Query(None, description="Top contributing cause, e.g. hoarding"),
        rising: bool | None = Query(None, description="Only shops whose risk is (not) rising week over week"),
        q: str | None = Query(None, max_length=64, description="Search shop ID or district"),
        sort: str = Query("rank", description=f"One of: {', '.join(views.SHOP_SORTS)}"),
        order: Literal["asc", "desc"] | None = None,
        page: int = Query(1, ge=1),
        page_size: int = Query(25, ge=1, le=200),
    ) -> S.ShopPage:
        """Shop table: filter, sort and paginate shop-level risk, leakage and queue position."""
        return _call(
            views.shop_list, ds, district=district, band=band, cause=cause, rising=rising, q=q, sort=sort, order=order, page=page, page_size=page_size
        )

    @app.get("/shops/{shop_id}", tags=["analytics"], responses=NOT_FOUND)
    def shop(
        shop_id: str,
        ds: ScoredDataset = Depends(get_dataset),
        flagged_only: bool = False,
        limit: int = Query(100, ge=1, le=1000),
        offset: int = Query(0, ge=0),
    ) -> S.Dossier:
        """Shop dossier: score breakdown, evidence, peers, risk timeline, leakage and transaction log."""
        return _call(views.dossier, ds, shop_id, flagged_only=flagged_only, limit=limit, offset=offset)

    @app.get("/metrics", tags=["model"], responses=NOT_FOUND)
    def metrics(ds: ScoredDataset = Depends(get_dataset)) -> S.Metrics:
        """Evaluation against labels (overall, per type, cause confusion, PR curve) and a 0.01-step threshold curve."""
        return _call(views.metrics, ds)

    @app.get("/queue", tags=["analytics"], responses=NOT_FOUND)
    def queue(
        request: Request,
        ds: ScoredDataset = Depends(get_dataset),
        district: str | None = None,
        limit: int | None = Query(None, ge=1, le=500, description="Default: VIGILANT_QUEUE_TOP_N"),
        offset: int = Query(0, ge=0),
        include_zero: bool = Query(False, description="Also list shops with no expected recovery"),
    ) -> S.Queue:
        """Inspection queue ranked by expected recovery (leakage x confidence), with reasons."""
        n = limit or request.app.state.settings.queue_top_n
        return _call(views.queue, ds, district=district, limit=n, offset=offset, include_zero=include_zero)

    @app.get("/map", tags=["analytics"], responses=NOT_FOUND)
    def map_(
        ds: ScoredDataset = Depends(get_dataset),
        district: str | None = None,
        band: Literal["high", "elevated", "low"] | None = None,
    ) -> S.MapData:
        """Shop points with risk, leakage, volume and district; shops without coordinates under ``unmapped``."""
        return _call(views.map_points, ds, district=district, band=band)

    @app.get("/alerts", tags=["analytics"], responses=NOT_FOUND)
    def alerts(
        ds: ScoredDataset = Depends(get_dataset),
        district: str | None = None,
        type: Literal["new_high_risk", "rising", "threshold_breach"] | None = None,
        severity: Literal["critical", "high", "medium"] | None = None,
        window_hours: int = Query(24, ge=1, le=24 * 31, description="Look-back for threshold breaches, from the latest sale"),
        limit: int = Query(50, ge=1, le=500),
    ) -> S.Alerts:
        """Bell feed: new high-risk shops, week-over-week rising shops and policy threshold breaches."""
        return _call(views.alerts, ds, district=district, type=type, severity=severity, window_hours=window_hours, limit=limit)

    return app


def _call(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except views.NotFound as e:
        raise HTTPException(status_code=404, detail=str(e.args[0])) from e
    except views.BadRequest as e:
        raise HTTPException(status_code=422, detail=str(e)) from e


app = create_app()
