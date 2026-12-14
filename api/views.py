"""Read-only views over a :class:`api.state.ScoredDataset` (no re-scoring).

Each function slices the cached frames and returns JSON-ready dicts for one endpoint:

* :func:`overview`  -> ``GET /overview``     KPIs, integrity gauge, cause composition, trends, heatmap
* :func:`shop_list` -> ``GET /shops``        filter / sort / paginate the shop table
* :func:`dossier`   -> ``GET /shops/{id}``   scores, evidence, peers, timeline, transactions
* :func:`alerts`    -> ``GET /alerts``       bell feed: new high-risk, rising, threshold breaches

Integrity score (overview gauge) = ``100 x (1 - flagged kg / distributed kg)`` within the scope:
the share of grain that left the shops in sales the model did not flag. It is auditable from the
transaction table and moves only when flagged volume moves.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from api.state import ScoredDataset
from engine.evaluate import binary_metrics
from engine.inspection import queue_items
from engine.leakage import MONTH, aggregate
from engine.peers import peer_comparison
from engine.rules import evidence_dicts
from engine.schema import (
    AMOUNT,
    BENEFICIARY_ID,
    DISTRICT,
    FRAUD_TYPE,
    ITEM,
    LAT,
    LON,
    QUANTITY_KG,
    SHOP_ID,
    TIMESTAMP,
    TRANSACTION_ID,
)
from engine.score import CAUSES
from engine.shop_risk import shop_breakdown
from engine.trends import DAY, WEEK, WEEK_END, WEEK_START, daily, shop_trend, weekly

WEEKDAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")

# Sortable columns for GET /shops (public name -> frame column).
SHOP_SORTS: dict[str, str] = {
    "rank": "rank",
    "shop_risk": "shop_risk",
    "risk_index": "risk_index",
    "leakage": "leakage_inr",
    "value_under_review": "value_under_review_inr",
    "expected_recovery": "expected_recovery",
    "flagged": "n_flagged",
    "txns": "n_txns",
    "volume": "volume_kg",
    "flag_share": "txn_flag_share",
    "peer_outliers": "n_peer_outliers",
    "shop_id": SHOP_ID,
    "district": DISTRICT,
}
BANDS = ("high", "elevated", "low")


class NotFound(KeyError):
    """Unknown shop / district; mapped to HTTP 404 by the router."""


class BadRequest(ValueError):
    """Invalid filter or sort value; mapped to HTTP 422 by the router."""


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------


def _num(x: Any, nd: int | None = None) -> float | None:
    """Float for JSON (NaN/inf -> None), optionally rounded."""
    if x is None:
        return None
    try:
        f = float(x)
    except (TypeError, ValueError):
        return None
    if math.isnan(f) or math.isinf(f):
        return None
    return round(f, nd) if nd is not None else f


def _iso(ts: Any) -> str | None:
    return None if ts is None or pd.isna(ts) else pd.Timestamp(ts).isoformat()


def districts(ds: ScoredDataset) -> list[str]:
    return sorted(ds.tx[DISTRICT].astype(str).unique().tolist())


def _check_district(ds: ScoredDataset, district: str | None) -> str | None:
    if district in (None, "", "all"):
        return None
    if district not in districts(ds):
        raise NotFound(f"unknown district {district!r}")
    return district


def _scope(ds: ScoredDataset, district: str | None) -> pd.DataFrame:
    return ds.tx if district is None else ds.tx[ds.tx[DISTRICT].astype(str) == district]


# --------------------------------------------------------------------------------------
# GET /overview
# --------------------------------------------------------------------------------------


def _kpis(tx: pd.DataFrame, ds: ScoredDataset, district: str | None) -> dict:
    flagged = tx["flagged"].astype(bool)
    n = int(len(tx))
    out = {
        "transactions": n,
        "flagged": int(flagged.sum()),
        "flag_rate": _num(flagged.mean() if n else 0.0, 4),
        "leakage_inr": _num(tx["leakage_inr"].sum(), 2),
        "leakage_flagged_inr": _num(tx.loc[flagged, "leakage_inr"].sum(), 2),
        "value_under_review_inr": _num(tx["value_under_review_inr"].sum(), 2),
        "volume_kg": _num(tx[QUANTITY_KG].clip(lower=0).sum(), 2),
        "shops": int(tx[SHOP_ID].nunique()),
        "precision": None,
        "recall": None,
        "labelled": FRAUD_TYPE in tx,
    }
    if FRAUD_TYPE in tx and n:
        y = (tx[FRAUD_TYPE].astype(str) != "none").to_numpy()
        m = binary_metrics(y, flagged.to_numpy())
        out["precision"], out["recall"] = m["precision"], m["recall"]
    out["metrics_scope"] = "district" if district else "all"
    return out


def _integrity(tx: pd.DataFrame, shops: pd.DataFrame) -> dict:
    kg = tx[QUANTITY_KG].clip(lower=0)
    total = float(kg.sum())
    flagged_kg = float(kg[tx["flagged"].astype(bool)].sum())
    score = 100.0 * (1.0 - flagged_kg / total) if total > 0 else 100.0
    bands = shops["band"].value_counts()
    high, elevated = int(bands.get("high", 0)), int(bands.get("elevated", 0))
    if high == 0 and elevated == 0:
        verdict = "No shop stands out from the network rate."
    else:
        verdict = f"{high} high-risk and {elevated} elevated shop{'s' if elevated != 1 else ''} out of {len(shops)}; {100 - score:.1f}% of grain moved in flagged sales."
    return {
        "score": round(score, 1),
        "flagged_kg": round(flagged_kg, 2),
        "volume_kg": round(total, 2),
        "high_shops": high,
        "elevated_shops": elevated,
        "verdict": verdict,
        "formula": "100 x (1 - flagged kg / distributed kg)",
    }


def _composition(tx: pd.DataFrame) -> list[dict]:
    f = tx[tx["flagged"].astype(bool)]
    total = len(f)
    g = f.groupby(f["primary_cause"].astype(str)).agg(count=("risk", "size"), leakage_inr=("leakage_inr", "sum"), value_inr=("value_under_review_inr", "sum"))
    rows = []
    for cause in CAUSES:
        if cause not in g.index:
            continue
        r = g.loc[cause]
        rows.append(
            {
                "cause": cause,
                "count": int(r["count"]),
                "share": round(int(r["count"]) / total, 4) if total else 0.0,
                "leakage_inr": round(float(r["leakage_inr"]), 2),
                "value_under_review_inr": round(float(r["value_inr"]), 2),
            }
        )
    return sorted(rows, key=lambda d: (-d["count"], d["cause"]))


def _trend(tx: pd.DataFrame) -> dict:
    monthly = aggregate(tx, MONTH).sort_values(MONTH, ignore_index=True)
    d = daily(tx, "network")
    out = {
        "monthly": [
            {
                "month": str(r[MONTH]),
                "transactions": int(r["n_txns"]),
                "flagged": int(r["n_flagged"]),
                "leakage_inr": float(r["leakage_inr"]),
                "leakage_flagged_inr": float(r["leakage_flagged_inr"]),
                "value_under_review_inr": float(r["value_under_review_inr"]),
            }
            for _, r in monthly.iterrows()
        ],
        "weekly": [],
        "daily": [
            {
                "day": r[DAY].date().isoformat(),
                "transactions": int(r["n_txns"]),
                "flagged": int(r["n_flagged"]),
                "risk_share": float(r["risk_share"]),
                "leakage_inr": float(r["leakage_inr"]),
            }
            for _, r in d.iterrows()
        ],
    }
    try:
        w = weekly(tx, "network").sort_values(WEEK, ascending=False)
    except ValueError:  # too little data for complete weeks
        w = None
    if w is not None:
        out["weekly"] = [
            {
                "week": int(r[WEEK]),
                "start": r[WEEK_START].date().isoformat(),
                "end": r[WEEK_END].date().isoformat(),
                "partial": bool(r["partial"]),
                "transactions": int(r["n_txns"]),
                "flagged": int(r["n_flagged"]),
                "risk_share": float(r["risk_share"]),
                "leakage_inr": float(r["leakage_inr"]),
            }
            for _, r in w.iterrows()
        ]
    return out


def _heatmap(tx: pd.DataFrame) -> dict:
    ts = pd.to_datetime(tx[TIMESTAMP])
    wd = ts.dt.weekday.to_numpy()
    hr = ts.dt.hour.to_numpy()
    flagged = tx["flagged"].to_numpy(bool)
    night = tx["is_night"].to_numpy(bool) if "is_night" in tx else np.zeros(len(tx), bool)
    counts = np.zeros((7, 24), dtype=int)
    fcounts = np.zeros((7, 24), dtype=int)
    ncounts = np.zeros((7, 24), dtype=int)
    np.add.at(counts, (wd, hr), 1)
    np.add.at(fcounts, (wd, hr), flagged.astype(int))
    np.add.at(ncounts, (wd, hr), night.astype(int))
    cells = [
        {"weekday": int(d), "hour": int(h), "transactions": int(counts[d, h]), "flagged": int(fcounts[d, h]), "off_hours": bool(ncounts[d, h] > 0)}
        for d in range(7)
        for h in range(24)
    ]
    off = [c for c in cells if c["off_hours"] and c["transactions"] > 0]
    callout = None
    if off:
        top = max(off, key=lambda c: (c["transactions"], c["flagged"], -c["weekday"], -c["hour"]))
        callout = {
            **top,
            "label": f"{WEEKDAYS[top['weekday']]} {top['hour']:02d}:00–{(top['hour'] + 1) % 24:02d}:00",
            "note": f"Busiest off-hours slot: {top['transactions']} sales, {top['flagged']} flagged.",
        }
    return {"weekdays": list(WEEKDAYS), "hours": list(range(24)), "cells": cells, "max": int(counts.max()) if len(tx) else 0, "off_hours_callout": callout}


def _district_rows(ds: ScoredDataset) -> list[dict]:
    agg = aggregate(ds.tx, DISTRICT)
    shops = ds.shops.groupby(DISTRICT).agg(shops=(SHOP_ID, "size"), high=("band", lambda s: int((s == "high").sum())))
    return [
        {
            "district": str(r[DISTRICT]),
            "transactions": int(r["n_txns"]),
            "flagged": int(r["n_flagged"]),
            "leakage_inr": float(r["leakage_inr"]),
            "shops": int(shops.loc[r[DISTRICT], "shops"]) if r[DISTRICT] in shops.index else 0,
            "high_risk_shops": int(shops.loc[r[DISTRICT], "high"]) if r[DISTRICT] in shops.index else 0,
        }
        for _, r in agg.iterrows()
    ]


def overview(ds: ScoredDataset, district: str | None = None) -> dict:
    district = _check_district(ds, district)
    tx = _scope(ds, district)
    shops = ds.shops if district is None else ds.shops[ds.shops[DISTRICT] == district]
    return {
        "dataset": ds.id,
        "scored_at": ds.scored_at.isoformat(),
        "model_version": ds.model_version,
        "scope": {"district": district, "districts": _district_rows(ds)},
        "period": {"start": _iso(tx[TIMESTAMP].min()), "end": _iso(tx[TIMESTAMP].max())},
        "kpis": _kpis(tx, ds, district),
        "integrity": _integrity(tx, shops),
        "composition": _composition(tx),
        "trend": _trend(tx),
        "heatmap": _heatmap(tx),
    }


# --------------------------------------------------------------------------------------
# GET /shops
# --------------------------------------------------------------------------------------


def _shop_table(ds: ScoredDataset) -> pd.DataFrame:
    """Shop scores joined with peer outliers, trend verdict, queue position and location (cached)."""
    cached = ds.extra.get("shop_table")
    if cached is not None:
        return cached
    t = ds.shops.copy()
    t = t.merge(ds.peers[[SHOP_ID, "n_peer_outliers", "peer_outliers"]], on=SHOP_ID, how="left")
    if ds.rising is not None:
        t = t.merge(ds.rising[[SHOP_ID, "rising", "change"]].rename(columns={"change": "wow_change"}), on=SHOP_ID, how="left")
    else:
        t["rising"], t["wow_change"] = False, np.nan
    t = t.merge(ds.queue[[SHOP_ID, "queue_rank", "expected_recovery", "confidence"]], on=SHOP_ID, how="left")
    loc = ds.tx.groupby(ds.tx[SHOP_ID].astype(str))[[LAT, LON]].median()
    t = t.merge(loc, left_on=SHOP_ID, right_index=True, how="left")
    t["rising"] = t["rising"].fillna(False).astype(bool)
    t["n_peer_outliers"] = t["n_peer_outliers"].fillna(0).astype(int)
    ds.extra["shop_table"] = t
    return t


def _shop_row(r: pd.Series) -> dict:
    return {
        "shop_id": str(r[SHOP_ID]),
        "district": str(r[DISTRICT]),
        "rank": int(r["rank"]),
        "shop_risk": float(r["shop_risk"]),
        "risk_index": float(r["risk_index"]),
        "band": str(r["band"]),
        "top_cause": str(r["top_cause"]),
        "n_txns": int(r["n_txns"]),
        "n_flagged": int(r["n_flagged"]),
        "txn_flag_share": float(r["txn_flag_share"]),
        "volume_kg": float(r["volume_kg"]),
        "leakage_inr": float(r["leakage_inr"]),
        "value_under_review_inr": float(r["value_under_review_inr"]),
        "expected_recovery_inr": _num(r.get("expected_recovery"), 2),
        "queue_rank": None if pd.isna(r.get("queue_rank")) else int(r["queue_rank"]),
        "rising": bool(r["rising"]),
        "wow_change": _num(r.get("wow_change"), 4),
        "n_peer_outliers": int(r["n_peer_outliers"]),
        "last_flagged_at": _iso(r["last_flagged_at"]),
        "lat": _num(r.get(LAT), 6),
        "lon": _num(r.get(LON), 6),
    }


def shop_list(
    ds: ScoredDataset,
    *,
    district: str | None = None,
    band: str | None = None,
    cause: str | None = None,
    rising: bool | None = None,
    q: str | None = None,
    sort: str = "rank",
    order: str | None = None,
    page: int = 1,
    page_size: int = 25,
) -> dict:
    t = _shop_table(ds)
    district = _check_district(ds, district)
    if district:
        t = t[t[DISTRICT] == district]
    if band:
        if band not in BANDS:
            raise BadRequest(f"band must be one of {BANDS}")
        t = t[t["band"] == band]
    if cause:
        if cause not in (*CAUSES, "none"):
            raise BadRequest(f"cause must be one of {(*CAUSES, 'none')}")
        t = t[t["top_cause"] == cause]
    if rising is not None:
        t = t[t["rising"] == rising]
    if q:
        needle = q.strip().lower()
        t = t[t[SHOP_ID].str.lower().str.contains(needle, regex=False) | t[DISTRICT].str.lower().str.contains(needle, regex=False)]
    if sort not in SHOP_SORTS:
        raise BadRequest(f"sort must be one of {tuple(SHOP_SORTS)}")
    if order not in (None, "asc", "desc"):
        raise BadRequest("order must be 'asc' or 'desc'")
    col = SHOP_SORTS[sort]
    # Default direction: ascending for rank / ids / names, descending for magnitudes.
    asc = order == "asc" if order else sort in ("rank", "shop_id", "district")
    t = t.sort_values([col, "rank"], ascending=[asc, True], na_position="last", kind="mergesort")
    total = int(len(t))
    pages = max(1, math.ceil(total / page_size))
    start = (page - 1) * page_size
    items = [_shop_row(r) for _, r in t.iloc[start : start + page_size].iterrows()]
    return {
        "total": total,
        "page": page,
        "page_size": page_size,
        "pages": pages,
        "sort": sort,
        "order": "asc" if asc else "desc",
        "filters": {"district": district, "band": band, "cause": cause, "rising": rising, "q": q or None},
        "network_rate": ds.shops.attrs.get("network_rate"),
        "items": items,
    }


# --------------------------------------------------------------------------------------
# GET /shops/{id}
# --------------------------------------------------------------------------------------


def _txn_row(r: pd.Series) -> dict:
    out = {
        "transaction_id": str(r[TRANSACTION_ID]),
        "timestamp": _iso(r[TIMESTAMP]),
        "beneficiary_id": str(r[BENEFICIARY_ID]),
        "item": str(r[ITEM]),
        "quantity_kg": _num(r[QUANTITY_KG], 3),
        "amount_inr": _num(r[AMOUNT], 2),
        "unit_price_inr": _num(r.get("unit_price"), 2),
        "risk": round(float(r["risk"]), 3),
        "rule_score": round(float(r["rule_score"]), 3),
        "ml_score": round(float(r["ml_score"]), 3),
        "flagged": bool(r["flagged"]),
        "primary_cause": str(r["primary_cause"]),
        "explanation": str(r["explanation"]),
        "evidence": evidence_dicts(r),
        "leakage_inr": round(float(r["leakage_inr"]), 2),
        "excess_kg": round(float(r["excess_kg"]), 3),
    }
    if FRAUD_TYPE in r.index:
        out["label"] = str(r[FRAUD_TYPE])
    return out


def dossier(ds: ScoredDataset, shop_id: str, *, flagged_only: bool = False, limit: int = 100, offset: int = 0) -> dict:
    table = _shop_table(ds)
    row = table.loc[table[SHOP_ID] == shop_id]
    if row.empty:
        raise NotFound(f"unknown shop {shop_id!r}")
    r = row.iloc[0]
    mine = ds.tx[ds.tx[SHOP_ID].astype(str) == shop_id]

    breakdown = shop_breakdown(ds.shops, ds.tx, shop_id, top_n=5)
    peers = peer_comparison(ds.peers, shop_id)
    timeline = shop_trend(ds.tx, shop_id, rising=ds.rising) if ds.rising is not None else None
    q = ds.queue[ds.queue[SHOP_ID] == shop_id]
    queue = queue_items(q)[0] if not q.empty else None

    leak = aggregate(mine, SHOP_ID).iloc[0]
    by_item = aggregate(mine, ITEM)
    leakage = {
        "leakage_inr": float(leak["leakage_inr"]),
        "diversion_inr": float(leak["diversion_inr"]),
        "overcharge_inr": float(leak["overcharge_inr"]),
        "leakage_flagged_inr": float(leak["leakage_flagged_inr"]),
        "excess_kg": float(leak["excess_kg"]),
        "value_under_review_inr": float(leak["value_under_review_inr"]),
        "by_item": [{"item": str(x[ITEM]), "leakage_inr": float(x["leakage_inr"]), "excess_kg": float(x["excess_kg"]), "flagged": int(x["n_flagged"])} for _, x in by_item.iterrows()],
    }

    txns = mine[mine["flagged"].astype(bool)] if flagged_only else mine
    txns = txns.sort_values(TIMESTAMP, ascending=False, kind="mergesort")
    page = txns.iloc[offset : offset + limit]

    summary = _shop_row(r)
    summary["n_shops"] = int(len(ds.shops))
    summary["peer_outliers"] = list(r["peer_outliers"]) if isinstance(r["peer_outliers"], (list, tuple, np.ndarray)) else []
    if "true_fraud_share" in r.index:
        summary["true_fraud_share"] = _num(r["true_fraud_share"], 4)

    return {
        "dataset": ds.id,
        "shop": summary,
        "scores": {
            "shop_risk": breakdown["shop_risk"],
            "risk_index": breakdown["risk_index"],
            "band": breakdown["band"],
            "network_rate": breakdown["network_rate"],
            "contributors": breakdown["contributors"],
        },
        "evidence": {
            "top_flagged": breakdown["top_flagged"],
            "queue_reasons": queue["reasons"] if queue else [],
            "peer_evidence": peers["evidence"],
            "trend_evidence": (timeline["evidence"] or None) if timeline else None,
        },
        "queue": queue,
        "leakage": leakage,
        "peers": peers,
        "timeline": timeline,
        "transactions": {
            "total": int(len(txns)),
            "flagged_total": int(mine["flagged"].astype(bool).sum()),
            "offset": offset,
            "limit": limit,
            "flagged_only": flagged_only,
            "items": [_txn_row(x) for _, x in page.iterrows()],
        },
    }


# --------------------------------------------------------------------------------------
# GET /metrics
# --------------------------------------------------------------------------------------

CURVE_STEP = 0.01  # threshold slider resolution for GET /metrics


def threshold_curve(ds: ScoredDataset, step: float = CURVE_STEP) -> list[dict]:
    """Counts at every threshold 0..1 (``step``) so the Model page slider can update without a round trip.

    Each point has ``n_flagged`` (and its share of rows); with labels it also has the confusion
    counts plus precision / recall / F1. Computed once per dataset with a sorted-risk search.
    """
    cached = ds.extra.get("threshold_curve")
    if cached is not None:
        return cached
    risk = ds.tx["risk"].to_numpy(float)
    n = len(risk)
    order = np.argsort(risk, kind="mergesort")
    sorted_risk = risk[order]
    labelled = FRAUD_TYPE in ds.tx
    if labelled:
        y = (ds.tx[FRAUD_TYPE].astype(str) != "none").to_numpy()[order]
        # positives with risk >= t  ==  total positives - positives strictly below t
        pos_below = np.concatenate([[0], np.cumsum(y)])
        n_pos = int(y.sum())
    points = []
    for t in np.round(np.arange(0.0, 1.0 + step / 2, step), 4):
        below = int(np.searchsorted(sorted_risk, t, side="left"))  # rows with risk < t
        flagged = n - below
        p = {"threshold": float(t), "n_flagged": flagged, "flag_rate": round(flagged / n, 4) if n else 0.0}
        if labelled:
            tp = n_pos - int(pos_below[below])
            fp, fn = flagged - tp, int(pos_below[below])
            tn = below - fn
            prec = tp / flagged if flagged else 0.0
            rec = tp / n_pos if n_pos else 0.0
            f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
            p.update({"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4), "tp": tp, "fp": fp, "fn": fn, "tn": tn})
        points.append(p)
    ds.extra["threshold_curve"] = points
    return points


def metrics(ds: ScoredDataset) -> dict:
    """Evaluation (``engine.evaluate.evaluate``) plus a dense threshold curve for the slider."""
    from engine.score import DEFAULT_SCORE_CONFIG

    m = ds.metrics
    return {
        "dataset": ds.id,
        "model_version": ds.model_version,
        "labelled": m is not None,
        "threshold": m["threshold"] if m else DEFAULT_SCORE_CONFIG.flag_threshold,
        "n_rows": int(len(ds.tx)),
        "base_rate": m["base_rate"] if m else None,
        "overall": m["overall"] if m else None,
        "per_type": m["per_type"] if m else None,
        "cause_confusion": m["cause_confusion"] if m else None,
        "pr_curve": m["pr_curve"] if m else None,
        "thresholds": m["thresholds"] if m else None,
        "threshold_tuning": m["threshold_tuning"] if m else None,
        "threshold_curve": threshold_curve(ds),
        "score_config": m["score_config"] if m else None,
        "caveat": m["caveat"] if m else "Dataset has no fraud_type labels: only flag counts are available, not accuracy.",
    }


# --------------------------------------------------------------------------------------
# GET /queue
# --------------------------------------------------------------------------------------


def queue(ds: ScoredDataset, *, district: str | None = None, limit: int = 20, offset: int = 0, include_zero: bool = False) -> dict:
    """Inspection queue ranked by expected recovery (= flagged leakage x confidence), with reasons.

    ``queue_rank`` is the network-wide rank, kept when filtering by district. Shops with no
    expected recovery are dropped unless ``include_zero``.
    """
    q = ds.queue
    district = _check_district(ds, district)
    if district:
        q = q[q[DISTRICT].astype(str) == district]
    if not include_zero:
        q = q[q["expected_recovery"] > 0]
    total = int(len(q))
    page = q.iloc[offset : offset + limit]
    t = _shop_table(ds).set_index(SHOP_ID)
    items = queue_items(page)
    for it in items:
        r = t.loc[it["shop_id"]]
        it.update(
            {
                "top_cause": str(r["top_cause"]),
                "leakage_inr": float(r["leakage_inr"]),
                "value_under_review_inr": float(r["value_under_review_inr"]),
                "lat": _num(r.get(LAT), 6),
                "lon": _num(r.get(LON), 6),
            }
        )
    return {
        "dataset": ds.id,
        "total": total,
        "offset": offset,
        "limit": limit,
        "filters": {"district": district, "include_zero": include_zero},
        "total_expected_recovery_inr": round(float(q["expected_recovery"].sum()), 2),
        "ranking": "expected recovery = flagged leakage x mean risk of those sales (confidence)",
        "items": items,
    }


# --------------------------------------------------------------------------------------
# GET /map
# --------------------------------------------------------------------------------------


def map_points(ds: ScoredDataset, *, district: str | None = None, band: str | None = None) -> dict:
    """Shop points for the map: location, risk, leakage, volume and district.

    Shops without coordinates are listed under ``unmapped`` (never given random positions).
    """
    t = _shop_table(ds)
    district = _check_district(ds, district)
    if district:
        t = t[t[DISTRICT] == district]
    if band:
        if band not in BANDS:
            raise BadRequest(f"band must be one of {BANDS}")
        t = t[t["band"] == band]
    has_loc = t[LAT].notna() & t[LON].notna()
    mapped, unmapped = t[has_loc], t[~has_loc]
    points = [
        {
            "shop_id": str(r[SHOP_ID]),
            "district": str(r[DISTRICT]),
            "lat": round(float(r[LAT]), 6),
            "lon": round(float(r[LON]), 6),
            "shop_risk": float(r["shop_risk"]),
            "risk_index": float(r["risk_index"]),
            "band": str(r["band"]),
            "top_cause": str(r["top_cause"]),
            "n_txns": int(r["n_txns"]),
            "n_flagged": int(r["n_flagged"]),
            "volume_kg": float(r["volume_kg"]),
            "leakage_inr": float(r["leakage_inr"]),
            "expected_recovery_inr": _num(r.get("expected_recovery"), 2),
            "queue_rank": None if pd.isna(r.get("queue_rank")) else int(r["queue_rank"]),
            "rising": bool(r["rising"]),
        }
        for _, r in mapped.sort_values("rank", kind="mergesort").iterrows()
    ]
    bounds = None
    if len(mapped):
        bounds = {
            "min_lat": round(float(mapped[LAT].min()), 6),
            "max_lat": round(float(mapped[LAT].max()), 6),
            "min_lon": round(float(mapped[LON].min()), 6),
            "max_lon": round(float(mapped[LON].max()), 6),
        }
    return {
        "dataset": ds.id,
        "filters": {"district": district, "band": band},
        "bounds": bounds,
        "districts": _district_rows(ds),
        "points": points,
        "unmapped": [{"shop_id": str(r[SHOP_ID]), "district": str(r[DISTRICT]), "band": str(r["band"])} for _, r in unmapped.iterrows()],
    }


# --------------------------------------------------------------------------------------
# GET /alerts
# --------------------------------------------------------------------------------------

ALERT_TYPES = ("new_high_risk", "rising", "threshold_breach")
ALERT_SEVERITIES = ("critical", "high", "medium")
_SEV_ORDER = {s: i for i, s in enumerate(ALERT_SEVERITIES)}
NEW_HIGH_LOOKBACK_DAYS = 7  # "new" = high band now, not high on the data as of this many days ago
BREACH_HIGH_COUNT = 3  # >= this many full-severity sales in the window -> severity "high"


def _previous_bands(ds: ScoredDataset) -> pd.Series:
    """Shop bands scored on the data up to ``NEW_HIGH_LOOKBACK_DAYS`` before the latest sale (cached)."""
    cached = ds.extra.get("prev_bands")
    if cached is not None:
        return cached
    from engine.shop_risk import shop_scores

    ts = pd.to_datetime(ds.tx[TIMESTAMP])
    cutoff = ts.max() - pd.Timedelta(days=NEW_HIGH_LOOKBACK_DAYS)
    past = ds.tx[ts <= cutoff]
    bands = shop_scores(past).set_index(SHOP_ID)["band"].astype(str) if len(past) else pd.Series(dtype=str)
    ds.extra["prev_bands"] = bands
    return bands


def _alerts_all(ds: ScoredDataset, window_hours: int) -> list[dict]:
    """Every alert for the dataset, unfiltered (cached per window)."""
    key = f"alerts_{window_hours}"
    if key in ds.extra:
        return ds.extra[key]
    from engine.rules import RULE_NAMES, sev_col

    t = _shop_table(ds).set_index(SHOP_ID)
    tx = ds.tx
    ts = pd.to_datetime(tx[TIMESTAMP])
    anchor = ts.max()
    out: list[dict] = []

    # 1. New high-risk shops: band "high" now, but not a week ago.
    prev = _previous_bands(ds)
    for sid, r in t[t["band"] == "high"].iterrows():
        was = str(prev.get(sid, "unscored"))
        if was == "high":
            continue
        out.append(
            {
                "id": f"new_high_risk:{sid}:{anchor.date().isoformat()}",
                "type": "new_high_risk",
                "severity": "critical",
                "shop_id": str(sid),
                "district": str(r[DISTRICT]),
                "title": f"{sid} is now high risk",
                "reason": (
                    f"shop risk {r['risk_index']:.2f}x the network rate (band high, was {was} "
                    f"{NEW_HIGH_LOOKBACK_DAYS} days earlier); mostly {str(r['top_cause']).replace('_', ' ')}"
                ),
                "timestamp": _iso(r["last_flagged_at"]) or _iso(anchor),
                "metrics": {"risk_index": _num(r["risk_index"], 2), "previous_band": was, "leakage_inr": _num(r["leakage_inr"], 2)},
            }
        )

    # 2. Rising week over week (engine.trends.rising_shops).
    if ds.rising is not None:
        week_end = pd.Timestamp(ds.rising.attrs["week_now"][1]) + pd.Timedelta(hours=23, minutes=59, seconds=59)
        for r in ds.rising[ds.rising["rising"]].itertuples():
            sid = str(getattr(r, SHOP_ID))
            ratio = _num(r.ratio, 2)
            out.append(
                {
                    "id": f"rising:{sid}:{ds.rising.attrs['week_now'][1]}",
                    "type": "rising",
                    "severity": "high" if (ratio or 0) >= 2 else "medium",
                    "shop_id": sid,
                    "district": str(getattr(r, DISTRICT)),
                    "title": f"{sid} risk rising week over week",
                    "reason": str(r.evidence),
                    "timestamp": _iso(min(week_end, anchor)),
                    "metrics": {"change": _num(r.change, 4), "ratio": ratio, "n_flagged_now": int(r.n_flagged_now)},
                }
            )

    # 3. Threshold breaches: sales at full severity on a policy rule in the last window_hours.
    sev = tx[[sev_col(n) for n in RULE_NAMES]].to_numpy(dtype="float64")
    full = (sev >= 1.0).any(axis=1) & (ts > anchor - pd.Timedelta(hours=window_hours)).to_numpy()
    if full.any():
        b = tx[full].assign(_ts=ts[full]).sort_values(["risk", "_ts"], ascending=False, kind="mergesort")
        for sid, g in b.groupby(b[SHOP_ID].astype(str), sort=False):
            worst = g.iloc[0]
            rules = sorted({n for n in RULE_NAMES if (g[sev_col(n)] >= 1.0).any()})
            n = int(len(g))
            out.append(
                {
                    "id": f"threshold_breach:{sid}:{_iso(g['_ts'].max())}",
                    "type": "threshold_breach",
                    "severity": "high" if n >= BREACH_HIGH_COUNT else "medium",
                    "shop_id": sid,
                    "district": str(worst[DISTRICT]),
                    "title": f"{sid}: {n} sale{'s' if n != 1 else ''} over a policy limit",
                    "reason": f"{', '.join(r.replace('_', ' ') for r in rules)} at full severity in the last {window_hours} h; worst: {worst['explanation']}",
                    "timestamp": _iso(g["_ts"].max()),
                    "metrics": {
                        "n_sales": n,
                        "rules": rules,
                        "worst_transaction_id": str(worst[TRANSACTION_ID]),
                        "leakage_inr": round(float(g["leakage_inr"].sum()), 2),
                    },
                }
            )

    # critical first; newest first within a severity (two stable sorts)
    out.sort(key=lambda a: a["timestamp"] or "", reverse=True)
    out.sort(key=lambda a: _SEV_ORDER[a["severity"]])
    ds.extra[key] = out
    return out


def alerts(
    ds: ScoredDataset,
    *,
    district: str | None = None,
    type: str | None = None,
    severity: str | None = None,
    window_hours: int = 24,
    limit: int = 50,
) -> dict:
    """Bell feed: new high-risk shops, week-over-week rising shops and policy threshold breaches.

    Times are relative to the latest sale in the data (not ``now()``), so the feed is
    reproducible. Each alert has a stable ``id`` the web app uses for unread state.
    Sorted critical -> medium, newest first within a severity.
    """
    district = _check_district(ds, district)
    if type is not None and type not in ALERT_TYPES:
        raise BadRequest(f"type must be one of {ALERT_TYPES}")
    if severity is not None and severity not in ALERT_SEVERITIES:
        raise BadRequest(f"severity must be one of {ALERT_SEVERITIES}")
    items = _alerts_all(ds, window_hours)
    if district:
        items = [a for a in items if a["district"] == district]
    if type:
        items = [a for a in items if a["type"] == type]
    if severity:
        items = [a for a in items if a["severity"] == severity]
    counts = {
        "by_type": {t: sum(a["type"] == t for a in items) for t in ALERT_TYPES},
        "by_severity": {s: sum(a["severity"] == s for a in items) for s in ALERT_SEVERITIES},
    }
    return {
        "dataset": ds.id,
        "as_of": _iso(pd.to_datetime(ds.tx[TIMESTAMP]).max()),
        "total": len(items),
        "filters": {"district": district, "type": type, "severity": severity, "window_hours": window_hours},
        "counts": counts,
        "items": items[:limit],
    }
