"""Vectorised per-transaction features.

Input: a canonical frame (``engine.schema.conform``). Output: the same rows, same order,
with the feature columns below appended. No ``df.apply``, no Python loops over rows: every
feature is a column operation, a ``groupby().transform`` or a sorted ``searchsorted``.

Features (all computed from the transaction columns only, never from ``fraud_type``):

=====================  ==================================================================
``unit_price``         Amount / Quantity_kg, INR per kg
``price_ratio``        unit_price / item PDS price (1.0 = charged the official price)
``unit_price_dev``     unit_price / item median unit price - 1 (median over this dataset)
``qty_vs_quota``       Quantity_kg / item monthly quota per card
``card_month_qty_vs_quota``  card's total kg of this item in this calendar month / quota
``hour``               hour of day, 0-23
``is_night``           1 if outside permitted shop hours [SHOP_OPEN_HOUR, SHOP_CLOSE_HOUR)
``shop_hour_count``    transactions at the same shop in the same calendar hour
``shop_velocity``      transactions at the same shop in the trailing VELOCITY_WINDOW
                       (inclusive of this one)
``card_daily_count``   transactions on the same card on the same calendar day
``card_daily_shops``   distinct shops the card was used at on that day
=====================  ==================================================================

``FEATURE_COLUMNS`` is the ordered list the model trains on.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from engine.schema import (
    AMOUNT,
    BENEFICIARY_ID,
    ITEM,
    QUANTITY_KG,
    SHOP_CLOSE_HOUR,
    SHOP_ID,
    SHOP_OPEN_HOUR,
    TIMESTAMP,
    policy_frame,
)

VELOCITY_WINDOW = pd.Timedelta(minutes=15)

FEATURE_COLUMNS: tuple[str, ...] = (
    "unit_price",
    "price_ratio",
    "unit_price_dev",
    "qty_vs_quota",
    "card_month_qty_vs_quota",
    "hour",
    "is_night",
    "shop_hour_count",
    "shop_velocity",
    "card_daily_count",
    "card_daily_shops",
)


def trailing_window_count(keys: pd.Series, ts: pd.Series, window: pd.Timedelta) -> np.ndarray:
    """For each row, count rows with the same key and timestamp in ``(ts - window, ts]``.

    Vectorised: sort by (key, ts), encode each row as a single monotone int64 position
    within its key's block, then two ``searchsorted`` calls give the window bounds.
    Ties at the same timestamp all count each other.
    """
    n = len(ts)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    key_codes = pd.factorize(keys, sort=False)[0].astype(np.int64)
    t = ts.to_numpy("datetime64[ns]").astype(np.int64)
    t = t - t.min()
    w = int(window / pd.Timedelta(1, "ns"))
    span = int(t.max()) + w + 1  # keys are spaced further apart than any window
    combined = key_codes * span + t
    order = np.argsort(combined, kind="mergesort")
    sorted_c = combined[order]
    hi = np.searchsorted(sorted_c, sorted_c, side="right")  # includes ties after this row
    lo = np.searchsorted(sorted_c, sorted_c - w, side="right")  # strictly after ts - window
    out = np.empty(n, dtype=np.int64)
    out[order] = hi - lo
    return out


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return ``df`` (unchanged row order/index) with ``FEATURE_COLUMNS`` appended."""
    out = df.copy()
    pol = policy_frame()
    item = out[ITEM].astype(str)
    qty = out[QUANTITY_KG].astype("float64")
    amt = out[AMOUNT].astype("float64")
    ts = pd.to_datetime(out[TIMESTAMP])

    pds = item.map(pol["pds_price"]).astype("float64")
    quota = item.map(pol["monthly_quota_kg"]).astype("float64")

    # --- price -------------------------------------------------------------------------
    unit = (amt / qty.where(qty > 0)).astype("float64")
    out["unit_price"] = unit
    out["price_ratio"] = unit / pds
    item_median = unit.groupby(item).transform("median")
    out["unit_price_dev"] = unit / item_median - 1.0

    # --- quantity vs entitlement --------------------------------------------------------
    out["qty_vs_quota"] = qty / quota
    month = ts.dt.to_period("M")
    card_month_qty = qty.groupby([out[BENEFICIARY_ID], item, month]).transform("sum")
    out["card_month_qty_vs_quota"] = card_month_qty / quota

    # --- time of day --------------------------------------------------------------------
    hour = ts.dt.hour
    out["hour"] = hour.astype("int64")
    out["is_night"] = (~hour.between(SHOP_OPEN_HOUR, SHOP_CLOSE_HOUR - 1)).astype("int64")

    # --- shop velocity ------------------------------------------------------------------
    shop_hour = ts.dt.floor("h")
    out["shop_hour_count"] = ts.groupby([out[SHOP_ID], shop_hour]).transform("size").astype("int64")
    out["shop_velocity"] = trailing_window_count(out[SHOP_ID], ts, VELOCITY_WINDOW)

    # --- card usage per day ---------------------------------------------------------------
    day = ts.dt.floor("D")
    card_day = [out[BENEFICIARY_ID], day]
    out["card_daily_count"] = ts.groupby(card_day).transform("size").astype("int64")
    out["card_daily_shops"] = out[SHOP_ID].groupby(card_day).transform("nunique").astype("int64")

    return out


def feature_matrix(features: pd.DataFrame) -> np.ndarray:
    """Model input: ``FEATURE_COLUMNS`` as a float64 array (NaN unit prices -> 0 deviation)."""
    return features[list(FEATURE_COLUMNS)].astype("float64").fillna(0.0).to_numpy()


def main() -> None:
    from engine.generate import DEFAULT_OUT

    df = pd.read_parquet(DEFAULT_OUT)
    f = build_features(df)
    print(f.groupby("fraud_type", observed=True)[list(FEATURE_COLUMNS)].median().T.round(2).to_string())


if __name__ == "__main__":
    main()
