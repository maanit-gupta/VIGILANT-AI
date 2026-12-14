"""Seeded synthetic PDS transactions with ground-truth fraud labels.

Reproducible by construction: one ``numpy`` Generator seeded from ``seed``, a fixed shop
registry (``data/processed/delhi_shop_locations.csv``), and a fixed date anchor. Running
it twice with the same arguments yields an identical frame.

Each fraud row carries exactly one fraud signature, labelled in ``fraud_type``:

* ``velocity``        - a burst of ghost sales at one shop within a few minutes
* ``hoarding``        - quantity several times the monthly entitlement
* ``night``           - sale outside permitted shop hours
* ``price_inflation`` - charged well above the PDS price per kg
* ``card_misuse``     - one ration card used many times in a day across shops

Usage: ``python -m engine.generate [--rows 50000] [--seed 42] [--out data/demo/transactions.parquet]``
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from engine.schema import (
    AMOUNT,
    BENEFICIARY_ID,
    DISTRICT,
    FRAUD_TYPE,
    ITEM,
    ITEM_POLICY,
    ITEMS,
    LAT,
    LON,
    QUANTITY_KG,
    SHOP_ID,
    TIMESTAMP,
    TRANSACTION_ID,
    FraudType,
    conform,
)

ROOT = Path(__file__).resolve().parent.parent
SHOP_REGISTRY = ROOT / "data" / "processed" / "delhi_shop_locations.csv"
DEFAULT_OUT = ROOT / "data" / "demo" / "transactions.parquet"

DEFAULT_SEED = 42
DEFAULT_ROWS = 50_000
ANCHOR = datetime(2026, 11, 1)  # first day of the simulated month (fixed, never now())
N_DAYS = 30
SHOP_OPEN_HOUR = 8  # permitted hours: [08:00, 20:00)
SHOP_CLOSE_HOUR = 20
NIGHT_HOURS = (22, 23, 0, 1, 2, 3, 4, 5)
N_BENEFICIARIES = 12_000

# Share of rows per fraud profile (total ~4%).
FRAUD_SHARE: dict[FraudType, float] = {
    FraudType.VELOCITY: 0.008,
    FraudType.HOARDING: 0.008,
    FraudType.NIGHT: 0.008,
    FraudType.PRICE_INFLATION: 0.008,
    FraudType.CARD_MISUSE: 0.008,
}
VELOCITY_BURST = 20  # sales per burst
VELOCITY_WINDOW_MIN = 15  # burst spread over this many minutes
CARD_MISUSE_PER_DAY = 20  # uses of one card in one day

ITEM_WEIGHTS = np.array([0.45, 0.35, 0.12, 0.08])  # Rice, Wheat, Sugar, Salt
assert len(ITEM_WEIGHTS) == len(ITEMS)
_QUOTA = np.array([ITEM_POLICY[i].monthly_quota_kg for i in ITEMS])
_PDS = np.array([ITEM_POLICY[i].pds_price for i in ITEMS])


def load_shops(path: Path = SHOP_REGISTRY) -> pd.DataFrame:
    """Fixed shop registry: ShopID, District, Lat, Lon (sorted by ShopID)."""
    shops = pd.read_csv(path).rename(columns={"Latitude": LAT, "Longitude": LON})
    return shops[[SHOP_ID, DISTRICT, LAT, LON]].sort_values(SHOP_ID).reset_index(drop=True)


# --------------------------------------------------------------------------------------
# Building blocks (all vectorised, all draw from the one Generator)
# --------------------------------------------------------------------------------------


def _open_hours_ts(rng: np.random.Generator, n: int) -> np.ndarray:
    """Timestamps inside shop hours, busier mid-morning and early evening."""
    hours = np.arange(SHOP_OPEN_HOUR, SHOP_CLOSE_HOUR)
    w = np.array([0.5, 1.0, 1.3, 1.3, 1.0, 0.8, 0.7, 0.8, 1.0, 1.2, 1.1, 0.7])
    h = rng.choice(hours, size=n, p=w / w.sum())
    return _ts(rng, n, h)


def _ts(rng: np.random.Generator, n: int, hours: np.ndarray, days: np.ndarray | None = None) -> np.ndarray:
    if days is None:
        days = rng.integers(0, N_DAYS, size=n)
    secs = rng.integers(0, 3600, size=n)
    offs = (
        days.astype("timedelta64[D]")
        + hours.astype("int64").astype("timedelta64[h]")
        + secs.astype("timedelta64[s]")
    )
    return np.datetime64(ANCHOR, "s") + offs


def _normal_qty(rng: np.random.Generator, item_idx: np.ndarray) -> np.ndarray:
    """Within-entitlement quantity: 25-100% of quota, rounded to 0.5 kg (min 0.5)."""
    q = _QUOTA[item_idx] * rng.uniform(0.25, 1.0, size=len(item_idx))
    return np.maximum(np.round(q * 2) / 2, 0.5)


def _frame(shop_idx, card, ts, item_idx, qty, amount, label, shops) -> pd.DataFrame:
    return pd.DataFrame(
        {
            SHOP_ID: shops[SHOP_ID].to_numpy()[shop_idx],
            BENEFICIARY_ID: card,
            TIMESTAMP: ts,
            ITEM: np.asarray(ITEMS)[item_idx],
            QUANTITY_KG: qty,
            AMOUNT: np.round(amount, 2),
            FRAUD_TYPE: label,
        }
    )


# --------------------------------------------------------------------------------------
# Generator
# --------------------------------------------------------------------------------------


def generate(n_rows: int = DEFAULT_ROWS, seed: int = DEFAULT_SEED, shops: pd.DataFrame | None = None) -> pd.DataFrame:
    """Return ``n_rows`` canonical transactions with a ``fraud_type`` label."""
    rng = np.random.default_rng(seed)
    shops = load_shops() if shops is None else shops.reset_index(drop=True)
    n_shops = len(shops)

    # Ration cards are registered to a home shop; shops differ in size (lognormal).
    shop_size = rng.lognormal(0.0, 0.4, size=n_shops)
    card_home = rng.choice(n_shops, size=N_BENEFICIARIES, p=shop_size / shop_size.sum())
    card_ids = np.array([f"RC_{i:06d}" for i in range(N_BENEFICIARIES)])

    n_fraud = {ft: int(round(n_rows * s)) for ft, s in FRAUD_SHARE.items()}
    # Burst-shaped profiles come in whole bursts.
    n_fraud[FraudType.VELOCITY] -= n_fraud[FraudType.VELOCITY] % VELOCITY_BURST
    n_fraud[FraudType.CARD_MISUSE] -= n_fraud[FraudType.CARD_MISUSE] % CARD_MISUSE_PER_DAY
    n_normal = n_rows - sum(n_fraud.values())
    parts: list[pd.DataFrame] = []

    # --- legitimate: home shop, open hours, within quota, PDS price -------------------
    c = rng.integers(0, N_BENEFICIARIES, size=n_normal)
    it = rng.choice(len(ITEMS), size=n_normal, p=ITEM_WEIGHTS)
    q = _normal_qty(rng, it)
    parts.append(_frame(card_home[c], card_ids[c], _open_hours_ts(rng, n_normal), it, q, q * _PDS[it], FraudType.NONE.value, shops))

    # --- hoarding: 2.5-6x the monthly quota in one sale -------------------------------
    n = n_fraud[FraudType.HOARDING]
    c = rng.integers(0, N_BENEFICIARIES, size=n)
    it = rng.choice(len(ITEMS), size=n, p=ITEM_WEIGHTS)
    q = np.round(_QUOTA[it] * rng.uniform(2.5, 6.0, size=n) * 2) / 2
    parts.append(_frame(card_home[c], card_ids[c], _open_hours_ts(rng, n), it, q, q * _PDS[it], FraudType.HOARDING.value, shops))

    # --- night: normal sale at a forbidden hour ---------------------------------------
    n = n_fraud[FraudType.NIGHT]
    c = rng.integers(0, N_BENEFICIARIES, size=n)
    it = rng.choice(len(ITEMS), size=n, p=ITEM_WEIGHTS)
    q = _normal_qty(rng, it)
    ts = _ts(rng, n, rng.choice(np.array(NIGHT_HOURS), size=n))
    parts.append(_frame(card_home[c], card_ids[c], ts, it, q, q * _PDS[it], FraudType.NIGHT.value, shops))

    # --- price inflation: charged 1.8-4x the PDS price per kg -------------------------
    n = n_fraud[FraudType.PRICE_INFLATION]
    c = rng.integers(0, N_BENEFICIARIES, size=n)
    it = rng.choice(len(ITEMS), size=n, p=ITEM_WEIGHTS)
    q = _normal_qty(rng, it)
    amt = q * _PDS[it] * rng.uniform(1.8, 4.0, size=n)
    parts.append(_frame(card_home[c], card_ids[c], _open_hours_ts(rng, n), it, q, amt, FraudType.PRICE_INFLATION.value, shops))

    # --- velocity: bursts of ghost sales on the shop's own cards within minutes -------
    n_bursts = n_fraud[FraudType.VELOCITY] // VELOCITY_BURST
    if n_bursts:
        b_shop = rng.choice(n_shops, size=n_bursts, p=shop_size / shop_size.sum())
        b_start = _open_hours_ts(rng, n_bursts)
        # keep the whole burst inside shop hours
        latest = (SHOP_CLOSE_HOUR * 60 - VELOCITY_WINDOW_MIN) * 60
        sod = (b_start - b_start.astype("datetime64[D]")).astype("int64")
        b_start = b_start - np.maximum(sod - latest, 0).astype("timedelta64[s]")
        shop_idx = np.repeat(b_shop, VELOCITY_BURST)
        offs = rng.integers(0, VELOCITY_WINDOW_MIN * 60, size=len(shop_idx)).astype("timedelta64[s]")
        ts = np.repeat(b_start, VELOCITY_BURST) + offs
        # ghost buyers: cards registered at that shop (fall back to any card if none)
        cards = np.empty(len(shop_idx), dtype=object)
        for k, s in enumerate(b_shop):
            pool = np.flatnonzero(card_home == s)
            pool = pool if len(pool) >= VELOCITY_BURST else np.arange(N_BENEFICIARIES)
            sl = slice(k * VELOCITY_BURST, (k + 1) * VELOCITY_BURST)
            cards[sl] = card_ids[rng.choice(pool, size=VELOCITY_BURST, replace=False)]
        it = rng.choice(len(ITEMS), size=len(shop_idx), p=ITEM_WEIGHTS)
        q = _normal_qty(rng, it)
        parts.append(_frame(shop_idx, cards, ts, it, q, q * _PDS[it], FraudType.VELOCITY.value, shops))

    # --- card misuse: one card used many times in one day, across random shops --------
    n_cards = n_fraud[FraudType.CARD_MISUSE] // CARD_MISUSE_PER_DAY
    if n_cards:
        bad = rng.choice(N_BENEFICIARIES, size=n_cards, replace=False)
        m = n_cards * CARD_MISUSE_PER_DAY
        days = np.repeat(rng.integers(0, N_DAYS, size=n_cards), CARD_MISUSE_PER_DAY)
        hours = rng.integers(SHOP_OPEN_HOUR, SHOP_CLOSE_HOUR, size=m)
        it = rng.choice(len(ITEMS), size=m, p=ITEM_WEIGHTS)
        q = _normal_qty(rng, it)
        parts.append(
            _frame(rng.integers(0, n_shops, size=m), np.repeat(card_ids[bad], CARD_MISUSE_PER_DAY),
                   _ts(rng, m, hours, days), it, q, q * _PDS[it], FraudType.CARD_MISUSE.value, shops)
        )

    df = pd.concat(parts, ignore_index=True)
    df = df.merge(shops[[SHOP_ID, DISTRICT, LAT, LON]], on=SHOP_ID, how="left")
    df[TIMESTAMP] = pd.to_datetime(df[TIMESTAMP]).astype("datetime64[ns]")
    df = df.sort_values([TIMESTAMP, SHOP_ID, BENEFICIARY_ID], kind="mergesort").reset_index(drop=True)
    df[TRANSACTION_ID] = [f"TXN_{i:07d}" for i in range(1, len(df) + 1)]
    return conform(df)


def write_demo(out: Path = DEFAULT_OUT, n_rows: int = DEFAULT_ROWS, seed: int = DEFAULT_SEED) -> pd.DataFrame:
    df = generate(n_rows=n_rows, seed=seed)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rows", type=int, default=DEFAULT_ROWS)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    a = ap.parse_args()
    df = write_demo(a.out, a.rows, a.seed)
    print(f"wrote {len(df):,} rows -> {a.out}")
    print(df[FRAUD_TYPE].value_counts().to_string())


if __name__ == "__main__":
    main()
