"""Leakage model: rupees actually lost, kept apart from the value merely under review.

The old app summed whole flagged ``Amount`` and called it leakage, which overstated the
loss (a flagged night sale of 5 kg at the right price loses nothing by itself) and mixed
two different things. Here they are separate columns:

``excess_kg``
    kg over the item's monthly entitlement per card (``monthly_quota_kg``). Two bases:

    * ``"sale"`` (default): ``max(0, qty - quota)``, the excess within this one sale.
    * ``"card_month"``: per (card, item, calendar month) the sales are taken in time order
      and a sale gets ``min(qty, max(0, running_total - quota))``, so the excess lands on
      exactly the sales that crossed (or stayed over) the quota and sums to
      ``max(0, month_total - quota)``. This is the right basis for real data, but the
      synthetic generator draws legitimate cards with replacement, so on the demo data
      ~84% of card-month excess falls on sales labelled legitimate. That is a generator
      artefact, so the demo uses ``"sale"`` (see docs/METHODOLOGY.md, limitations).
``diversion_inr``
    ``excess_kg x (market_price - pds_price)``: grain drawn beyond entitlement is assumed
    sold on the open market, so the state loses the subsidy gap on every excess kg.
``overcharge_inr``
    ``max(0, Amount - qty x pds_price)``: money taken from the beneficiary above the PDS
    price (price inflation). It is a loss to the cardholder, not the subsidy, so it is
    reported as its own component and added into ``leakage_inr``.
``leakage_inr``
    ``diversion_inr + overcharge_inr``. Computed for every sale from policy arithmetic
    alone, never from the risk score, so it does not move when the flag threshold moves.
``value_under_review_inr``
    ``Amount`` of flagged sales: the whole recorded value an inspector would examine. It is
    an exposure figure, not a loss, and is never added to leakage.

Aggregates (``by_shop``, ``by_district``, ``by_month``, ``by_shop_month``) report total
leakage, its two components, the leakage on flagged sales only, and value under review.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from engine.schema import (
    AMOUNT,
    BENEFICIARY_ID,
    DISTRICT,
    ITEM,
    QUANTITY_KG,
    SHOP_ID,
    TIMESTAMP,
    TRANSACTION_ID,
    policy_frame,
)

MONTH = "month"
EXCESS_BASES: tuple[str, ...] = ("sale", "card_month")
DEFAULT_EXCESS_BASIS = "sale"
LEAKAGE_COLUMNS: tuple[str, ...] = (
    "excess_kg",
    "diversion_inr",
    "overcharge_inr",
    "leakage_inr",
    "value_under_review_inr",
)


def excess_over_quota(df: pd.DataFrame, basis: str = DEFAULT_EXCESS_BASIS) -> np.ndarray:
    """Excess kg per sale over the card's monthly quota for the item (see module docstring)."""
    if basis not in EXCESS_BASES:
        raise ValueError(f"basis must be one of {EXCESS_BASES}, got {basis!r}")
    pol = policy_frame()
    item = df[ITEM].astype(str)
    qty = df[QUANTITY_KG].astype("float64").clip(lower=0).fillna(0.0)
    quota = item.map(pol["monthly_quota_kg"]).astype("float64")
    if basis == "sale":
        return (qty - quota).clip(lower=0.0).fillna(0.0).to_numpy(dtype="float64")
    ts = pd.to_datetime(df[TIMESTAMP])
    month = ts.dt.to_period("M")

    # Stable time order inside each card/item/month; ties broken by TransactionID, then row.
    tiebreak = df[TRANSACTION_ID].astype(str) if TRANSACTION_ID in df else pd.Series(np.arange(len(df)), index=df.index)
    order = np.lexsort((np.arange(len(df)), tiebreak.to_numpy(), ts.to_numpy()))
    keys = [df[BENEFICIARY_ID].to_numpy()[order], item.to_numpy()[order], month.to_numpy()[order]]
    running = pd.Series(qty.to_numpy()[order]).groupby(keys, sort=False).cumsum().to_numpy()
    q = qty.to_numpy()[order]
    over = np.clip(running - quota.to_numpy()[order], 0.0, None)
    excess_sorted = np.minimum(q, over)

    out = np.empty(len(df), dtype="float64")
    out[order] = excess_sorted
    return out


def transaction_leakage(scored: pd.DataFrame, basis: str = DEFAULT_EXCESS_BASIS) -> pd.DataFrame:
    """Return ``scored`` with ``LEAKAGE_COLUMNS`` (and ``month``) appended, same rows/order.

    Works on any canonical frame; ``value_under_review_inr`` needs a ``flagged`` column
    (``engine.score``) and is 0 without one.
    """
    pol = policy_frame()
    out = scored.copy()
    item = out[ITEM].astype(str)
    qty = out[QUANTITY_KG].astype("float64").clip(lower=0).fillna(0.0)
    amt = out[AMOUNT].astype("float64").fillna(0.0)
    gap = item.map(pol["price_gap"]).astype("float64")
    pds = item.map(pol["pds_price"]).astype("float64")

    out["excess_kg"] = excess_over_quota(out, basis)
    out["diversion_inr"] = out["excess_kg"] * gap
    out["overcharge_inr"] = (amt - qty * pds).clip(lower=0.0)
    out["leakage_inr"] = out["diversion_inr"] + out["overcharge_inr"]
    flagged = out["flagged"].astype(bool) if "flagged" in out else pd.Series(False, index=out.index)
    out["value_under_review_inr"] = amt.where(flagged, 0.0)
    out[MONTH] = pd.to_datetime(out[TIMESTAMP]).dt.to_period("M").astype(str)
    return out


def aggregate(tx: pd.DataFrame, by: str | list[str]) -> pd.DataFrame:
    """Sum leakage columns of a ``transaction_leakage`` frame by the given key(s).

    Columns: ``n_txns``, ``n_flagged``, ``excess_kg``, ``diversion_inr``, ``overcharge_inr``,
    ``leakage_inr``, ``leakage_flagged_inr`` (leakage on flagged sales only),
    ``value_under_review_inr``. Sorted by ``leakage_inr`` descending.
    """
    keys = [by] if isinstance(by, str) else list(by)
    flagged = tx["flagged"].astype(bool) if "flagged" in tx else pd.Series(False, index=tx.index)
    work = tx[keys + ["excess_kg", "diversion_inr", "overcharge_inr", "leakage_inr", "value_under_review_inr"]].copy()
    for k in keys:  # categoricals would add empty groups
        work[k] = work[k].astype(str)
    work["n_txns"] = 1
    work["n_flagged"] = flagged.astype("int64")
    work["leakage_flagged_inr"] = tx["leakage_inr"].where(flagged, 0.0)
    cols = [
        "n_txns",
        "n_flagged",
        "excess_kg",
        "diversion_inr",
        "overcharge_inr",
        "leakage_inr",
        "leakage_flagged_inr",
        "value_under_review_inr",
    ]
    agg = work.groupby(keys, sort=False)[cols].sum().reset_index()
    money = [c for c in cols if c.endswith("_inr")]
    agg[money] = agg[money].round(2)
    agg["excess_kg"] = agg["excess_kg"].round(3)
    return agg.sort_values(["leakage_inr"] + keys, ascending=[False] + [True] * len(keys), ignore_index=True)


def by_shop(tx: pd.DataFrame) -> pd.DataFrame:
    return aggregate(tx, [SHOP_ID, DISTRICT])


def by_district(tx: pd.DataFrame) -> pd.DataFrame:
    return aggregate(tx, DISTRICT)


def by_month(tx: pd.DataFrame) -> pd.DataFrame:
    return aggregate(tx, MONTH).sort_values(MONTH, ignore_index=True)


def by_shop_month(tx: pd.DataFrame) -> pd.DataFrame:
    return aggregate(tx, [SHOP_ID, MONTH])


def summary(tx: pd.DataFrame, basis: str = DEFAULT_EXCESS_BASIS) -> dict:
    """Headline totals for the overview KPIs."""
    flagged = tx["flagged"].astype(bool) if "flagged" in tx else pd.Series(False, index=tx.index)
    return {
        "excess_basis": basis,
        "leakage_inr": round(float(tx["leakage_inr"].sum()), 2),
        "diversion_inr": round(float(tx["diversion_inr"].sum()), 2),
        "overcharge_inr": round(float(tx["overcharge_inr"].sum()), 2),
        "leakage_flagged_inr": round(float(tx.loc[flagged, "leakage_inr"].sum()), 2),
        "excess_kg": round(float(tx["excess_kg"].sum()), 3),
        "value_under_review_inr": round(float(tx["value_under_review_inr"].sum()), 2),
        "n_flagged": int(flagged.sum()),
        "naive_flagged_amount_inr": round(float(tx.loc[flagged, AMOUNT].sum()), 2),
        "note": (
            "Leakage = excess kg over monthly entitlement x (market - PDS price), plus overcharge above "
            "the PDS price. Value under review is the recorded amount of flagged sales and is not a loss."
        ),
    }


def main() -> None:
    from engine.features import build_features
    from engine.generate import DEFAULT_OUT
    from engine.score import score

    tx = transaction_leakage(score(build_features(pd.read_parquet(DEFAULT_OUT))))
    print(summary(tx))
    if "fraud_type" in tx:
        print(tx.groupby(tx["fraud_type"].astype(str))[["excess_kg", "diversion_inr", "overcharge_inr", "leakage_inr"]].sum().round(0).to_string())
    print(by_district(tx).head(10).to_string(index=False))
    print(by_month(tx).to_string(index=False))
    print(by_shop(tx).head(10).to_string(index=False))


if __name__ == "__main__":
    main()
