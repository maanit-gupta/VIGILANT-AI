"""Trends: daily and weekly risk series per shop and district, and shops whose risk is rising.

Input: a frame from ``engine.leakage.transaction_leakage`` (scored transactions with
``risk``, ``flagged``, ``primary_cause`` and the leakage columns).

**Periods.** Days are calendar days. Weeks are 7-day windows counted *back from the end of
the data* (not ``now()`` and not Monday-based calendar weeks), so the latest week is always
complete and the result is reproducible: with data ending 30 Nov, the last week is 24-30
Nov, the one before 17-23 Nov, and so on. The oldest window may be shorter; it is marked
``partial`` (its ``n_days`` < 7) and is never used for the week-over-week comparison.

**Risk measure** per period, the same one the shop score uses (``engine.shop_risk``) but
without recency weighting, since the period itself is the time window:

    risk_share = sum(kg * risk * flagged) / sum(kg)

i.e. the risk-weighted share of the period's volume that was flagged. Series also carry
counts, flagged kg, leakage and value under review.

**Rising risk** (shop level, latest complete week vs the week before). A shop's weekly
share is noisy (~230 sales a week in the demo), so both weeks are shrunk toward that
week's network rate with ``PRIOR_KG`` of pseudo-volume, as in the shop score:

    shrunk = (sum(kg*risk*flagged) + PRIOR_KG * network_rate) / (sum(kg) + PRIOR_KG)

A shop is ``rising`` when all hold (knobs in :class:`TrendConfig`):

* ``change = shrunk_now - shrunk_prev >= MIN_ABS_CHANGE`` (absolute, in share points);
* ``shrunk_now / shrunk_prev >= MIN_RATIO`` (relative, so a high-risk shop's normal wobble
  does not count);
* ``shrunk_now`` is above this week's network rate (rising toward the average is not news);
* at least ``MIN_FLAGGED`` flagged sales this week (one hoard is not a trend).

Each rising shop gets an evidence string, e.g. "risk share 9.1% this week (24-30 Nov) vs
3.2% the week before (2.8x); 14 flagged sales, mostly hoarding". The flag uses scored
columns only, never ``fraud_type``; :func:`main` compares it with the labelled fraud trend.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from engine.schema import DISTRICT, FRAUD_TYPE, QUANTITY_KG, SHOP_ID, TIMESTAMP

DAY = "day"
WEEK = "week"  # 0 = latest complete week, 1 = the week before, ...
WEEK_START = "week_start"
WEEK_END = "week_end"


@dataclass(frozen=True)
class TrendConfig:
    prior_kg: float = 100.0  # shrinkage of weekly shares toward the network rate
    min_abs_change: float = 0.03  # +3 share points week over week
    min_ratio: float = 1.5  # and at least 1.5x last week's share
    min_flagged: int = 3  # flagged sales this week


DEFAULT_TREND_CONFIG = TrendConfig()


def _base(tx: pd.DataFrame) -> pd.DataFrame:
    """Per-sale columns the series are built from."""
    ts = pd.to_datetime(tx[TIMESTAMP])
    kg = tx[QUANTITY_KG].astype("float64").clip(lower=0).fillna(0.0)
    flagged = tx["flagged"].astype(bool)
    risk = tx["risk"].astype("float64").fillna(0.0)
    b = pd.DataFrame(
        {
            SHOP_ID: tx[SHOP_ID].astype(str),
            DISTRICT: tx[DISTRICT].astype(str),
            DAY: ts.dt.normalize(),
            "n_txns": 1,
            "n_flagged": flagged.astype("int64"),
            "volume_kg": kg,
            "flagged_kg": kg.where(flagged, 0.0),
            "risk_kg": (kg * risk).where(flagged, 0.0),
            "leakage_inr": tx["leakage_inr"].astype("float64"),
            "value_under_review_inr": tx["value_under_review_inr"].astype("float64"),
            "cause": tx["primary_cause"].astype(str).where(flagged, "none"),
        },
        index=tx.index,
    )
    if FRAUD_TYPE in tx:
        b["fraud_kg"] = kg.where(tx[FRAUD_TYPE].astype(str) != "none", 0.0)
    # Weeks counted back from the day after the last sale.
    anchor = b[DAY].max() + pd.Timedelta(days=1)
    b[WEEK] = ((anchor - b[DAY]).dt.days - 1) // 7
    b.attrs["anchor"] = anchor
    b.attrs["first_day"] = b[DAY].min()
    return b


_SUMS = ("n_txns", "n_flagged", "volume_kg", "flagged_kg", "risk_kg", "leakage_inr", "value_under_review_inr")


def _series(b: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    cols = list(_SUMS) + (["fraud_kg"] if "fraud_kg" in b else [])
    out = b.groupby(keys, sort=True)[cols].sum().reset_index()
    vol = out["volume_kg"].where(out["volume_kg"] > 0)
    out["risk_share"] = (out["risk_kg"] / vol).fillna(0.0).round(4)
    if "fraud_kg" in out:
        out["true_fraud_share"] = (out.pop("fraud_kg") / vol).fillna(0.0).round(4)
    for c in ("volume_kg", "flagged_kg", "risk_kg", "leakage_inr", "value_under_review_inr"):
        out[c] = out[c].round(2)
    return out


def _add_week_bounds(out: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    anchor, first = b.attrs["anchor"], b.attrs["first_day"]
    end = anchor - pd.to_timedelta(out[WEEK] * 7 + 1, unit="D")
    start = (end - pd.Timedelta(days=6)).clip(lower=first)
    out.insert(out.columns.get_loc(WEEK) + 1, WEEK_START, start)
    out.insert(out.columns.get_loc(WEEK_START) + 1, WEEK_END, end)
    out.insert(out.columns.get_loc(WEEK_END) + 1, "n_days", (end - start).dt.days + 1)
    out.insert(out.columns.get_loc("n_days") + 1, "partial", out["n_days"] < 7)
    return out


def daily(tx: pd.DataFrame, level: str = SHOP_ID) -> pd.DataFrame:
    """Daily series per ``level`` (``ShopID``, ``District`` or ``"network"``)."""
    b = _base(tx)
    keys = [DAY] if level == "network" else [level, DAY]
    if level == SHOP_ID:
        keys = [SHOP_ID, DISTRICT, DAY]
    return _series(b, keys)


def weekly(tx: pd.DataFrame, level: str = SHOP_ID) -> pd.DataFrame:
    """Weekly series per ``level``; ``week`` 0 is the latest complete week."""
    b = _base(tx)
    keys = [WEEK] if level == "network" else [level, WEEK]
    if level == SHOP_ID:
        keys = [SHOP_ID, DISTRICT, WEEK]
    out = _series(b, keys)
    out = _add_week_bounds(out, b)
    sort = [k for k in keys if k != WEEK] + [WEEK]
    return out.sort_values(sort, ascending=[True] * (len(sort) - 1) + [False], ignore_index=True)


def _span(start: pd.Timestamp, end: pd.Timestamp) -> str:
    if start.month == end.month:
        return f"{start.day}-{end.day} {end:%b}"
    return f"{start.day} {start:%b}-{end.day} {end:%b}"


def rising_shops(tx: pd.DataFrame, cfg: TrendConfig = DEFAULT_TREND_CONFIG) -> pd.DataFrame:
    """One row per shop: this week vs last week (raw and shrunk shares), change, ``rising``.

    Sorted rising first, then by ``change`` descending. ``attrs`` carry the two weeks'
    dates and network rates. Raises ``ValueError`` if there are not two complete weeks.
    """
    b = _base(tx)
    complete = sorted(w for w, n in b.groupby(WEEK)[DAY].nunique().items() if n == 7)
    if len(complete) < 2 or complete[:2] != [0, 1]:
        raise ValueError("need two complete 7-day weeks at the end of the data for week-over-week trends")
    b = b[b[WEEK].isin([0, 1])]

    net = b.groupby(WEEK)[["risk_kg", "volume_kg"]].sum()
    net_rate = (net["risk_kg"] / net["volume_kg"]).to_dict()

    g = b.groupby([SHOP_ID, WEEK])[["risk_kg", "volume_kg", "n_flagged", "n_txns"]].sum().unstack(WEEK, fill_value=0)
    out = pd.DataFrame(index=g.index)
    out[DISTRICT] = b.groupby(SHOP_ID)[DISTRICT].agg(lambda s: s.mode().iat[0])
    for w, tag in ((0, "now"), (1, "prev")):
        rk, vol = g[("risk_kg", w)], g[("volume_kg", w)]
        out[f"share_{tag}"] = (rk / vol.where(vol > 0)).fillna(0.0)
        out[f"shrunk_{tag}"] = (rk + cfg.prior_kg * net_rate[w]) / (vol + cfg.prior_kg)
        out[f"n_flagged_{tag}"] = g[("n_flagged", w)].astype("int64")
        out[f"n_txns_{tag}"] = g[("n_txns", w)].astype("int64")
    out["change"] = out["shrunk_now"] - out["shrunk_prev"]
    out["ratio"] = out["shrunk_now"] / out["shrunk_prev"].where(out["shrunk_prev"] > 0)
    out["rising"] = (
        (out["change"] >= cfg.min_abs_change)
        & (out["ratio"] >= cfg.min_ratio)
        & (out["shrunk_now"] > net_rate[0])
        & (out["n_flagged_now"] >= cfg.min_flagged)
    )

    now_cause = (
        b[(b[WEEK] == 0) & (b["cause"] != "none")]
        .groupby([SHOP_ID, "cause"])["risk_kg"].sum()
        .sort_values(ascending=False)
        .reset_index()
        .drop_duplicates(SHOP_ID)
        .set_index(SHOP_ID)["cause"]
    )
    out["top_cause_now"] = now_cause.reindex(out.index).fillna("none")

    if "fraud_kg" in b:
        fk = b.groupby([SHOP_ID, WEEK])[["fraud_kg", "volume_kg"]].sum().unstack(WEEK, fill_value=0)
        for w, tag in ((0, "now"), (1, "prev")):
            out[f"true_fraud_share_{tag}"] = (fk[("fraud_kg", w)] / fk[("volume_kg", w)].where(fk[("volume_kg", w)] > 0)).fillna(0.0)

    anchor = b.attrs["anchor"]
    spans = {w: (anchor - pd.Timedelta(days=7 * w + 7), anchor - pd.Timedelta(days=7 * w + 1)) for w in (0, 1)}
    now_span = _span(*spans[0])
    out["evidence"] = [
        (
            f"risk share {r.share_now:.1%} this week ({now_span}) vs {r.share_prev:.1%} the week before"
            f" ({r.ratio:.1f}x); {r.n_flagged_now} flagged sales, mostly {r.top_cause_now.replace('_', ' ')}"
        )
        if r.rising
        else ""
        for r in out.itertuples()
    ]

    for c in [c for c in out.columns if c.startswith(("share_", "shrunk_", "true_fraud_share_"))] + ["change"]:
        out[c] = out[c].round(4)
    out["ratio"] = out["ratio"].round(2)
    out = out.sort_values(["rising", "change"], ascending=False).reset_index()
    out.attrs.update(
        {
            "week_now": [d.date().isoformat() for d in spans[0]],
            "week_prev": [d.date().isoformat() for d in spans[1]],
            "network_rate_now": round(float(net_rate[0]), 4),
            "network_rate_prev": round(float(net_rate[1]), 4),
            "config": asdict(cfg),
        }
    )
    return out


def shop_trend(tx: pd.DataFrame, shop_id: str, rising: pd.DataFrame | None = None) -> dict:
    """Dossier view of one shop: daily and weekly series plus its week-over-week verdict."""
    mine = tx[tx[SHOP_ID].astype(str) == str(shop_id)]
    if mine.empty:
        raise KeyError(f"unknown shop {shop_id!r}")
    rising = rising_shops(tx) if rising is None else rising
    r = rising.loc[rising[SHOP_ID] == str(shop_id)].iloc[0]
    d = daily(mine)
    w = weekly(mine)
    return {
        "shop_id": str(shop_id),
        "daily": [
            {"day": x[DAY].date().isoformat(), "n_txns": int(x["n_txns"]), "n_flagged": int(x["n_flagged"]), "risk_share": float(x["risk_share"]), "leakage_inr": float(x["leakage_inr"])}
            for _, x in d.iterrows()
        ],
        "weekly": [
            {
                "week": int(x[WEEK]),
                "start": x[WEEK_START].date().isoformat(),
                "end": x[WEEK_END].date().isoformat(),
                "partial": bool(x["partial"]),
                "n_flagged": int(x["n_flagged"]),
                "risk_share": float(x["risk_share"]),
                "leakage_inr": float(x["leakage_inr"]),
            }
            for _, x in w.iterrows()
        ],
        "rising": bool(r["rising"]),
        "change": float(r["change"]),
        "ratio": None if pd.isna(r["ratio"]) else float(r["ratio"]),
        "evidence": str(r["evidence"]),
    }


def main() -> None:
    from engine.features import build_features
    from engine.generate import DEFAULT_OUT
    from engine.leakage import transaction_leakage
    from engine.score import score

    tx = transaction_leakage(score(build_features(pd.read_parquet(DEFAULT_OUT))))

    d, w = daily(tx), weekly(tx)
    assert d["n_txns"].sum() == w["n_txns"].sum() == len(tx), "every sale lands in exactly one day and week"
    assert np.isclose(w["leakage_inr"].sum(), tx["leakage_inr"].sum(), atol=1.0)
    print("network weekly:")
    print(weekly(tx, "network").drop(columns=["risk_kg"]).to_string(index=False))
    print("\ndistrict weekly risk share:")
    dw = weekly(tx, DISTRICT)
    print(dw.pivot_table(index=DISTRICT, columns=WEEK, values="risk_share").iloc[:, ::-1].to_string())

    r = rising_shops(tx)
    print(f"\nweeks {r.attrs['week_prev']} -> {r.attrs['week_now']}, network {r.attrs['network_rate_prev']} -> {r.attrs['network_rate_now']}")
    print(f"rising shops: {int(r['rising'].sum())} of {len(r)}")
    cols = [SHOP_ID, DISTRICT, "share_prev", "share_now", "change", "ratio", "n_flagged_now", "rising"]
    if "true_fraud_share_now" in r:
        cols += ["true_fraud_share_prev", "true_fraud_share_now"]
        true_change = r["true_fraud_share_now"] - r["true_fraud_share_prev"]
        rho = r["change"].corr(true_change, method="spearman")
        print(f"Spearman(change, true fraud share change) = {rho:.3f}")
        if r["rising"].any():
            print(f"labelled fraud share also up in {int((true_change[r['rising']] > 0).sum())} of {int(r['rising'].sum())} rising shops")
    print(r[cols].head(10).to_string(index=False))
    for e in r.loc[r["rising"], "evidence"].head(5):
        print(" -", e)
    s = shop_trend(tx, r[SHOP_ID].iat[0], r)
    print({k: v for k, v in s.items() if k != "daily"})


if __name__ == "__main__":
    main()
