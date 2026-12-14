"""Inspection queue: shops ranked by expected recovery, each with the reasons to visit.

Input: a frame from ``engine.leakage.transaction_leakage`` (scored transactions with
``risk``, ``flagged``, ``primary_cause``, ``explanation`` and the leakage columns).

**Expected recovery** per shop, in rupees:

    expected_recovery = sum over flagged sales of leakage_inr x risk
                      = flagged_leakage x confidence

* ``flagged_leakage`` is the leakage (diversion + overcharge, ``engine.leakage``) on the
  shop's *flagged* sales only. An inspector can only act on sales the system can show
  them; leakage on unflagged sales has no evidence attached, so it is not counted.
* ``confidence`` is the leakage-weighted mean ``risk`` of those flagged sales:
  ``sum(leakage x risk) / sum(leakage)``. A rupee that comes from a full-severity hoard
  (risk 1.0) counts in full; a rupee from a borderline ML-only flag (risk ~0.45) counts at
  45 %. It is the blended risk score, not a calibrated probability: on the demo data
  flagged sales are ~97 % precise (``metrics.json``), but that is synthetic data.
  On the demo data confidence is ~1.0 for every shop, because the only sales that carry
  leakage are hoards and overcharges, which fire their rule at full severity; it starts
  to matter on real data, where partial-severity and ML-only flags also carry leakage.

The sum is additive, so it splits exactly by ``primary_cause``: ``recovery_<cause>``
columns add up to ``expected_recovery`` and say *what* the money is ("₹8,400 hoarding,
₹1,200 price inflation"). Shops with no flagged leakage get 0 and sort last.

**Order**: expected recovery descending, ties broken by ``shop_risk`` then ``ShopID``, so
the queue is deterministic. ``queue_rank`` 1 is the first visit.

**Reasons** per shop, in this order, as plain sentences for the case sheet:

1. the money: expected recovery, flagged leakage, number of flagged sales, confidence;
2. what it is: the causes behind the recovery, largest first, with their share;
3. how it compares: shop risk index and band from ``engine.shop_risk``;
4. the strongest flagged sales' explanations (up to ``max_examples``);
5. week-over-week rise from ``engine.trends`` if the shop is rising;
6. peer outliers from ``engine.peers`` (up to ``max_peer_reasons``).

Shop risk, trends and peers are context in the reasons only; they do not change the
ranking, which is money x evidence strength.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from engine.schema import DISTRICT, FRAUD_TYPE, SHOP_ID, TIMESTAMP, TRANSACTION_ID
from engine.score import CAUSES


@dataclass(frozen=True)
class QueueConfig:
    top_n: int = 20  # shops in the queue
    max_examples: int = 2  # flagged-sale explanations per shop
    max_peer_reasons: int = 2  # peer outlier sentences per shop


DEFAULT_QUEUE_CONFIG = QueueConfig()


def recovery_col(cause: str) -> str:
    return f"recovery_{cause}"


def inr(x: float) -> str:
    """₹ with Indian digit grouping, no decimals: 1234567 -> ₹12,34,567."""
    n = int(round(float(x)))
    s = str(abs(n))
    if len(s) > 3:
        head, tail = s[:-3], s[-3:]
        groups = []
        while len(head) > 2:
            groups.insert(0, head[-2:])
            head = head[:-2]
        if head:
            groups.insert(0, head)
        s = ",".join(groups) + "," + tail
    return f"-₹{s}" if n < 0 else f"₹{s}"


def _label(cause: str) -> str:
    return "ML anomaly" if cause == "ml_anomaly" else cause.replace("_", " ")


def expected_recovery(tx: pd.DataFrame) -> pd.DataFrame:
    """One row per shop: flagged leakage, confidence, expected recovery and its split by cause."""
    flagged = tx["flagged"].astype(bool).to_numpy()
    leak = np.where(flagged, tx["leakage_inr"].astype("float64").fillna(0.0).to_numpy(), 0.0)
    risk = tx["risk"].astype("float64").fillna(0.0).to_numpy()
    shop = tx[SHOP_ID].astype(str)
    work = pd.DataFrame({SHOP_ID: shop, "flagged_leakage_inr": leak, "expected_recovery": leak * risk, "cause": tx["primary_cause"].astype(str)})
    work["n_flagged_with_leakage"] = (leak > 0).astype("int64")

    out = work.groupby(SHOP_ID)[["flagged_leakage_inr", "expected_recovery", "n_flagged_with_leakage"]].sum()
    out["confidence"] = (out["expected_recovery"] / out["flagged_leakage_inr"].where(out["flagged_leakage_inr"] > 0)).fillna(0.0)
    by_cause = (
        work[work["expected_recovery"] > 0]
        .pivot_table(index=SHOP_ID, columns="cause", values="expected_recovery", aggfunc="sum")
        .reindex(index=out.index, columns=list(CAUSES))
        .fillna(0.0)
    )
    for c in CAUSES:
        out[recovery_col(c)] = by_cause[c]
    return out


def inspection_queue(
    tx: pd.DataFrame,
    shops: pd.DataFrame | None = None,
    peers: pd.DataFrame | None = None,
    rising: pd.DataFrame | None = None,
    cfg: QueueConfig = DEFAULT_QUEUE_CONFIG,
) -> pd.DataFrame:
    """Top ``cfg.top_n`` shops by expected recovery, with a ``reasons`` list per shop.

    ``shops`` / ``peers`` / ``rising`` default to ``engine.shop_risk.shop_scores``,
    ``engine.peers.peer_scores`` and ``engine.trends.rising_shops`` on ``tx``; pass them in
    when they are already computed. Rising trends are skipped (no reason) if the data has
    fewer than two complete weeks. Set ``top_n <= 0`` for every shop.
    """
    from engine.peers import peer_scores
    from engine.shop_risk import shop_scores
    from engine.trends import rising_shops

    shops = shop_scores(tx) if shops is None else shops
    peers = peer_scores(tx) if peers is None else peers
    if rising is None:
        try:
            rising = rising_shops(tx)
        except ValueError:
            rising = None

    rec = expected_recovery(tx)
    q = shops[[SHOP_ID, DISTRICT, "shop_risk", "risk_index", "band", "n_flagged"]].set_index(SHOP_ID).join(rec, how="left")
    q[rec.columns] = q[rec.columns].fillna(0.0)
    q = q.reset_index().sort_values(["expected_recovery", "shop_risk", SHOP_ID], ascending=[False, False, True], ignore_index=True)
    q.insert(0, "queue_rank", np.arange(1, len(q) + 1))
    if cfg.top_n > 0:
        q = q.head(cfg.top_n).copy()

    rising_ev = {} if rising is None else dict(zip(rising.loc[rising["rising"], SHOP_ID].astype(str), rising.loc[rising["rising"], "evidence"]))
    peer_ev = dict(zip(peers[SHOP_ID].astype(str), peers["peer_evidence"]))

    # Strongest flagged sales per queued shop: highest risk x leakage, then risk, then newest.
    ids = set(q[SHOP_ID])
    f = tx[tx["flagged"].astype(bool) & tx[SHOP_ID].astype(str).isin(ids)].copy()
    f["_shop"] = f[SHOP_ID].astype(str)
    f["_value"] = f["risk"].astype(float) * f["leakage_inr"].astype(float)
    f = f.sort_values(["_shop", "_value", "risk", TIMESTAMP], ascending=[True, False, False, False])
    examples = f.groupby("_shop").head(cfg.max_examples)

    reasons: list[list[str]] = []
    top_sales: list[list[dict]] = []
    for r in q.itertuples(index=False):
        sid = getattr(r, SHOP_ID)
        rs = [
            f"Expected recovery {inr(r.expected_recovery)}: {inr(r.flagged_leakage_inr)} leakage on "
            f"{int(r.n_flagged_with_leakage)} flagged sales x {r.confidence:.0%} confidence"
        ]
        parts = sorted(((getattr(r, recovery_col(c)), c) for c in CAUSES if getattr(r, recovery_col(c)) > 0), reverse=True)
        if parts and r.expected_recovery > 0:
            rs.append("From " + ", ".join(f"{_label(c)} {inr(v)} ({v / r.expected_recovery:.0%})" for v, c in parts))
        rs.append(f"Shop risk {r.risk_index:.1f}x the network rate ({r.band}); {int(r.n_flagged)} flagged sales in all")
        ex = examples[examples["_shop"] == sid]
        sales = []
        for t in ex.itertuples(index=False):
            when = pd.Timestamp(getattr(t, TIMESTAMP))
            rs.append(f"Sale {getattr(t, TRANSACTION_ID)} on {when:%d %b %H:%M}: {t.explanation}")
            sales.append(
                {
                    "transaction_id": str(getattr(t, TRANSACTION_ID)),
                    "timestamp": when.isoformat(),
                    "risk": round(float(t.risk), 3),
                    "leakage_inr": round(float(t.leakage_inr), 2),
                    "primary_cause": str(t.primary_cause),
                    "explanation": str(t.explanation),
                }
            )
        if sid in rising_ev:
            rs.append("Rising: " + rising_ev[sid])
        rs.extend("Peers: " + e for e in list(peer_ev.get(sid, []))[: cfg.max_peer_reasons])
        reasons.append(rs)
        top_sales.append(sales)

    q["rising"] = q[SHOP_ID].isin(rising_ev)
    q["reasons"] = reasons
    q["top_sales"] = top_sales
    money = ["flagged_leakage_inr", "expected_recovery", *[recovery_col(c) for c in CAUSES]]
    q[money] = q[money].round(2)
    q["confidence"] = q["confidence"].round(4)
    q["n_flagged_with_leakage"] = q["n_flagged_with_leakage"].astype("int64")
    q.attrs["config"] = asdict(cfg)
    q.attrs["n_shops"] = int(len(shops))
    q.attrs["total_expected_recovery"] = round(float(rec["expected_recovery"].sum()), 2)
    return q


def queue_items(q: pd.DataFrame) -> list[dict]:
    """JSON-ready rows for the API / queue UI."""
    items = []
    for r in q.itertuples(index=False):
        items.append(
            {
                "queue_rank": int(r.queue_rank),
                "shop_id": str(getattr(r, SHOP_ID)),
                "district": str(getattr(r, DISTRICT)),
                "expected_recovery_inr": float(r.expected_recovery),
                "flagged_leakage_inr": float(r.flagged_leakage_inr),
                "confidence": float(r.confidence),
                "recovery_by_cause": {c: float(getattr(r, recovery_col(c))) for c in CAUSES if getattr(r, recovery_col(c)) > 0},
                "shop_risk": float(r.shop_risk),
                "risk_index": float(r.risk_index),
                "band": str(r.band),
                "n_flagged": int(r.n_flagged),
                "rising": bool(r.rising),
                "reasons": list(r.reasons),
                "top_sales": list(r.top_sales),
            }
        )
    return items


def main() -> None:
    from engine.features import build_features
    from engine.generate import DEFAULT_OUT
    from engine.leakage import transaction_leakage
    from engine.score import score

    tx = transaction_leakage(score(build_features(pd.read_parquet(DEFAULT_OUT))))
    full = inspection_queue(tx, cfg=QueueConfig(top_n=0))
    split = full[[recovery_col(c) for c in CAUSES]].sum(axis=1)
    assert np.allclose(split, full["expected_recovery"], atol=0.05), "cause split must sum to expected recovery"
    assert (full["expected_recovery"].diff().dropna() <= 1e-9).all(), "queue must be sorted by expected recovery"

    total = full.attrs["total_expected_recovery"]
    print(f"{len(full)} shops, total expected recovery {inr(total)}")
    if FRAUD_TYPE in tx:
        # Sanity check against labels: how much of the expected recovery sits on truly fraudulent sales.
        fl = tx["flagged"].astype(bool) & (tx[FRAUD_TYPE].astype(str) != "none")
        true_rec = float((tx["leakage_inr"] * tx["risk"]).where(fl, 0.0).sum())
        print(f"share of expected recovery on labelled fraud sales: {true_rec / total:.1%}" if total else "no recovery")
        top10 = set(full[SHOP_ID].head(10))
        lab = tx.assign(_t=np.where(tx[FRAUD_TYPE].astype(str) != "none", tx["leakage_inr"], 0.0)).groupby(SHOP_ID)["_t"].sum()
        print(f"top-10 queue shops hold {lab[lab.index.isin(top10)].sum() / lab.sum():.1%} of labelled fraud leakage "
              f"({10 / len(full):.0%} of shops)")
        rho = full.set_index(SHOP_ID)["expected_recovery"].corr(lab.reindex(full[SHOP_ID]), method="spearman")
        print(f"Spearman(expected recovery, labelled fraud leakage) = {rho:.3f}")

    q = full.head(DEFAULT_QUEUE_CONFIG.top_n)
    cols = ["queue_rank", SHOP_ID, DISTRICT, "expected_recovery", "flagged_leakage_inr", "confidence", "band", "rising"]
    print(q[cols].to_string(index=False))
    for item in queue_items(q.head(3)):
        print(f"\n#{item['queue_rank']} {item['shop_id']} ({item['district']})")
        for line in item["reasons"]:
            print("  -", line)


if __name__ == "__main__":
    main()
