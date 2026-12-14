"""Shop-level risk: transaction risk rolled up into one score per shop, with a breakdown.

Input: a frame from ``engine.leakage.transaction_leakage`` (scored transactions with
``risk``, ``flagged``, ``primary_cause``, ``explanation`` and the leakage columns).

Score (all knobs in :class:`ShopRiskConfig`):

1. **Recency weight** per sale: ``w = 0.5 ** (age_days / HALF_LIFE_DAYS)``, where age is
   measured back from the latest timestamp *in the data* (not ``now()``), so the score is
   reproducible. With a 7-day half-life a sale from last week counts half as much as today's.

2. **Risk-weighted flagged volume share** - the share of the shop's recent kg that was
   flagged, with each flagged sale counted at its risk (a 0.45 sale counts less than a 1.0):

       raw_share = sum(w * kg * risk * flagged) / sum(w * kg)

   Volume (kg), not sale count, because diverted grain is measured in kg: one 60 kg hoard
   matters more than one 9 kg night sale. ``txn_flag_share`` (count based) is reported too.

3. **Shrinkage** toward the network rate, so a shop with very little volume cannot reach
   an extreme score from one sale (matters for uploads with small shops):

       shop_risk = (sum(w*kg*risk*flagged) + PRIOR_KG * network_rate) / (sum(w*kg) + PRIOR_KG)

   ``network_rate`` is the same ratio over all shops. ``PRIOR_KG`` is recency-weighted kg.

4. **Risk index** = ``shop_risk / network_rate`` ("2.1x the network rate"), and a band:
   ``high`` >= ``HIGH_INDEX``, ``elevated`` >= ``ELEVATED_INDEX``, else ``low``. Relative
   bands keep their meaning whatever the overall fraud level of a dataset is.

**Breakdown**: the numerator is split by each flagged sale's ``primary_cause``. The
``contrib_<cause>`` columns plus ``contrib_prior`` (the shrinkage part) sum exactly to
``shop_risk``, so the dossier can show "of this 0.12, 0.07 is hoarding, ...".

On the demo data the shop score ranks shops almost exactly like their true (labelled)
recency-weighted fraud volume share (Spearman ~0.99, printed by :func:`main`). Fraud in the
synthetic data is spread over all shops, so that agreement is a sanity check of the
aggregation, not evidence that real fraudulent shops would stand out this cleanly.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from engine.schema import DISTRICT, FRAUD_TYPE, QUANTITY_KG, SHOP_ID, TIMESTAMP, TRANSACTION_ID
from engine.score import CAUSES

BANDS: tuple[str, ...] = ("low", "elevated", "high")


@dataclass(frozen=True)
class ShopRiskConfig:
    half_life_days: float = 7.0  # recency weight halves every week
    prior_kg: float = 100.0  # shrinkage strength, in recency-weighted kg
    elevated_index: float = 1.25  # >= 1.25x the network rate
    high_index: float = 1.5  # >= 1.5x the network rate


DEFAULT_SHOP_CONFIG = ShopRiskConfig()


def contrib_col(cause: str) -> str:
    return f"contrib_{cause}"


def recency_weight(ts: pd.Series, cfg: ShopRiskConfig = DEFAULT_SHOP_CONFIG, anchor: pd.Timestamp | None = None) -> np.ndarray:
    """``0.5 ** (age_days / half_life)``, age measured back from ``anchor`` (default: latest timestamp)."""
    ts = pd.to_datetime(ts)
    anchor = ts.max() if anchor is None else pd.Timestamp(anchor)
    age = ((anchor - ts).dt.total_seconds() / 86400.0).clip(lower=0.0).to_numpy(dtype="float64")
    return np.power(0.5, age / cfg.half_life_days)


def _weighted(tx: pd.DataFrame, cfg: ShopRiskConfig) -> pd.DataFrame:
    """Per-sale weighted volume (``wkg``) and weighted flagged risk volume (``wrisk``)."""
    w = recency_weight(tx[TIMESTAMP], cfg)
    kg = tx[QUANTITY_KG].astype("float64").clip(lower=0).fillna(0.0).to_numpy()
    flagged = tx["flagged"].astype(bool).to_numpy()
    risk = tx["risk"].astype("float64").fillna(0.0).to_numpy()
    out = pd.DataFrame(index=tx.index)
    out[SHOP_ID] = tx[SHOP_ID].astype(str)
    out["wkg"] = w * kg
    out["wrisk"] = np.where(flagged, w * kg * risk, 0.0)
    out["cause"] = tx["primary_cause"].astype(str).to_numpy()
    return out


def shop_scores(tx: pd.DataFrame, cfg: ShopRiskConfig = DEFAULT_SHOP_CONFIG) -> pd.DataFrame:
    """One row per shop, sorted by ``shop_risk`` descending (``rank`` 1 = riskiest).

    Columns: ShopID, District, shop_risk, raw_share, risk_index, band, rank, top_cause,
    ``contrib_<cause>`` for every cause, contrib_prior, n_txns, n_flagged, txn_flag_share,
    volume_kg, flagged_kg, last_flagged_at, leakage_inr, value_under_review_inr, and
    ``true_fraud_share`` (recency-weighted labelled fraud volume share) when labels exist.
    """
    wf = _weighted(tx, cfg)
    total_w = wf["wkg"].sum()
    network_rate = float(wf["wrisk"].sum() / total_w) if total_w > 0 else 0.0

    g = wf.groupby(SHOP_ID, sort=True)
    agg = g[["wkg", "wrisk"]].sum()
    denom = agg["wkg"] + cfg.prior_kg
    out = pd.DataFrame(index=agg.index)
    out["shop_risk"] = (agg["wrisk"] + cfg.prior_kg * network_rate) / denom
    out["raw_share"] = np.where(agg["wkg"] > 0, agg["wrisk"] / agg["wkg"].where(agg["wkg"] > 0, 1.0), 0.0)
    out["risk_index"] = out["shop_risk"] / network_rate if network_rate > 0 else 0.0
    out["band"] = np.select(
        [out["risk_index"] >= cfg.high_index, out["risk_index"] >= cfg.elevated_index], ["high", "elevated"], "low"
    )

    # Breakdown: numerator split by primary cause, scaled by the same denominator.
    by_cause = wf[wf["wrisk"] > 0].pivot_table(index=SHOP_ID, columns="cause", values="wrisk", aggfunc="sum")
    by_cause = by_cause.reindex(index=out.index, columns=list(CAUSES)).fillna(0.0)
    for c in CAUSES:
        out[contrib_col(c)] = by_cause[c] / denom
    out["contrib_prior"] = cfg.prior_kg * network_rate / denom
    top = by_cause.to_numpy()
    out["top_cause"] = np.where(top.max(axis=1) > 0, np.asarray(CAUSES, dtype=object)[top.argmax(axis=1)], "none")

    # Plain counts and volumes (unweighted) for display.
    flagged = tx["flagged"].astype(bool)
    kg = tx[QUANTITY_KG].astype("float64").clip(lower=0).fillna(0.0)
    plain = pd.DataFrame(
        {
            SHOP_ID: tx[SHOP_ID].astype(str),
            "n_txns": 1,
            "n_flagged": flagged.astype("int64"),
            "volume_kg": kg,
            "flagged_kg": kg.where(flagged, 0.0),
            "leakage_inr": tx["leakage_inr"].astype("float64"),
            "value_under_review_inr": tx["value_under_review_inr"].astype("float64"),
        }
    ).groupby(SHOP_ID).sum()
    out = out.join(plain)
    out["txn_flag_share"] = out["n_flagged"] / out["n_txns"]
    out["last_flagged_at"] = pd.to_datetime(tx[TIMESTAMP]).where(flagged).groupby(tx[SHOP_ID].astype(str)).max()
    district = tx.groupby(tx[SHOP_ID].astype(str))[DISTRICT].agg(lambda s: s.astype(str).mode().iat[0])
    out.insert(0, DISTRICT, district)

    if FRAUD_TYPE in tx:
        is_fraud = (tx[FRAUD_TYPE].astype(str) != "none").to_numpy()
        tf = pd.Series(np.where(is_fraud, wf["wkg"], 0.0), index=tx.index).groupby(wf[SHOP_ID]).sum()
        out["true_fraud_share"] = tf / agg["wkg"].where(agg["wkg"] > 0, 1.0)

    out = out.sort_values(["shop_risk", "leakage_inr"], ascending=False).reset_index()
    out.insert(out.columns.get_loc("band") + 1, "rank", np.arange(1, len(out) + 1))
    for c in ["shop_risk", "raw_share", "contrib_prior", *[contrib_col(c) for c in CAUSES]]:
        out[c] = out[c].round(4)
    out["risk_index"] = out["risk_index"].round(2)
    out["txn_flag_share"] = out["txn_flag_share"].round(4)
    out[["volume_kg", "flagged_kg"]] = out[["volume_kg", "flagged_kg"]].round(2)
    out[["leakage_inr", "value_under_review_inr"]] = out[["leakage_inr", "value_under_review_inr"]].round(2)
    if "true_fraud_share" in out:
        out["true_fraud_share"] = out["true_fraud_share"].round(4)
    out.attrs["network_rate"] = round(network_rate, 4)
    out.attrs["config"] = asdict(cfg)
    return out


def shop_breakdown(shops: pd.DataFrame, tx: pd.DataFrame, shop_id: str, top_n: int = 5) -> dict:
    """Dossier view of one shop: score, contributors (largest first) and its top flagged sales."""
    row = shops.loc[shops[SHOP_ID] == str(shop_id)]
    if row.empty:
        raise KeyError(f"unknown shop {shop_id!r}")
    r = row.iloc[0]
    contributors = [
        {"cause": c, "contribution": float(r[contrib_col(c)]), "share_of_score": round(float(r[contrib_col(c)] / r["shop_risk"]), 4) if r["shop_risk"] else 0.0}
        for c in CAUSES
        if r[contrib_col(c)] > 0
    ]
    contributors.sort(key=lambda d: (-d["contribution"], d["cause"]))
    if r["contrib_prior"] > 0:
        contributors.append({"cause": "network_prior", "contribution": float(r["contrib_prior"]), "share_of_score": round(float(r["contrib_prior"] / r["shop_risk"]), 4)})

    mine = tx[(tx[SHOP_ID].astype(str) == str(shop_id)) & tx["flagged"].astype(bool)]
    mine = mine.sort_values(["risk", TIMESTAMP], ascending=False).head(top_n)
    top = [
        {
            "transaction_id": str(t[TRANSACTION_ID]),
            "timestamp": pd.Timestamp(t[TIMESTAMP]).isoformat(),
            "risk": round(float(t["risk"]), 3),
            "primary_cause": str(t["primary_cause"]),
            "explanation": str(t["explanation"]),
        }
        for _, t in mine.iterrows()
    ]
    last = r["last_flagged_at"]
    return {
        "shop_id": str(r[SHOP_ID]),
        "district": str(r[DISTRICT]),
        "shop_risk": float(r["shop_risk"]),
        "risk_index": float(r["risk_index"]),
        "band": str(r["band"]),
        "rank": int(r["rank"]),
        "n_shops": int(len(shops)),
        "top_cause": str(r["top_cause"]),
        "n_txns": int(r["n_txns"]),
        "n_flagged": int(r["n_flagged"]),
        "last_flagged_at": None if pd.isna(last) else pd.Timestamp(last).isoformat(),
        "network_rate": shops.attrs.get("network_rate"),
        "contributors": contributors,
        "top_flagged": top,
    }


def main() -> None:
    from engine.features import build_features
    from engine.generate import DEFAULT_OUT
    from engine.leakage import transaction_leakage
    from engine.score import score

    tx = transaction_leakage(score(build_features(pd.read_parquet(DEFAULT_OUT))))
    shops = shop_scores(tx)
    contrib = shops[[contrib_col(c) for c in CAUSES] + ["contrib_prior"]].sum(axis=1)
    assert np.allclose(contrib, shops["shop_risk"], atol=1e-3), "breakdown must sum to shop_risk"
    print(f"network rate {shops.attrs['network_rate']}  config {shops.attrs['config']}")
    print(shops["band"].value_counts().to_string())
    if "true_fraud_share" in shops:
        rho = shops["shop_risk"].corr(shops["true_fraud_share"], method="spearman")
        print(f"Spearman(shop_risk, true fraud volume share) = {rho:.3f}")
    cols = [SHOP_ID, DISTRICT, "shop_risk", "risk_index", "band", "top_cause", "n_flagged", "leakage_inr"]
    print(shops[cols].head(10).to_string(index=False))
    print(shop_breakdown(shops, tx, shops[SHOP_ID].iat[0], top_n=3))


if __name__ == "__main__":
    main()
