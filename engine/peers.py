"""Peer comparison: each shop against the other shops in its own district.

A shop's raw numbers mean little alone (is 4,000 kg a month a lot?). Here they are put
next to its district peers, who serve a similar population under the same rules.

Metrics, one row per shop (all from transaction columns, never from ``fraud_type``):

=======================  ================================================================
``volume_kg``            total kg sold
``night_share``          share of sales outside permitted hours (``is_night``)
``unit_price_ratio``     kg-weighted charged price / PDS price: ``sum(Amount) /
                         sum(qty x pds_price)``. 1.0 = charged exactly the PDS price.
                         A ratio, not raw INR/kg, so shops with a different item mix
                         stay comparable.
``unique_beneficiaries`` distinct cards served
=======================  ================================================================

Z-score, **leave-one-out**: ``z = (x - mean(peers)) / std(peers)``, where *peers* are the
other shops in the district (the shop itself is excluded). Districts are small (5-9 shops
in the demo); with an ordinary z-score that includes the shop, one extreme shop among n
can never exceed ``(n-1)/sqrt(n)`` (1.8 for n=5), so real outliers would be hidden.
Leave-one-out also reads naturally: "night share 18% vs 4% at the other 6 shops".

``z`` is NaN (shown as "not enough peers") when a district has fewer than
``MIN_PEERS`` other shops or the peers' spread is zero. ``|z| >= OUTLIER_Z`` marks an
outlier, and each outlier gets an evidence string for the dossier.

Peer z-scores are descriptive context for an inspector, not an input to the risk score:
a busy shop is not suspicious by itself, so nothing here changes ``shop_risk``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from engine.schema import AMOUNT, BENEFICIARY_ID, DISTRICT, ITEM, QUANTITY_KG, SHOP_ID, policy_frame

PEER_METRICS: tuple[str, ...] = ("volume_kg", "night_share", "unit_price_ratio", "unique_beneficiaries")
METRIC_LABELS: dict[str, str] = {
    "volume_kg": "volume",
    "night_share": "night share",
    "unit_price_ratio": "unit price",
    "unique_beneficiaries": "unique beneficiaries",
}
MIN_PEERS = 3  # other shops in the district needed for a z-score
OUTLIER_Z = 2.0


def z_col(metric: str) -> str:
    return f"z_{metric}"


def peer_mean_col(metric: str) -> str:
    return f"peer_mean_{metric}"


def shop_metrics(tx: pd.DataFrame) -> pd.DataFrame:
    """Per-shop raw metrics. ``tx`` must carry ``is_night`` (``engine.features``)."""
    pds = policy_frame()["pds_price"]
    kg = tx[QUANTITY_KG].astype("float64").clip(lower=0).fillna(0.0)
    pds_value = kg * tx[ITEM].astype(str).map(pds).astype("float64").fillna(0.0)
    shop = tx[SHOP_ID].astype(str)
    frame = pd.DataFrame(
        {
            SHOP_ID: shop,
            "kg": kg,
            "amount": tx[AMOUNT].astype("float64").fillna(0.0),
            "pds_value": pds_value,
            "night": tx["is_night"].astype("float64"),
        }
    )
    g = frame.groupby(SHOP_ID, sort=True)
    sums = g[["kg", "amount", "pds_value"]].sum()
    out = pd.DataFrame(index=sums.index)
    out[DISTRICT] = tx.groupby(shop)[DISTRICT].agg(lambda s: s.astype(str).mode().iat[0])
    out["volume_kg"] = sums["kg"]
    out["night_share"] = g["night"].mean()
    out["unit_price_ratio"] = sums["amount"] / sums["pds_value"].where(sums["pds_value"] > 0)
    out["unique_beneficiaries"] = tx.groupby(shop)[BENEFICIARY_ID].nunique().astype("float64")
    out["n_peers"] = out.groupby(DISTRICT)[DISTRICT].transform("size") - 1
    return out


def _fmt(metric: str, v: float) -> str:
    if metric == "volume_kg":
        return f"{v:,.0f} kg"
    if metric == "night_share":
        return f"{v:.1%}"
    if metric == "unit_price_ratio":
        return f"{v:.2f}x PDS"
    return f"{v:,.0f}"


def peer_scores(tx: pd.DataFrame, min_peers: int = MIN_PEERS, outlier_z: float = OUTLIER_Z) -> pd.DataFrame:
    """One row per shop: raw metrics, leave-one-out peer means and z-scores, outlier list.

    Vectorised per district via group sums: for shop i in a group of n,
    ``mean_-i = (S1 - x_i) / (n-1)`` and
    ``var_-i = (S2 - x_i^2 - (n-1) mean_-i^2) / (n-2)`` (sample variance of the peers).
    """
    m = shop_metrics(tx)
    grp = m.groupby(DISTRICT)
    k = m["n_peers"].astype("float64")  # n - 1 peers
    enough = k >= min_peers
    outliers: list[list[str]] = [[] for _ in range(len(m))]
    evidence: list[list[str]] = [[] for _ in range(len(m))]
    for metric in PEER_METRICS:
        x = m[metric].astype("float64")
        s1 = grp[metric].transform("sum")
        s2 = (x * x).groupby(m[DISTRICT]).transform("sum")
        mean = (s1 - x) / k.where(k > 0)
        var = (s2 - x * x - k * mean * mean) / (k - 1).where(k > 1)
        std = np.sqrt(var.clip(lower=0.0))
        ok = enough & (std > 1e-12 * (1 + mean.abs()))
        z = ((x - mean) / std).where(ok)
        m[peer_mean_col(metric)] = mean
        m[z_col(metric)] = z.round(2)
        hit = (z.abs() >= outlier_z).fillna(False).to_numpy()
        for i in np.flatnonzero(hit):
            outliers[i].append(metric)
            evidence[i].append(
                f"{METRIC_LABELS[metric]} {_fmt(metric, x.iat[i])} vs {_fmt(metric, mean.iat[i])} "
                f"at the other {int(k.iat[i])} shops in {m[DISTRICT].iat[i]} (z={z.iat[i]:+.1f})"
            )
    m["peer_outliers"] = outliers
    m["peer_evidence"] = evidence
    m["n_peer_outliers"] = [len(o) for o in outliers]
    m["volume_kg"] = m["volume_kg"].round(2)
    m["night_share"] = m["night_share"].round(4)
    m["unit_price_ratio"] = m["unit_price_ratio"].round(4)
    for metric in PEER_METRICS:
        m[peer_mean_col(metric)] = m[peer_mean_col(metric)].round(4)
    m.attrs["min_peers"] = min_peers
    m.attrs["outlier_z"] = outlier_z
    return m.reset_index()


def peer_comparison(peers: pd.DataFrame, shop_id: str) -> dict:
    """Dossier view: each metric's value, peer mean, z and outlier flag for one shop."""
    row = peers.loc[peers[SHOP_ID] == str(shop_id)]
    if row.empty:
        raise KeyError(f"unknown shop {shop_id!r}")
    r = row.iloc[0]
    metrics = []
    for metric in PEER_METRICS:
        z = r[z_col(metric)]
        metrics.append(
            {
                "metric": metric,
                "label": METRIC_LABELS[metric],
                "value": float(r[metric]),
                "peer_mean": None if pd.isna(r[peer_mean_col(metric)]) else float(r[peer_mean_col(metric)]),
                "z": None if pd.isna(z) else float(z),
                "outlier": metric in r["peer_outliers"],
                "direction": None if pd.isna(z) else ("above" if z > 0 else "below" if z < 0 else "equal"),
            }
        )
    return {
        "shop_id": str(r[SHOP_ID]),
        "district": str(r[DISTRICT]),
        "n_peers": int(r["n_peers"]),
        "outlier_z": peers.attrs.get("outlier_z", OUTLIER_Z),
        "metrics": metrics,
        "evidence": list(r["peer_evidence"]),
    }


def main() -> None:
    from engine.features import build_features
    from engine.generate import DEFAULT_OUT

    tx = build_features(pd.read_parquet(DEFAULT_OUT))
    peers = peer_scores(tx)

    # Cross-check the vectorised leave-one-out maths against a direct loop (unrounded metrics).
    raw = shop_metrics(tx).reset_index()
    zs = peers.set_index(SHOP_ID)
    for metric in PEER_METRICS:
        for _, r in raw.iterrows():
            others = raw[(raw[DISTRICT] == r[DISTRICT]) & (raw[SHOP_ID] != r[SHOP_ID])][metric]
            if len(others) >= MIN_PEERS and others.std() > 0:
                z = (r[metric] - others.mean()) / others.std()
                assert abs(z - zs.at[r[SHOP_ID], z_col(metric)]) < 0.006, (metric, r[SHOP_ID], z)

    print(f"{len(peers)} shops, peers per shop {peers['n_peers'].min()}-{peers['n_peers'].max()}")
    print("outliers per metric:", {m: int((peers[z_col(m)].abs() >= OUTLIER_Z).sum()) for m in PEER_METRICS})
    cols = [SHOP_ID, DISTRICT, *PEER_METRICS, *[z_col(m) for m in PEER_METRICS]]
    print(peers.sort_values("n_peer_outliers", ascending=False)[cols].head(8).to_string(index=False))
    top = peers.sort_values("n_peer_outliers", ascending=False)[SHOP_ID].iat[0]
    print(peer_comparison(peers, top))


if __name__ == "__main__":
    main()
