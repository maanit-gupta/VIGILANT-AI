"""Policy rules: each one turns engineered features into a severity in [0, 1] plus evidence.

Input: a frame from ``engine.features.build_features``. Every rule is vectorised and
returns a :class:`RuleResult` with, per transaction,

* ``severity`` - 0 when the rule does not fire, otherwise in (0, 1]; 1 means "violation is
  unambiguous on its own" (``engine.score`` lets a full-severity rule flag by itself);
* ``evidence`` - a human-readable string such as ``"62 kg vs 20 kg quota (3.1x)"``, empty
  when the rule does not fire.

Design (fixes against the old ``src/ml_engine.py``):

* **Fixed policy limits, not ``min(percentile, cap)``.** The old code took the *lower* of a
  percentile and a hard cap, which lowered the bar. Each limit here is a stated policy
  value in :class:`RuleConfig`; nothing is learned from the data being judged, so a
  dataset full of fraud cannot raise its own threshold.
* **Price inflation uses unit price (INR/kg) against the PDS price**, not ``Amount``. A big
  purchase at the right price is not inflation (it may be hoarding, which is its own rule).
* **No variance multiplier.** Same input, same score, auditable.
* **Linear ramp.** Severity = (value - limit) / (full - limit), clipped to [0, 1], with a
  small floor so a value just over the limit is visibly non-zero.

Rule names equal the ``FraudType`` values, so ``engine.evaluate`` can score each rule
against its own label.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from engine.features import VELOCITY_WINDOW
from engine.schema import (
    BENEFICIARY_ID,
    ITEM,
    QUANTITY_KG,
    SHOP_CLOSE_HOUR,
    SHOP_OPEN_HOUR,
    TIMESTAMP,
    FraudType,
    policy_frame,
)

MIN_SEVERITY = 0.1  # severity of a value that only just breaks the limit


@dataclass(frozen=True)
class RuleConfig:
    """Policy limits. ``*_limit`` = rule starts firing above it; ``*_full`` = severity 1."""

    # Hoarding: one sale vs the item's monthly entitlement per card.
    hoarding_limit: float = 1.0  # more than a whole month's quota in one sale
    hoarding_full: float = 2.0  # twice the monthly quota

    # Price inflation: charged unit price vs the PDS price (INR/kg).
    price_limit: float = 1.10  # 10% tolerance for rounding / loose change
    price_full: float = 1.50  # charged 50% over the official price

    # Velocity: sales at one shop in the trailing VELOCITY_WINDOW (15 min).
    velocity_limit: float = 6  # a counter serves at most ~6 cards in 15 min
    velocity_full: float = 15

    # Card misuse: uses of one ration card in one calendar day, and distinct shops.
    card_daily_limit: float = 4  # one visit per item (4 PDS items) is still legitimate
    card_daily_full: float = 10
    card_shops_limit: float = 1  # a card belongs to one shop
    card_shops_full: float = 3

    # Night: hours outside [SHOP_OPEN_HOUR, SHOP_CLOSE_HOUR). Severity by distance.
    night_full_hours: int = 3  # 3+ hours outside the window is full severity


DEFAULT_CONFIG = RuleConfig()


@dataclass
class RuleResult:
    name: str
    severity: np.ndarray  # float64, shape (n,)
    evidence: pd.Series = field(repr=False)  # str, "" where severity == 0

    @property
    def fired(self) -> np.ndarray:
        return self.severity > 0


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------


def ramp(value: np.ndarray | pd.Series, limit: float, full: float) -> np.ndarray:
    """0 at or below ``limit``; MIN_SEVERITY just above it, rising linearly to 1 at ``full``."""
    v = np.asarray(value, dtype="float64")
    frac = np.clip((v - limit) / (full - limit), 0.0, 1.0)
    sev = MIN_SEVERITY + (1.0 - MIN_SEVERITY) * frac
    return np.where(np.nan_to_num(v, nan=-np.inf) > limit, sev, 0.0)


def _fmt(x: pd.Series, decimals: int) -> pd.Series:
    """Vectorised number formatting with trailing zeros stripped ("20", "62.5")."""
    s = x.astype("float64").round(decimals).astype(str)
    return s.str.replace(r"\.0+$", "", regex=True)


def _evidence(fired: np.ndarray, index: pd.Index, build: Callable[[np.ndarray], pd.Series]) -> pd.Series:
    out = pd.Series("", index=index, dtype="object")
    if fired.any():
        out[fired] = build(fired).to_numpy()
    return out


# --------------------------------------------------------------------------------------
# Rules
# --------------------------------------------------------------------------------------


def hoarding(f: pd.DataFrame, cfg: RuleConfig = DEFAULT_CONFIG) -> RuleResult:
    sev = ramp(f["qty_vs_quota"], cfg.hoarding_limit, cfg.hoarding_full)
    quota = f[ITEM].astype(str).map(policy_frame()["monthly_quota_kg"])

    def build(m: np.ndarray) -> pd.Series:
        return (
            _fmt(f.loc[m, QUANTITY_KG], 1) + " kg " + f.loc[m, ITEM].astype(str) + " in one sale vs "
            + _fmt(quota[m], 1) + " kg monthly quota (" + _fmt(f.loc[m, "qty_vs_quota"], 1) + "x)"
        )

    return RuleResult(FraudType.HOARDING.value, sev, _evidence(sev > 0, f.index, build))


def price_inflation(f: pd.DataFrame, cfg: RuleConfig = DEFAULT_CONFIG) -> RuleResult:
    sev = ramp(f["price_ratio"], cfg.price_limit, cfg.price_full)
    pds = f[ITEM].astype(str).map(policy_frame()["pds_price"])

    def build(m: np.ndarray) -> pd.Series:
        return (
            "Charged ₹" + f.loc[m, "unit_price"].map("{:.2f}".format) + "/kg for "
            + f.loc[m, ITEM].astype(str) + " vs ₹" + pds[m].map("{:.2f}".format)
            + " PDS price (" + _fmt(f.loc[m, "price_ratio"], 1) + "x)"
        )

    return RuleResult(FraudType.PRICE_INFLATION.value, sev, _evidence(sev > 0, f.index, build))


def velocity(f: pd.DataFrame, cfg: RuleConfig = DEFAULT_CONFIG) -> RuleResult:
    sev = ramp(f["shop_velocity"], cfg.velocity_limit, cfg.velocity_full)
    minutes = int(VELOCITY_WINDOW / pd.Timedelta(minutes=1))

    def build(m: np.ndarray) -> pd.Series:
        return (
            f.loc[m, "shop_velocity"].astype(int).astype(str) + " sales at this shop within "
            + str(minutes) + " min (limit " + _fmt(pd.Series([cfg.velocity_limit]), 0).iloc[0] + ")"
        )

    return RuleResult(FraudType.VELOCITY.value, sev, _evidence(sev > 0, f.index, build))


def card_misuse(f: pd.DataFrame, cfg: RuleConfig = DEFAULT_CONFIG) -> RuleResult:
    sev = np.maximum(
        ramp(f["card_daily_count"], cfg.card_daily_limit, cfg.card_daily_full),
        ramp(f["card_daily_shops"], cfg.card_shops_limit, cfg.card_shops_full),
    )
    day = pd.to_datetime(f[TIMESTAMP]).dt.strftime("%Y-%m-%d")

    def build(m: np.ndarray) -> pd.Series:
        return (
            "Card " + f.loc[m, BENEFICIARY_ID].astype(str) + " used "
            + f.loc[m, "card_daily_count"].astype(int).astype(str) + "x at "
            + f.loc[m, "card_daily_shops"].astype(int).astype(str) + " shop(s) on " + day[m]
            + " (limit " + str(int(cfg.card_daily_limit)) + "/day, 1 shop)"
        )

    return RuleResult(FraudType.CARD_MISUSE.value, sev, _evidence(sev > 0, f.index, build))


def night(f: pd.DataFrame, cfg: RuleConfig = DEFAULT_CONFIG) -> RuleResult:
    hour = f["hour"].to_numpy(dtype="int64")
    # Hours outside the window: 07:xx -> 1 (before open), 20:xx -> 1 (after close),
    # 23:xx -> 4, 02:xx -> 6. Inside the window -> 0.
    before = np.where(hour < SHOP_OPEN_HOUR, SHOP_OPEN_HOUR - hour, 0)
    after = np.where(hour >= SHOP_CLOSE_HOUR, hour - SHOP_CLOSE_HOUR + 1, 0)
    sev = ramp(np.maximum(before, after), 0, cfg.night_full_hours)
    ts = pd.to_datetime(f[TIMESTAMP]).dt.strftime("%H:%M")
    window = f"{SHOP_OPEN_HOUR:02d}:00–{SHOP_CLOSE_HOUR:02d}:00"

    def build(m: np.ndarray) -> pd.Series:
        return "Sale at " + ts[m] + ", outside shop hours " + window

    return RuleResult(FraudType.NIGHT.value, sev, _evidence(sev > 0, f.index, build))


RULES: dict[str, Callable[[pd.DataFrame, RuleConfig], RuleResult]] = {
    FraudType.VELOCITY.value: velocity,
    FraudType.HOARDING.value: hoarding,
    FraudType.NIGHT.value: night,
    FraudType.PRICE_INFLATION.value: price_inflation,
    FraudType.CARD_MISUSE.value: card_misuse,
}
RULE_NAMES: tuple[str, ...] = tuple(RULES)


def sev_col(name: str) -> str:
    return f"sev_{name}"


def ev_col(name: str) -> str:
    return f"ev_{name}"


def run_rules(features: pd.DataFrame, cfg: RuleConfig = DEFAULT_CONFIG) -> pd.DataFrame:
    """Return ``features`` with ``sev_<rule>`` (float) and ``ev_<rule>`` (str) per rule."""
    out = features.copy()
    for name, rule in RULES.items():
        r = rule(features, cfg)
        out[sev_col(name)] = r.severity
        out[ev_col(name)] = r.evidence
    return out


def evidence_dicts(row: pd.Series) -> list[dict]:
    """Fired rules for one scored row as ``[{rule, severity, evidence}]``, strongest first."""
    hits = [
        {"rule": n, "severity": round(float(row[sev_col(n)]), 3), "evidence": row[ev_col(n)]}
        for n in RULE_NAMES
        if row[sev_col(n)] > 0
    ]
    return sorted(hits, key=lambda h: (-h["severity"], h["rule"]))


def main() -> None:
    from engine.features import build_features
    from engine.generate import DEFAULT_OUT
    from engine.schema import FRAUD_TYPE

    r = run_rules(build_features(pd.read_parquet(DEFAULT_OUT)))
    label = r[FRAUD_TYPE].astype(str)
    print(f"{'rule':16} {'fired':>6} {'recall(own)':>11} {'precision':>9} {'full-sev':>8}")
    for n in RULE_NAMES:
        fired = r[sev_col(n)] > 0
        own = label == n
        rec = (fired & own).sum() / max(own.sum(), 1)
        prec = (fired & own).sum() / max(fired.sum(), 1)
        print(f"{n:16} {fired.sum():6d} {rec:11.3f} {prec:9.3f} {(r[sev_col(n)] >= 1).sum():8d}")
    for n in RULE_NAMES:
        ex = r.loc[r[sev_col(n)] > 0, ev_col(n)]
        print(f"  {n}: {ex.iloc[0] if len(ex) else '-'}")


if __name__ == "__main__":
    main()
