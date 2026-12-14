"""Blended transaction risk: policy rules + Isolation Forest, with an explanation per row.

Input: a frame from ``engine.rules.run_rules`` (features + ``sev_<rule>``/``ev_<rule>``) and
an ML anomaly score in [0, 1] from ``engine.model.ModelArtifact.score``.

Formula (weights in :class:`ScoreConfig`, all documented here):

1. **Rule score** - the strongest rule dominates, extra rules add a little:

       rule_score = min(1, max_i sev_i + MULTI_RULE_BONUS * (sum_i sev_i - max_i sev_i))

   Taking the max (not an average over rules) is what lets one clear violation flag on
   its own: a single rule at severity 1 gives ``rule_score = 1``.

2. **ML strength** - the anomaly percentile only counts in the extreme tail:

       ml_strength = clip((ml_score - ML_FLOOR) / (1 - ML_FLOOR), 0, 1)

   With ``ML_FLOOR = 0.90`` the 90 % most ordinary transactions get 0, so the model cannot
   add noise to normal rows.

3. **Blend** - noisy-OR, the ML evidence fills the gap the rules leave:

       risk = rule_score + (1 - rule_score) * ML_WEIGHT * ml_strength

   * Monotone in every input; ``risk = 1`` whenever any rule is at full severity.
   * ML alone tops out at ``ML_WEIGHT`` (0.6): only a top ~3 % anomaly
     (``ml_score >= 0.968``) clears the 0.41 cut-off without a rule. That catches patterns
     the rules miss while keeping ML-only flags rare and visible as such.

4. **Flag** - ``flagged = risk >= FLAG_THRESHOLD``. The default 0.41 is tuned on the PR
   curve by ``engine.evaluate.tune_threshold``: the best precision with recall >= 0.95
   (reasoning in that module's docstring).

**Primary cause** is the largest contributor on one scale, not the first rule in a list:
each rule contributes its severity, the model contributes its standalone risk
``ML_WEIGHT * ml_strength``. Ties go to the rule (it carries evidence), then to the
higher severity, then alphabetically - deterministic and independent of ``RULES`` order.
Unflagged rows get ``"none"``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from engine.rules import RULE_NAMES, ev_col, run_rules, sev_col

ML_CAUSE = "ml_anomaly"
NO_CAUSE = "none"
CAUSES: tuple[str, ...] = (*RULE_NAMES, ML_CAUSE)


@dataclass(frozen=True)
class ScoreConfig:
    multi_rule_bonus: float = 0.25  # share of the other rules' severity added to the max
    ml_floor: float = 0.90  # anomaly percentile below which the model adds nothing
    ml_weight: float = 0.60  # max risk the model can give on its own
    flag_threshold: float = 0.41  # tuned: best precision at recall >= 0.95 (engine.evaluate.tune_threshold)


DEFAULT_SCORE_CONFIG = ScoreConfig()


def rule_score(sev: np.ndarray, cfg: ScoreConfig = DEFAULT_SCORE_CONFIG) -> np.ndarray:
    """``sev``: (n, n_rules) severities -> (n,) combined rule score in [0, 1]."""
    if sev.shape[1] == 0:
        return np.zeros(sev.shape[0])
    mx = sev.max(axis=1)
    return np.minimum(1.0, mx + cfg.multi_rule_bonus * (sev.sum(axis=1) - mx))


def ml_strength(ml: np.ndarray, cfg: ScoreConfig = DEFAULT_SCORE_CONFIG) -> np.ndarray:
    ml = np.asarray(ml, dtype="float64")
    return np.clip((ml - cfg.ml_floor) / (1.0 - cfg.ml_floor), 0.0, 1.0)


def blend(rules: np.ndarray, ml: np.ndarray, cfg: ScoreConfig = DEFAULT_SCORE_CONFIG) -> np.ndarray:
    """Noisy-OR of the rule score and the weighted ML strength."""
    return rules + (1.0 - rules) * cfg.ml_weight * ml_strength(ml, cfg)


def contributions(scored_rules: pd.DataFrame, ml: np.ndarray, cfg: ScoreConfig = DEFAULT_SCORE_CONFIG) -> pd.DataFrame:
    """Per-row contribution of each cause on one 0-1 scale (columns = ``CAUSES``)."""
    out = pd.DataFrame({n: scored_rules[sev_col(n)].to_numpy(dtype="float64") for n in RULE_NAMES}, index=scored_rules.index)
    out[ML_CAUSE] = cfg.ml_weight * ml_strength(ml, cfg)
    return out[list(CAUSES)]


def primary_cause(contrib: pd.DataFrame, flagged: np.ndarray) -> np.ndarray:
    """Largest contributor per row; ties -> rule before ML, then alphabetical. ``"none"`` if unflagged."""
    # Fixed tie-break order: rules alphabetically, ML last. Independent of RULES order.
    order = sorted(RULE_NAMES) + [ML_CAUSE]
    vals = contrib[order].to_numpy()
    idx = vals.argmax(axis=1)  # argmax returns the first max -> the tie-break above
    cause = np.asarray(order, dtype=object)[idx]
    has_any = vals.max(axis=1) > 0
    return np.where(flagged & has_any, cause, NO_CAUSE)


def score_frame(rules_frame: pd.DataFrame, ml: np.ndarray, cfg: ScoreConfig = DEFAULT_SCORE_CONFIG) -> pd.DataFrame:
    """Add ``rule_score``, ``ml_score``, ``risk``, ``flagged``, ``primary_cause``, ``n_rules``,
    ``explanation`` to a ``run_rules`` frame."""
    ml = np.asarray(ml, dtype="float64")
    if ml.shape != (len(rules_frame),):
        raise ValueError(f"ml score has shape {ml.shape}, expected ({len(rules_frame)},)")
    sev = rules_frame[[sev_col(n) for n in RULE_NAMES]].to_numpy(dtype="float64")
    rs = rule_score(sev, cfg)
    risk = blend(rs, ml, cfg)
    flagged = risk >= cfg.flag_threshold
    contrib = contributions(rules_frame, ml, cfg)

    out = rules_frame.copy()
    out["rule_score"] = rs
    out["ml_score"] = ml
    out["risk"] = risk
    out["flagged"] = flagged
    out["primary_cause"] = primary_cause(contrib, flagged)
    out["n_rules"] = (sev > 0).sum(axis=1)
    out["explanation"] = _explanation(rules_frame, ml, contrib, cfg)
    return out


def _explanation(rf: pd.DataFrame, ml: np.ndarray, contrib: pd.DataFrame, cfg: ScoreConfig) -> pd.Series:
    """Fired rules' evidence, strongest first, joined with "; " (plus the ML note if it counts)."""
    # Rank the rule evidence columns per row by severity (vectorised over columns).
    sev = rf[[sev_col(n) for n in RULE_NAMES]].to_numpy(dtype="float64")
    ev = rf[[ev_col(n) for n in RULE_NAMES]].to_numpy(dtype=object)
    order = np.argsort(-sev, axis=1, kind="stable")
    ranked_ev = np.take_along_axis(ev, order, axis=1)
    ranked_sev = np.take_along_axis(sev, order, axis=1)
    parts = pd.DataFrame(np.where(ranked_sev > 0, ranked_ev, ""), index=rf.index)
    ml_part = pd.Series("", index=rf.index, dtype=object)
    counts = contrib[ML_CAUSE].to_numpy() > 0
    if counts.any():
        pct = pd.Series((100 * ml).round(1), index=rf.index).astype(str)
        ml_part[counts] = ("Unusual pattern: more anomalous than " + pct[counts] + "% of training transactions").to_numpy()
    parts["ml"] = ml_part
    # Column-wise join (no per-row Python): append "; " + part wherever both sides are non-empty.
    joined = pd.Series("", index=rf.index, dtype=object)
    for col in parts.columns:
        p = parts[col].astype(str)
        sep = np.where((joined != "") & (p != ""), "; ", "")
        joined = joined + sep + p
    return joined


def explain_row(row: pd.Series, cfg: ScoreConfig = DEFAULT_SCORE_CONFIG) -> dict:
    """Structured explanation for one scored row (for the API / dossier)."""
    from engine.rules import evidence_dicts

    ms = float(ml_strength(np.array([row["ml_score"]]), cfg)[0])
    return {
        "risk": round(float(row["risk"]), 3),
        "flagged": bool(row["flagged"]),
        "primary_cause": row["primary_cause"],
        "rule_score": round(float(row["rule_score"]), 3),
        "ml_score": round(float(row["ml_score"]), 3),
        "ml_contribution": round(cfg.ml_weight * ms, 3),
        "rules": evidence_dicts(row),
    }


def score(features: pd.DataFrame, model=None, cfg: ScoreConfig = DEFAULT_SCORE_CONFIG) -> pd.DataFrame:
    """Full pipeline from features: rules -> ML -> blended risk. Loads/trains the default model if none given."""
    from engine.model import load_or_train

    art = model if model is not None else load_or_train(features)
    return score_frame(run_rules(features), art.score(features), cfg)


def config_dict(cfg: ScoreConfig = DEFAULT_SCORE_CONFIG) -> dict:
    return asdict(cfg)


def main() -> None:
    from engine.features import build_features
    from engine.generate import DEFAULT_OUT
    from engine.schema import FRAUD_TYPE

    s = score(build_features(pd.read_parquet(DEFAULT_OUT)))
    y = s[FRAUD_TYPE].astype(str) != "none"
    tp = int((s["flagged"] & y).sum())
    print(f"config: {config_dict()}")
    print(f"flagged {int(s['flagged'].sum())} / {len(s)}  precision={tp / max(s['flagged'].sum(), 1):.3f}  recall={tp / max(y.sum(), 1):.3f}")
    print(pd.crosstab(s[FRAUD_TYPE].astype(str), s["primary_cause"]).to_string())
    ex = s[s["flagged"]].iloc[0]
    print(explain_row(ex))
    print(ex["explanation"])


if __name__ == "__main__":
    main()
