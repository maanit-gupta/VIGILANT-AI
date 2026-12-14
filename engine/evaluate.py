"""Evaluation of the blended scorer against the ``fraud_type`` ground truth.

Input: a frame from ``engine.score.score_frame`` that still carries ``fraud_type``.

What is measured (all written to ``metrics.json`` by :func:`write_metrics`):

* **Overall (binary)** - fraud = ``fraud_type != "none"``, predicted = ``flagged``.
  Precision, recall, F1, accuracy and the 2x2 confusion matrix.
* **Per fraud type** - two questions, kept apart on purpose:
  - *detection recall*: of the rows of type T, how many were flagged at all
    (catching it for the wrong reason still sends an inspector);
  - *attribution* precision / recall / F1: treating ``primary_cause`` as a multi-class
    prediction of the type, how often the stated cause is the true one. This is what an
    inspector reading the explanation relies on.
* **Cause confusion matrix** - true ``fraud_type`` x ``primary_cause`` counts.
* **PR curve** on the continuous ``risk``, plus average precision, ROC-AUC and the
  precision/recall/F1/flag-count at a fixed grid of thresholds (for the Model page slider).
* **Threshold tuning** (:func:`tune_threshold`) - the default cut-off is read off the full
  (not downsampled) PR curve: **the highest-precision threshold with recall >= 0.95**.

  Why 0.95 and not 0.90: a missed case is grain that keeps leaking every month, while a
  false flag costs one inspector visit that clears the shop. On the demo data, recall >= 0.90
  would allow a cut-off of ~0.76, missing ~90 more frauds (mostly velocity) for +1.8 pt
  precision. Recall >= 0.95 lands at 0.41 (P 0.973, R 0.951). Against the old 0.5 that is
  +13 frauds caught for +24 false flags (about 2 visits per extra case): an acceptable price
  at a 4 % base rate. The tuned value is floored to two
  decimals (flooring can only raise recall) and is the ``ScoreConfig.flag_threshold``
  default; ``main`` warns if the two drift apart after the data or weights change.

No metric here is evidence of real-world accuracy: the labels come from the synthetic
generator, so the numbers show the method works on the profiles it was built for.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from engine.schema import FRAUD_TYPE, FRAUD_TYPES, FraudType
from engine.score import CAUSES, DEFAULT_SCORE_CONFIG, NO_CAUSE, ScoreConfig, config_dict

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_METRICS_PATH = ROOT / "data" / "demo" / "metrics.json"
THRESHOLDS: tuple[float, ...] = tuple(round(t, 2) for t in np.arange(0.05, 1.0001, 0.05))
PR_CURVE_POINTS = 200  # max points kept from the PR curve (downsampled, endpoints kept)
TARGET_RECALL = 0.95  # threshold policy: best precision subject to this recall (see docstring)


def _safe_div(a: float, b: float) -> float:
    return float(a / b) if b else 0.0


def _prf(tp: int, fp: int, fn: int) -> dict:
    p, r = _safe_div(tp, tp + fp), _safe_div(tp, tp + fn)
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(_safe_div(2 * p * r, p + r), 4)}


def binary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    y_true, y_pred = np.asarray(y_true, bool), np.asarray(y_pred, bool)
    tp = int((y_true & y_pred).sum())
    fp = int((~y_true & y_pred).sum())
    fn = int((y_true & ~y_pred).sum())
    tn = int((~y_true & ~y_pred).sum())
    return {
        **_prf(tp, fp, fn),
        "accuracy": round(_safe_div(tp + tn, len(y_true)), 4),
        "support": int(y_true.sum()),
        "n_flagged": int(y_pred.sum()),
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
    }


def per_type_metrics(labels: pd.Series, flagged: np.ndarray, cause: pd.Series) -> dict:
    """Detection recall and cause attribution P/R/F1 for every fraud type."""
    labels, cause = labels.astype(str).to_numpy(), cause.astype(str).to_numpy()
    flagged = np.asarray(flagged, bool)
    out = {}
    for t in FRAUD_TYPES:
        is_t, said_t = labels == t, cause == t
        tp = int((is_t & said_t).sum())
        out[t] = {
            "support": int(is_t.sum()),
            "detected": int((is_t & flagged).sum()),
            "detection_recall": round(_safe_div((is_t & flagged).sum(), is_t.sum()), 4),
            "attribution": {**_prf(tp, int((~is_t & said_t).sum()), int((is_t & ~said_t).sum())), "predicted": int(said_t.sum())},
        }
    return out


def cause_confusion(labels: pd.Series, cause: pd.Series) -> dict:
    """``{"rows": true types, "cols": causes, "counts": [[...]]}`` with every type/cause present."""
    rows = [FraudType.NONE.value, *FRAUD_TYPES]
    cols = [*CAUSES, NO_CAUSE]
    ct = pd.crosstab(labels.astype(str), cause.astype(str)).reindex(index=rows, columns=cols, fill_value=0)
    return {"rows": rows, "cols": cols, "counts": ct.astype(int).to_numpy().tolist()}


def threshold_table(y_true: np.ndarray, risk: np.ndarray, thresholds=THRESHOLDS) -> list[dict]:
    y_true, risk = np.asarray(y_true, bool), np.asarray(risk, float)
    rows = []
    for t in thresholds:
        m = binary_metrics(y_true, risk >= t)
        rows.append({"threshold": float(t), **{k: m[k] for k in ("precision", "recall", "f1", "n_flagged")}, **m["confusion"]})
    return rows


def pr_curve(y_true: np.ndarray, risk: np.ndarray, max_points: int = PR_CURVE_POINTS) -> dict:
    """PR curve on ``risk`` (downsampled), with average precision and ROC-AUC."""
    y_true, risk = np.asarray(y_true, bool), np.asarray(risk, float)
    if y_true.all() or not y_true.any():
        return {"average_precision": None, "roc_auc": None, "points": []}
    prec, rec, thr = precision_recall_curve(y_true, risk)
    # precision_recall_curve returns len(thr)+1 points; the last is (P=1, R=0) with no threshold.
    thr = np.append(thr, np.nan)
    idx = np.unique(np.linspace(0, len(prec) - 1, min(max_points, len(prec))).round().astype(int))
    points = [
        {"threshold": None if np.isnan(thr[i]) else round(float(thr[i]), 4), "precision": round(float(prec[i]), 4), "recall": round(float(rec[i]), 4)}
        for i in idx
    ]
    return {
        "average_precision": round(float(average_precision_score(y_true, risk)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, risk)), 4),
        "points": points,
    }


def tune_threshold(y_true: np.ndarray, risk: np.ndarray, target_recall: float = TARGET_RECALL) -> dict:
    """Highest-precision cut-off on the full PR curve with recall >= ``target_recall``.

    Ties in precision go to the higher recall. The threshold is floored to 0.01 so the
    rounded value keeps the recall guarantee. Max-F1 is reported alongside for reference.
    """
    y_true, risk = np.asarray(y_true, bool), np.asarray(risk, float)
    if y_true.all() or not y_true.any():
        raise ValueError("threshold tuning needs both classes")
    prec, rec, thr = precision_recall_curve(y_true, risk)
    prec, rec = prec[:-1], rec[:-1]  # drop the threshold-less (P=1, R=0) end point
    ok = np.flatnonzero(rec >= target_recall)
    best = ok[np.lexsort((-rec[ok], -prec[ok]))[0]]  # max precision, then max recall
    chosen = float(np.floor(thr[best] * 100) / 100)
    f1 = 2 * prec * rec / np.where(prec + rec > 0, prec + rec, 1)
    i_f1 = int(np.argmax(f1))

    def at(t: float) -> dict:
        m = binary_metrics(y_true, risk >= t)
        return {"threshold": round(t, 4), **{k: m[k] for k in ("precision", "recall", "f1", "n_flagged")}}

    return {
        "policy": f"highest precision with recall >= {target_recall}",
        "target_recall": target_recall,
        "exact_threshold": round(float(thr[best]), 4),
        "chosen": at(chosen),
        "max_f1": at(float(thr[i_f1])),
        "reason": (
            "A missed case keeps leaking grain every month; a false flag costs one inspector visit. "
            "So recall is the constraint and precision is maximised under it. The value is floored to 0.01, "
            "which only raises recall."
        ),
    }


def evaluate(scored: pd.DataFrame, cfg: ScoreConfig = DEFAULT_SCORE_CONFIG) -> dict:
    """All metrics for a scored, labelled frame (see module docstring)."""
    if FRAUD_TYPE not in scored:
        raise ValueError(f"cannot evaluate without the {FRAUD_TYPE!r} label column")
    labels = scored[FRAUD_TYPE].astype(str)
    y = (labels != FraudType.NONE.value).to_numpy()
    flagged = scored["flagged"].to_numpy(bool)
    risk = scored["risk"].to_numpy(float)
    return {
        "n_rows": int(len(scored)),
        "base_rate": round(float(y.mean()), 4),
        "score_config": config_dict(cfg),
        "threshold": cfg.flag_threshold,
        "overall": binary_metrics(y, flagged),
        "per_type": per_type_metrics(labels, flagged, scored["primary_cause"]),
        "cause_confusion": cause_confusion(labels, scored["primary_cause"]),
        "pr_curve": pr_curve(y, risk),
        "thresholds": threshold_table(y, risk),
        "threshold_tuning": tune_threshold(y, risk),
        "caveat": "Labels come from the seeded synthetic generator; these numbers show the method on known fraud profiles, not real-world accuracy.",
    }


def write_metrics(metrics: dict, path: Path = DEFAULT_METRICS_PATH) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n")
    return path


def main() -> None:
    from engine.features import build_features
    from engine.generate import DEFAULT_OUT
    from engine.score import score

    m = evaluate(score(build_features(pd.read_parquet(DEFAULT_OUT))))
    path = write_metrics(m)
    o = m["overall"]
    print(f"wrote {path.relative_to(ROOT)}  rows={m['n_rows']}  base rate={m['base_rate']}")
    print(f"overall @ {m['threshold']}: P={o['precision']} R={o['recall']} F1={o['f1']}  {o['confusion']}")
    print(f"AP={m['pr_curve']['average_precision']}  ROC-AUC={m['pr_curve']['roc_auc']}")
    tt = m["threshold_tuning"]
    c = tt["chosen"]
    print(f"tuned ({tt['policy']}): {c['threshold']}  P={c['precision']} R={c['recall']} F1={c['f1']}  (max-F1 at {tt['max_f1']['threshold']})")
    if abs(c["threshold"] - m["threshold"]) > 1e-9:
        print(f"WARNING: ScoreConfig.flag_threshold={m['threshold']} differs from the tuned {c['threshold']}; update engine/score.py")
    for t, v in m["per_type"].items():
        a = v["attribution"]
        print(f"  {t:16s} detect={v['detection_recall']:.3f}  cause P={a['precision']:.3f} R={a['recall']:.3f} F1={a['f1']:.3f}")
    print(pd.DataFrame(m["thresholds"])[["threshold", "precision", "recall", "f1", "n_flagged"]].to_string(index=False))


if __name__ == "__main__":
    main()
