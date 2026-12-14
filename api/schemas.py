"""Pydantic response models for every API endpoint.

These are the typed contract the web app codes against (``GET /openapi.json``). Views in
:mod:`api.views` still build plain dicts; FastAPI validates and serialises them through
these models. Timestamps stay ISO-8601 strings exactly as the views emit them, and every
field that can be missing (no labels, no coordinates, too few weeks for trends) is
``Optional``. ``python -m api.check_openapi`` checks that the schema exports cleanly
and that no view field is dropped by a model.
"""

from __future__ import annotations

from typing import Annotated, Literal, Union

from pydantic import BaseModel, ConfigDict, Field

Band = Literal["high", "elevated", "low"]
AlertType = Literal["new_high_risk", "rising", "threshold_breach"]
Severity = Literal["critical", "high", "medium"]


class Model(BaseModel):
    model_config = ConfigDict(extra="ignore")


# --------------------------------------------------------------------------------------
# meta
# --------------------------------------------------------------------------------------


class Health(Model):
    status: Literal["ok", "starting"]
    version: str


class DatasetSummary(Model):
    id: str
    name: str
    rows: int
    shops: int
    flagged: int
    labelled: bool
    model_version: str
    scored_at: str
    build_seconds: float


# --------------------------------------------------------------------------------------
# GET /overview
# --------------------------------------------------------------------------------------


class DistrictRow(Model):
    district: str
    transactions: int
    flagged: int
    leakage_inr: float
    shops: int
    high_risk_shops: int


class Scope(Model):
    district: str | None
    districts: list[DistrictRow]


class Period(Model):
    start: str | None
    end: str | None


class Kpis(Model):
    transactions: int
    flagged: int
    flag_rate: float | None
    leakage_inr: float | None
    leakage_flagged_inr: float | None
    value_under_review_inr: float | None
    volume_kg: float | None
    shops: int
    precision: float | None = Field(description="Against labels; null when the dataset is unlabelled")
    recall: float | None
    labelled: bool
    metrics_scope: Literal["all", "district"]


class Integrity(Model):
    score: float = Field(description="0-100: 100 x (1 - flagged kg / distributed kg)")
    flagged_kg: float
    volume_kg: float
    high_shops: int
    elevated_shops: int
    verdict: str
    formula: str


class CompositionRow(Model):
    cause: str
    count: int
    share: float
    leakage_inr: float
    value_under_review_inr: float


class MonthlyPoint(Model):
    month: str
    transactions: int
    flagged: int
    leakage_inr: float
    leakage_flagged_inr: float
    value_under_review_inr: float


class WeeklyPoint(Model):
    week: int
    start: str
    end: str
    partial: bool
    transactions: int
    flagged: int
    risk_share: float
    leakage_inr: float


class DailyPoint(Model):
    day: str
    transactions: int
    flagged: int
    risk_share: float
    leakage_inr: float


class Trend(Model):
    monthly: list[MonthlyPoint]
    weekly: list[WeeklyPoint]
    daily: list[DailyPoint]


class HeatmapCell(Model):
    weekday: int = Field(ge=0, le=6, description="0 = Monday")
    hour: int = Field(ge=0, le=23)
    transactions: int
    flagged: int
    off_hours: bool


class HeatmapCallout(HeatmapCell):
    label: str
    note: str


class Heatmap(Model):
    weekdays: list[str]
    hours: list[int]
    cells: list[HeatmapCell]
    max: int
    off_hours_callout: HeatmapCallout | None


class Overview(Model):
    dataset: str
    scored_at: str
    model_version: str
    scope: Scope
    period: Period
    kpis: Kpis
    integrity: Integrity
    composition: list[CompositionRow]
    trend: Trend
    heatmap: Heatmap


# --------------------------------------------------------------------------------------
# GET /shops
# --------------------------------------------------------------------------------------


class ShopRow(Model):
    shop_id: str
    district: str
    rank: int
    shop_risk: float
    risk_index: float
    band: Band
    top_cause: str
    n_txns: int
    n_flagged: int
    txn_flag_share: float
    volume_kg: float
    leakage_inr: float
    value_under_review_inr: float
    expected_recovery_inr: float | None
    queue_rank: int | None
    rising: bool
    wow_change: float | None
    n_peer_outliers: int
    last_flagged_at: str | None
    lat: float | None
    lon: float | None


class ShopFilters(Model):
    district: str | None
    band: Band | None
    cause: str | None
    rising: bool | None
    q: str | None


class ShopPage(Model):
    total: int
    page: int
    page_size: int
    pages: int
    sort: str
    order: Literal["asc", "desc"]
    filters: ShopFilters
    network_rate: float | None
    items: list[ShopRow]


# --------------------------------------------------------------------------------------
# GET /shops/{id}
# --------------------------------------------------------------------------------------


class DossierShop(ShopRow):
    n_shops: int
    peer_outliers: list[str]
    true_fraud_share: float | None = Field(None, description="Labelled datasets only")


class Contributor(Model):
    cause: str
    contribution: float
    share_of_score: float


class DossierScores(Model):
    shop_risk: float
    risk_index: float
    band: Band
    network_rate: float | None
    contributors: list[Contributor]


class FlaggedSale(Model):
    transaction_id: str
    timestamp: str
    risk: float
    primary_cause: str
    explanation: str


class QueueSale(FlaggedSale):
    leakage_inr: float


class DossierEvidence(Model):
    top_flagged: list[FlaggedSale]
    queue_reasons: list[str]
    peer_evidence: list[str]
    trend_evidence: str | None


class QueueEntry(Model):
    queue_rank: int
    shop_id: str
    district: str
    expected_recovery_inr: float
    flagged_leakage_inr: float
    confidence: float
    recovery_by_cause: dict[str, float]
    shop_risk: float
    risk_index: float
    band: Band
    n_flagged: int
    rising: bool
    reasons: list[str]
    top_sales: list[QueueSale]


class ItemLeakage(Model):
    item: str
    leakage_inr: float
    excess_kg: float
    flagged: int


class ShopLeakage(Model):
    leakage_inr: float
    diversion_inr: float
    overcharge_inr: float
    leakage_flagged_inr: float
    excess_kg: float
    value_under_review_inr: float
    by_item: list[ItemLeakage]


class PeerMetric(Model):
    metric: str
    label: str
    value: float
    peer_mean: float | None
    z: float | None
    outlier: bool
    direction: Literal["above", "below", "equal"] | None


class PeerComparison(Model):
    shop_id: str
    district: str
    n_peers: int
    outlier_z: float
    metrics: list[PeerMetric]
    evidence: list[str]


class ShopDailyPoint(Model):
    day: str
    n_txns: int
    n_flagged: int
    risk_share: float
    leakage_inr: float


class ShopWeeklyPoint(Model):
    week: int
    start: str
    end: str
    partial: bool
    n_flagged: int
    risk_share: float
    leakage_inr: float


class Timeline(Model):
    shop_id: str
    daily: list[ShopDailyPoint]
    weekly: list[ShopWeeklyPoint]
    rising: bool
    change: float
    ratio: float | None
    evidence: str


class RuleEvidence(Model):
    rule: str
    severity: float
    evidence: str


class Transaction(Model):
    transaction_id: str
    timestamp: str | None
    beneficiary_id: str
    item: str
    quantity_kg: float | None
    amount_inr: float | None
    unit_price_inr: float | None
    risk: float
    rule_score: float
    ml_score: float
    flagged: bool
    primary_cause: str
    explanation: str
    evidence: list[RuleEvidence]
    leakage_inr: float
    excess_kg: float
    label: str | None = Field(None, description="Ground-truth fraud_type; labelled datasets only")


class TransactionPage(Model):
    total: int
    flagged_total: int
    offset: int
    limit: int
    flagged_only: bool
    items: list[Transaction]


class Dossier(Model):
    dataset: str
    shop: DossierShop
    scores: DossierScores
    evidence: DossierEvidence
    queue: QueueEntry | None
    leakage: ShopLeakage
    peers: PeerComparison
    timeline: Timeline | None
    transactions: TransactionPage


# --------------------------------------------------------------------------------------
# GET /metrics
# --------------------------------------------------------------------------------------


class Confusion(Model):
    tp: int
    fp: int
    fn: int
    tn: int


class OverallMetrics(Model):
    precision: float
    recall: float
    f1: float
    accuracy: float
    support: int
    n_flagged: int
    confusion: Confusion


class Attribution(Model):
    precision: float
    recall: float
    f1: float
    predicted: int


class TypeMetrics(Model):
    support: int
    detected: int
    detection_recall: float
    attribution: Attribution


class CauseConfusion(Model):
    rows: list[str] = Field(description="True fraud types")
    cols: list[str] = Field(description="Predicted primary causes")
    counts: list[list[int]]


class PrPoint(Model):
    threshold: float | None
    precision: float
    recall: float


class PrCurve(Model):
    average_precision: float | None
    roc_auc: float | None
    points: list[PrPoint]


class ThresholdRow(Model):
    threshold: float
    precision: float
    recall: float
    f1: float
    n_flagged: int
    tp: int
    fp: int
    fn: int
    tn: int


class OperatingPoint(Model):
    threshold: float
    precision: float
    recall: float
    f1: float
    n_flagged: int


class ThresholdTuning(Model):
    policy: str
    target_recall: float
    exact_threshold: float
    chosen: OperatingPoint
    max_f1: OperatingPoint
    reason: str


class CurvePoint(Model):
    threshold: float
    n_flagged: int
    flag_rate: float
    precision: float | None = None
    recall: float | None = None
    f1: float | None = None
    tp: int | None = None
    fp: int | None = None
    fn: int | None = None
    tn: int | None = None


class ScoreConfig(Model):
    multi_rule_bonus: float
    ml_floor: float
    ml_weight: float
    flag_threshold: float


class Metrics(Model):
    dataset: str
    model_version: str
    labelled: bool
    threshold: float
    n_rows: int
    base_rate: float | None
    overall: OverallMetrics | None
    per_type: dict[str, TypeMetrics] | None
    cause_confusion: CauseConfusion | None
    pr_curve: PrCurve | None
    thresholds: list[ThresholdRow] | None
    threshold_tuning: ThresholdTuning | None
    threshold_curve: list[CurvePoint]
    score_config: ScoreConfig | None
    caveat: str


# --------------------------------------------------------------------------------------
# GET /queue
# --------------------------------------------------------------------------------------


class QueueItem(QueueEntry):
    top_cause: str
    leakage_inr: float
    value_under_review_inr: float
    lat: float | None
    lon: float | None


class QueueFilters(Model):
    district: str | None
    include_zero: bool


class Queue(Model):
    dataset: str
    total: int
    offset: int
    limit: int
    filters: QueueFilters
    total_expected_recovery_inr: float
    ranking: str
    items: list[QueueItem]


# --------------------------------------------------------------------------------------
# GET /map
# --------------------------------------------------------------------------------------


class MapFilters(Model):
    district: str | None
    band: Band | None


class Bounds(Model):
    min_lat: float
    max_lat: float
    min_lon: float
    max_lon: float


class MapPoint(Model):
    shop_id: str
    district: str
    lat: float
    lon: float
    shop_risk: float
    risk_index: float
    band: Band
    top_cause: str
    n_txns: int
    n_flagged: int
    volume_kg: float
    leakage_inr: float
    expected_recovery_inr: float | None
    queue_rank: int | None
    rising: bool


class UnmappedShop(Model):
    shop_id: str
    district: str
    band: Band


class MapData(Model):
    dataset: str
    filters: MapFilters
    bounds: Bounds | None
    districts: list[DistrictRow]
    points: list[MapPoint]
    unmapped: list[UnmappedShop]


# --------------------------------------------------------------------------------------
# GET /alerts
# --------------------------------------------------------------------------------------


class NewHighRiskMetrics(Model):
    risk_index: float | None
    previous_band: str
    leakage_inr: float | None


class RisingMetrics(Model):
    change: float | None
    ratio: float | None
    n_flagged_now: int


class BreachMetrics(Model):
    n_sales: int
    rules: list[str]
    worst_transaction_id: str
    leakage_inr: float


class _AlertBase(Model):
    id: str = Field(description="Stable id for unread state")
    severity: Severity
    shop_id: str
    district: str
    title: str
    reason: str
    timestamp: str | None


class NewHighRiskAlert(_AlertBase):
    type: Literal["new_high_risk"]
    metrics: NewHighRiskMetrics


class RisingAlert(_AlertBase):
    type: Literal["rising"]
    metrics: RisingMetrics


class BreachAlert(_AlertBase):
    type: Literal["threshold_breach"]
    metrics: BreachMetrics


Alert = Annotated[Union[NewHighRiskAlert, RisingAlert, BreachAlert], Field(discriminator="type")]


class AlertFilters(Model):
    district: str | None
    type: AlertType | None
    severity: Severity | None
    window_hours: int


class AlertCounts(Model):
    by_type: dict[AlertType, int]
    by_severity: dict[Severity, int]


class Alerts(Model):
    dataset: str
    as_of: str | None
    total: int
    filters: AlertFilters
    counts: AlertCounts
    items: list[Alert]


class ErrorDetail(Model):
    detail: str
