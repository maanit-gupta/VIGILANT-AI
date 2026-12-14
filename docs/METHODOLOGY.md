# VIGILANT-AI methodology

How the engine turns PDS (Public Distribution System) transactions into flags, rupee figures and an inspection queue, and how far its numbers can be trusted.

All numbers below come from the seeded demo dataset (`data/demo/transactions.parquet`, 50,000 rows, seed 42, November 2026) and `data/demo/metrics.json`. To reproduce them, run the module named in each section with `python -m engine.<module>`.

> **The main caveat:** every accuracy figure here is measured against labels written by our own synthetic generator. It shows the method works on the fraud profiles it was designed for. It is **not** evidence of real-world accuracy. See [Known limitations](#known-limitations).

---

## 1. Pipeline

```
generate → features → rules ─┐
                  └→ model ───┴→ score → evaluate
                                   └→ leakage → shop_risk / peers / trends → inspection
```

There is one schema (`engine/schema.py`) and one pipeline. Nothing downstream reads `fraud_type`, except `evaluate` and the sanity checks that each module's `main()` prints.

### Schema and policy table

Required columns: `TransactionID, ShopID, BeneficiaryID, Timestamp, Item, Quantity_kg, Amount, District`. `Lat` and `Lon` are nullable; a shop with no coordinates is shown as unmapped and never gets random ones. `fraud_type` is optional and appears only in labelled data. `conform()` raises an error when a required column is missing; it never fills one in.

Item policy. These are **assumed** values, loosely based on NFSA / Delhi PDS scales. They are policy inputs, not measured data.

| Item | PDS ₹/kg | Market ₹/kg | Gap ₹/kg | Monthly quota per card |
|---|---|---|---|---|
| Rice | 3.00 | 40.00 | 37.00 | 20 kg |
| Wheat | 2.00 | 32.00 | 30.00 | 15 kg |
| Sugar | 13.50 | 45.00 | 31.50 | 2 kg |
| Salt | 8.00 | 25.00 | 17.00 | 1 kg |

Permitted shop hours are 08:00–20:00.

### Synthetic data (`engine/generate.py`)

- One `numpy` Generator, seeded. A fixed shop registry (50 shops, 7 districts, from `data/processed/delhi_shop_locations.csv`). A fixed date anchor (1 Nov 2026, 30 days). The same arguments always produce the same frame.
- Legitimate sales: 12,000 cards, item mix 45/35/12/8 (rice/wheat/sugar/salt), quantity 25–100 % of the monthly quota, charged at the PDS price, during shop hours.
- Five fraud profiles, 0.8 % of rows each (4 % in total, 400 rows each). Each fraud row carries exactly one signature:

| `fraud_type` | Signature as generated |
|---|---|
| `velocity` | bursts of 20 ghost sales at one shop within 15 minutes |
| `hoarding` | 2.5–6× the monthly quota in a single sale |
| `night` | sale between 22:00 and 05:59 |
| `price_inflation` | charged 1.8–4× the PDS price per kg |
| `card_misuse` | one card used 20 times in a day at random shops |

---

## 2. Features (`engine/features.py`)

All features are vectorised: column operations, `groupby().transform` and sorted `searchsorted`, with no `df.apply`. They are computed from transaction columns only. The model trains on exactly these 11 columns (`FEATURE_COLUMNS`):

| Feature | Definition |
|---|---|
| `unit_price` | Amount / Quantity_kg (₹/kg) |
| `price_ratio` | unit_price / item PDS price (1.0 = the official price) |
| `unit_price_dev` | unit_price / item median unit price − 1 |
| `qty_vs_quota` | Quantity_kg / item monthly quota |
| `card_month_qty_vs_quota` | the card's kg of this item in the calendar month / quota |
| `hour` | hour of day, 0–23 |
| `is_night` | 1 if outside [08:00, 20:00) |
| `shop_hour_count` | sales at the shop in the same calendar hour |
| `shop_velocity` | sales at the shop in the trailing 15 min, including this one |
| `card_daily_count` | uses of the card on that calendar day |
| `card_daily_shops` | distinct shops the card was used at that day |

IDs, coordinates and raw amounts are deliberately left out, so the model cannot memorise a shop or a card.

---

## 3. Rules (`engine/rules.py`)

Each rule returns a **severity** in [0, 1] and an **evidence string**. Severity is a linear ramp, `(value − limit) / (full − limit)`, clipped to [0, 1] with a floor of 0.1, so a value just over the limit still shows as non-zero. All limits are **fixed policy values** (`RuleConfig`). They are not percentiles of the data being judged, so a dataset full of fraud cannot raise its own bar. This fixes the old `min(p95, cap)` logic, which was inverted.

| Rule | Fires above | Full severity at | Example evidence |
|---|---|---|---|
| hoarding | qty > 1.0× monthly quota | 2.0× | "51.5 kg Wheat in one sale vs 15 kg monthly quota (3.4x)" |
| price_inflation | unit price > 1.10× PDS | 1.50× | "Charged ₹5.74/kg for Wheat vs ₹2.00 PDS price (2.9x)" |
| velocity | > 6 sales / 15 min at one shop | 15 | "7 sales at this shop within 15 min (limit 6)" |
| card_misuse | > 4 uses/day **or** > 1 shop/day (max of both) | 10 uses / 3 shops | "Card RC_011986 used 20x at 17 shop(s) on 2026-11-01 (limit 4/day, 1 shop)" |
| night | any hour outside 08–20 | 3 h outside | "Sale at 00:21, outside shop hours 08:00–20:00" |

Price inflation uses **₹/kg against the PDS price**, not `Amount`. A large purchase at the right price is hoarding, not inflation, so it is not counted twice. The old hash-based 0.85–1.15 "variance multiplier" has been removed: the same input always gives the same score.

---

## 4. Anomaly model (`engine/model.py`)

- **Isolation Forest** (scikit-learn), `n_estimators=300`, `max_samples=1024`, `random_state=42`. Unsupervised: the labels are never seen. It is trained on the 11 features of the demo data.
- **Score mapping:** `raw = −score_samples(x)`, and `ml_score` is the share of training rows whose raw score is ≤ this row's. That makes it a percentile: 0.99 means "more unusual than 99 % of training sales". The mapping is monotone, has no tuned temperature, and behaves the same for any dataset scored against the saved model.
- **Artifact:** `models/isolation_forest.joblib` holds the estimator, `MODEL_VERSION` (`iforest-1.0.0`), the ordered feature list, the sorted training scores and the parameters. `load()` refuses a bundle whose version or feature list doesn't match the code, so a stale model can't silently score a different feature layout.

---

## 5. Blended risk (`engine/score.py`)

Weights are set in `ScoreConfig`:

| Knob | Value | Meaning |
|---|---|---|
| `multi_rule_bonus` | 0.25 | share of the other rules' severity added to the strongest |
| `ml_floor` | 0.90 | anomaly percentile below which the model adds nothing |
| `ml_weight` | 0.60 | the highest risk the model can give on its own |
| `flag_threshold` | 0.41 | tuned cut-off (§6.2) |

1. `rule_score = min(1, max_i sev_i + 0.25 · (Σ sev_i − max_i sev_i))`. The strongest rule dominates, so **a single rule at full severity flags on its own** (risk = 1). This fixes the old bug where a 100 kg hoard scored about 34/100 and was marked Normal.
2. `ml_strength = clip((ml_score − 0.90) / 0.10, 0, 1)`. Only the top 10 % tail counts.
3. `risk = rule_score + (1 − rule_score) · 0.6 · ml_strength` (noisy-OR). Risk is monotone in every input. With no rule firing, a sale needs `ml_score ≥ 0.968` (roughly the top 3 % of anomalies) to clear 0.41.
4. `flagged = risk ≥ 0.41`.

**Primary cause** is the largest contributor on one scale: each rule contributes its severity, and the model contributes `0.6 · ml_strength`. Ties go to a rule (because it carries evidence), then to the higher severity, then alphabetically. The result does not depend on the order in which rules are listed; the old version did, which biased the composition chart. Unflagged rows get `none`. The explanation joins the evidence of every fired rule with the ML percentile when it counts.

---

## 6. Evaluation (`engine/evaluate.py` → `metrics.json`)

### 6.1 Results at the default threshold (0.41)

Base rate is 4.0 % (2,000 fraud rows in 50,000).

| | Value |
|---|---|
| Precision | **0.973** |
| Recall | **0.951** |
| F1 | 0.962 |
| Accuracy | 0.997 |
| Flagged | 1,955 (TP 1,902 · FP 53 · FN 98 · TN 47,947) |
| Average precision (PR-AUC) | 0.984 |
| ROC-AUC | 0.998 |

Each fraud type is measured in two ways. **Detection** asks whether the sale was flagged at all; catching it for the wrong reason still sends an inspector. **Attribution** asks whether `primary_cause` named the true type, which is what an inspector reading the explanation relies on.

| Type | Detection recall | Cause precision | Cause recall | Cause F1 |
|---|---|---|---|---|
| hoarding | 1.000 | 1.000 | 1.000 | 1.000 |
| night | 1.000 | 1.000 | 1.000 | 1.000 |
| price_inflation | 1.000 | 1.000 | 1.000 | 1.000 |
| card_misuse | 1.000 | 0.990 | 1.000 | 0.995 |
| **velocity** | **0.755** | 0.934 | **0.600** | 0.731 |

Cause confusion (rows = truth, selected columns):

- velocity → velocity 240, ml_anomaly 62, not flagged 98
- legitimate → ml_anomaly 32, velocity 17, card_misuse 4, not flagged 47,947

**All 98 misses are velocity sales.** The velocity rule counts sales in a *trailing* 15-minute window, so the first few sales of each 20-sale burst have too few earlier neighbours to break the limit of 6. The model recovers some of them (62 flagged as `ml_anomaly`). This is a structural blind spot of a backward-looking window; a centred window or a per-burst rollup would close it, at the cost of using information "from the future" relative to each sale. The 17 legitimate sales attributed to velocity are real rushes that happen to cross the limit.

### 6.2 Threshold choice

**Policy:** take the highest precision for which recall is at least 0.95, read off the full (not downsampled) PR curve, then floor the threshold to 0.01. Flooring can only raise recall.

**Why recall-first:** a missed case is grain that keeps leaking every month, while a false flag costs one inspector visit that clears the shop. With a 4 % base rate, false flags are cheap compared with misses.

| Threshold | Precision | Recall | F1 | Flagged | Note |
|---|---|---|---|---|---|
| 0.38 | 0.962 | 0.968 | 0.965 | 2,011 | max-F1 point |
| **0.41** | **0.973** | **0.951** | **0.962** | **1,955** | **chosen** (exact 0.414) |
| 0.50 | 0.985 | 0.945 | 0.964 | 1,918 | old default |
| 0.75 | 0.990 | 0.907 | 0.947 | 1,831 | near what a recall ≥ 0.90 target allows (~0.76) |

Compared with the old 0.5, the chosen threshold catches 13 more frauds for 24 more false flags, about two visits per extra case. A 0.90 recall target would have missed about 90 more frauds (mostly velocity) for +1.8 points of precision. `engine/evaluate.py` warns when `ScoreConfig.flag_threshold` drifts from the tuned value after a change to the data or the weights.

---

## 7. Leakage (`engine/leakage.py`)

The old app reported the summed `Amount` of flagged sales as "leakage". That mixed loss with exposure and overstated it: a correctly priced 5 kg night sale loses nothing by itself. Now the two are separate:

| Column | Formula | Meaning |
|---|---|---|
| `excess_kg` | `max(0, qty − monthly quota)` per sale | grain beyond entitlement |
| `diversion_inr` | `excess_kg × (market − PDS)` | subsidy lost when excess grain is sold on the open market |
| `overcharge_inr` | `max(0, Amount − qty × PDS price)` | taken from the cardholder above the PDS price |
| `leakage_inr` | diversion + overcharge | **the loss figure** |
| `value_under_review_inr` | `Amount` of flagged sales | exposure an inspector examines; **never added to leakage** |

Leakage comes from policy arithmetic alone, never from the risk score, so it doesn't move when the threshold moves. Totals are aggregated per shop, district, month and shop × month.

Demo totals:

| | ₹ |
|---|---|
| Leakage | ₹6,53,904 (diversion ₹6,33,511 + overcharge ₹20,393) |
| Excess grain | 18,644 kg |
| Leakage on flagged sales | ₹6,53,904 (100 %) |
| Value under review | ₹1,28,071 |

Leakage is larger than the value under review because flagged sales are recorded at subsidised prices, while the loss is valued at the market–PDS gap.

**Excess basis.** `"card_month"` is also implemented: it tracks each card's running total per item per month, so excess lands on the sales that crossed the quota. That is the right basis for real data. The demo uses `"sale"` because the generator draws legitimate cards with replacement, and about 84 % of card-month excess would then fall on legitimate-labelled sales, which is an artefact of the generator (see limitations).

---

## 8. Shop-level analytics

### 8.1 Shop risk (`engine/shop_risk.py`)

- **Recency weight** `w = 0.5^(age_days / 7)`, with age measured back from the latest timestamp *in the data*, never `now()`.
- **Risk-weighted flagged volume share**, shrunk toward the network rate with 100 kg (recency-weighted) of prior volume, so a small shop can't reach an extreme score from one sale:
  `shop_risk = (Σ w·kg·risk·flagged + 100 · network_rate) / (Σ w·kg + 100)`
- **Risk index** = shop_risk / network_rate. **Bands:** high ≥ 1.5×, elevated ≥ 1.25×, else low. Relative bands keep their meaning whatever the overall fraud level.
- **Breakdown:** the `contrib_<cause>` columns plus `contrib_prior` sum exactly to `shop_risk`.
- Demo: network rate 0.079; 4 high, 7 elevated and 39 low shops. Spearman correlation with the true labelled fraud volume share is 0.98. That is a check that the aggregation works, not a claim about real shops.

### 8.2 Peer comparison (`engine/peers.py`)

Each shop is compared with the other shops in its district on volume (kg), night share, unit-price ratio (`ΣAmount / Σ(qty × PDS)`) and unique beneficiaries. The z-score is **leave-one-out**: the shop is excluded from its own peer mean and SD. With an ordinary z-score in a district of n = 5, one extreme shop could never exceed (n−1)/√n ≈ 1.8. A z-score needs at least 3 peers and a non-zero spread; |z| ≥ 2 counts as an outlier and gets an evidence sentence. Peer scores are **context only** and don't feed into risk, because a busy shop isn't suspicious by itself.

### 8.3 Trends (`engine/trends.py`)

Daily series and 7-day weeks counted back from the end of the data; the oldest, partial week is never compared. The weekly measure is `Σ kg·risk·flagged / Σ kg`, shrunk toward that week's network rate (100 kg prior). A shop is **rising** when all four of these hold: an increase of at least 3 share points, at least 1.5× the previous week, above the network rate this week, and at least 3 flagged sales this week. Demo: 13 of 50 shops are rising. The labelled fraud share also rose in all 13 (Spearman of the change vs. the true change = 0.99).

### 8.4 Inspection queue (`engine/inspection.py`)

`expected_recovery = Σ over flagged sales (leakage_inr × risk) = flagged leakage × confidence`

Only leakage on *flagged* sales counts, because an inspector can only act on what the system can show them. The ranking is money × evidence strength, with ties broken by shop risk and then ShopID. Shop risk, trends and peers appear in the reasons but don't change the order. Recovery splits exactly by cause ("₹8,400 hoarding, ₹1,200 price inflation"). Demo: total expected recovery is ₹6,53,904, and the top 10 shops (20 % of shops) hold 37 % of the labelled fraud leakage.

---

## Known limitations

1. **Synthetic data, synthetic labels.** The generator, the rules and the evaluation were written by the same team. Each fraud profile has one clean signature that the matching rule was designed to catch, so the 1.000 scores for hoarding, night, price inflation and card misuse are close to true by construction. Real fraud mixes signatures, imitates normal behaviour and drifts over time. Before any accuracy claim, the engine needs evaluating against audited real cases.
2. **Label leakage risks.**
   - The Isolation Forest is **trained and evaluated on the same 50k rows**, which include the frauds. That is normal for unsupervised anomaly scoring, but the ML numbers are in-sample. A held-out generation (another seed) or a time split is needed for an honest ML-only estimate.
   - **Rule limits and the flag threshold were chosen while looking at this data** (the threshold is tuned on it directly). Reported precision and recall are therefore optimistic: they are training-set numbers. The threshold should be re-checked on a held-out seed.
   - Features never read `fraud_type`, and the model never sees IDs, coordinates or amounts. The only data-dependent feature is `unit_price_dev`, which uses a median over the scored dataset.
3. **Leakage comes from two fraud types only.** Velocity, night and card-misuse sales are generated at normal quantities and PDS prices, so their computed leakage is ₹0, even though ghost sales or proxy use are a full loss in reality. The leakage figure is a **lower bound**. Valuing them would need an assumption (for example, "a ghost sale diverts its whole quantity") that we haven't made.
4. **Policy values are assumed.** PDS prices, market prices and quotas are plausible placeholders, not official figures. Every rupee figure scales with the market–PDS gap.
5. **Per-sale excess basis.** The demo counts excess per sale because the generator's random card draws make card-month totals unrealistic. Real data should use `card_month`.
6. **Velocity blind spot.** With a trailing window, the first sales of a burst can't be flagged by the rule (§6.1).
7. **Confidence is not a probability.** `risk` is a blended score; "confidence" in the queue is a leakage-weighted mean of it, not calibrated. On the demo it is about 1.0 for every shop, because only full-severity hoards and overcharges carry leakage.
8. **One month, one city, 50 shops.** Trends cover four full weeks, and districts have 5–9 shops. Peer z-scores and week-over-week changes are noisy at this scale, which is why both use shrinkage and minimum counts.

---

## Reproducing

```bash
python -m engine.generate     # data/demo/transactions.parquet
python -m engine.model        # models/isolation_forest.joblib
python -m engine.evaluate     # data/demo/metrics.json + threshold check
python -m engine.leakage      # leakage totals
python -m engine.shop_risk    # shop scores and bands
python -m engine.peers        # peer z-scores
python -m engine.trends       # weekly series and rising shops
python -m engine.inspection   # inspection queue
```
