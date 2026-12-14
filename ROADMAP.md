# VIGILANT-AI — Rebuild Roadmap

> Goal: turn VIGILANT-AI into a portfolio-grade **data analytics case study** (PDS fraud detection) that holds up when a client asks "how do you know it works?"
> Stack: **Next.js + Tailwind + shadcn/ui** (frontend, Vercel) · **FastAPI + pandas/scikit-learn** (engine, Render). Streamlit is removed.

---

## Agent protocol (csuper / `/next` / `/clear`)

1. `/next` → open this file, take the **first task line without a marker** (top to bottom), do only that task.
2. When it's finished, append ` ::DONE::` to that task line. If it can't be finished, append ` ::BLOCKED:: <one-line reason>` and stop.
3. When every task in a phase ends in `::DONE::`, append ` ::COMPLETED::` to that phase heading.
4. The **last line of output** must be exactly the marker that was written (`::DONE::`, `::BLOCKED:: <reason>` or `::COMPLETED::`) so csuper can detect it.
5. Don't touch other tasks, don't reorder, and don't remove markers. `/clear` between tasks; this file is the only state that carries over.
6. Markers are exact tokens with no inner spaces: `::DONE::` `::COMPLETED::` `::BLOCKED::`.

---

## Viewpoint: what makes this better

The current app *looks* like an analytics product, but the numbers can't be defended. The rebuild's job is **credibility**: one pipeline, honest scoring, measured accuracy, and every flag explained with its evidence. A client should be able to click any red shop and see *why* it's flagged, *how much* money is at stake, and *how often* the model is right. That's what separates analytics work from a dashboard skin.

## Existing flaws (fix list)

1. **Two disconnected pipelines.** `generator.py`/`model.py` (5k rows, Isolation Forest) and `data_manager.py`/`ml_engine.py` (50k rows, rules only) use different schemas. `model.pkl` is never loaded, so the README's "hybrid ML" isn't true.
2. **Fake noise.** A hash-based 0.85–1.15 "variance multiplier" jitters every score. It's arbitrary and can't be audited.
3. **Price inflation uses `Amount`, not ₹/kg.** Large purchases look inflated, so hoarding gets double-counted.
4. **Thresholds are inverted.** `min(p95, 20)` and `min(p98, 3)` lower the bar and create false positives. These should be floors (`max`) or fixed policy limits.
5. **Single violations can't flag.** A 100 kg rice hoard scores about 34 against a cut-off of 50, so it's marked "Normal".
6. **Leakage is overstated.** It sums whole flagged amounts instead of the excess over entitlement × the market–PDS price gap.
7. **"Primary cause" depends on rule order**, which biases the composition chart.
8. **Not reproducible.** Unseeded coordinates, `datetime.now()` dates, and uploads get random lat/lon, so the map moves on every reload.
9. **No evaluation.** Ground-truth labels are dropped, so there's no precision or recall anywhere.
10. **Upload is unsafe.** Missing columns are silently backfilled with 0/UNKNOWN and exceptions return an empty frame. There's also a dead entrypoint (`app/main.py`) and slow row-wise `df.apply`.

## Target architecture

```
engine/  (Python package, no UI imports)
  schema.py      canonical columns + pydantic models
  generate.py    seeded synthetic data with ground-truth fraud_type
  features.py    vectorised features (unit price, velocity, card freq, hour, peer z-scores)
  rules.py       policy rules -> evidence dicts
  model.py       Isolation Forest train/load, calibrated anomaly score
  score.py       blended risk + explanation + leakage
  evaluate.py    precision/recall/PR curve per fraud type
api/  FastAPI: /datasets /score /shops /shops/{id} /metrics /queue /upload /report/{shop}
web/  Next.js app: Overview · Map · Shops · Shop dossier · Model performance · Upload
```

---

## Phase 1 — Engine unification

- [ ] T1.1 Create `engine/` package and `engine/schema.py` with one canonical schema (TransactionID, ShopID, BeneficiaryID, Timestamp, Item, Quantity_kg, Amount, District, Lat, Lon, + optional fraud_type label). Add an entitlement/price table for each item (PDS price, market price, monthly quota). ::DONE::
- [ ] T1.2 Rewrite the generator into `engine/generate.py`: seeded RNG, fixed shop registry from `data/processed/delhi_shop_locations.csv`, fixed date anchor, the 5 fraud profiles labelled in `fraud_type`, 50k rows. Write `data/demo/transactions.parquet`. ::DONE::
- [ ] T1.3 `engine/features.py`: vectorised features (unit price ₹/kg, deviation from item median unit price, shop-hour velocity, card daily count, hour, qty vs quota). No `df.apply`. ::DONE::
- [ ] T1.4 `engine/rules.py`: each rule returns severity 0–1 plus an evidence string (e.g. "62 kg vs 35 kg quota (1.8×)"). Fix inverted thresholds, move price inflation to unit price, remove the variance multiplier. ::DONE::
- [ ] T1.5 `engine/model.py`: train Isolation Forest on the engineered features only, save with a version + feature list, and map the anomaly score to 0–1 via rank/percentile. ::DONE::
- [ ] T1.6 `engine/score.py`: risk = max-severity-weighted rule score blended with ML score (documented weights). Any rule at full severity can flag on its own. Primary cause = the highest contributor, not rule order.
- [ ] T1.7 Delete the Streamlit pipeline (`app.py`, `app/`, `src/*` UI files, `src/model.pkl`); keep useful bits moved into `engine/`. Update `requirements.txt`.

## Phase 2 — Analytics depth

- [ ] T2.1 `engine/evaluate.py`: precision, recall and F1 per fraud type and overall; confusion matrix; PR curve; metrics at several thresholds. Save as `metrics.json`.
- [ ] T2.2 Threshold tuning: pick the default cut-off from the PR curve (state the target, e.g. recall ≥ 0.9 at the best precision) and record why.
- [ ] T2.3 Correct leakage model: excess qty × (market − PDS price) per transaction, aggregated per shop/district/month. Show whole flagged value separately as "value under review".
- [ ] T2.4 Shop-level risk: aggregate transaction risk into a shop score (share of flagged volume, recency-weighted) plus a breakdown by contributor.
- [ ] T2.5 Peer comparison: each shop's z-score against shops in its district for volume, night share, unit price and unique beneficiaries.
- [ ] T2.6 Trends: daily/weekly series per shop and district; flag shops whose risk is rising (week-over-week change).
- [ ] T2.7 Inspection queue: rank shops by expected recovery = leakage × confidence; output the top N with reasons.
- [ ] T2.8 Write `docs/METHODOLOGY.md`: features, rules, weights, model, evaluation results and known limitations (synthetic data, label leakage risks).

## Phase 3 — API (FastAPI)

- [ ] T3.1 Scaffold `api/` with FastAPI, CORS for the web origin, settings via env, and the demo dataset scored once at startup and cached.
- [ ] T3.2 Endpoints: `GET /overview` (KPIs, composition, trend), `GET /shops` (filter/sort/paginate), `GET /shops/{id}` (dossier: scores, evidence, peers, timeline, txns).
- [ ] T3.3 Endpoints: `GET /metrics` (evaluation + threshold curve), `GET /queue`, `GET /map` (shop points with risk, leakage, district).
- [ ] T3.4 Pydantic response models for every endpoint, plus an OpenAPI check that the schema exports cleanly.
- [ ] T3.5 Deploy the API to Render (`render.yaml`), with a health check and README run instructions.

## Phase 4 — Frontend (Next.js + Tailwind + shadcn)

- [ ] T4.1 Scaffold `web/` (Next.js App Router, TypeScript, Tailwind, shadcn/ui), a typed API client generated from OpenAPI, and the layout shell with sidebar nav.
- [ ] T4.2 Overview page: KPI cards (scanned, flagged, flag rate, leakage ₹, value under review), trend chart, composition by primary cause, top-10 inspection queue.
- [ ] T4.3 Map page: MapLibre/deck.gl with shops sized by volume, coloured by shop risk, a district filter, and click-through to the dossier.
- [ ] T4.4 Shops table: server-side sort/filter/search, risk bar, primary cause badge, leakage column, CSV export.
- [ ] T4.5 Shop dossier page: risk breakdown (stacked contributors), evidence list, peer comparison chart, risk timeline, transaction log with flagged rows highlighted.
- [ ] T4.6 Model performance page: per-type precision/recall table, confusion matrix, PR curve, and a threshold slider that recomputes counts live from `/metrics`.
- [ ] T4.7 Polish: loading/empty/error states, responsive layout, dark mode, a consistent number/₹ format, and an accessibility pass.
- [ ] T4.8 Deploy `web/` to Vercel pointed at the Render API.

## Phase 5 — Upload & data quality

- [ ] T5.1 `POST /upload`: validate CSV against the schema; return row-level errors (missing columns, bad timestamps, negative qty, unknown items) instead of silently backfilling.
- [ ] T5.2 Data-quality report: null rates, duplicates, out-of-range values, and unmapped shops (no coordinates shown as "unmapped", never random).
- [ ] T5.3 Upload page in `web/`: drag-drop, validation results, "score this dataset" action, then switch the whole app to the uploaded dataset (session-scoped). Add a template download.

## Phase 6 — Tests & CI

- [ ] T6.1 pytest unit tests for each rule (boundary cases: exactly at quota, night-hour edges, threshold floors).
- [ ] T6.2 Golden-dataset regression: seeded demo → assert metrics stay within tolerance and the top-10 queue is stable.
- [ ] T6.3 API tests with FastAPI TestClient; frontend type-check + lint + build.
- [ ] T6.4 GitHub Actions: Python tests, web build, and a ruff/eslint gate on PRs.

## Phase 7 — Pitch assets

- [ ] T7.1 PDF shop dossier: `GET /report/{shop}` renders an inspector-ready PDF (summary, evidence, timeline, transactions), with a download button on the dossier page.
- [ ] T7.2 Rewrite README.md as a case study: problem → approach → **measured results** (real metrics from T2.1) → screenshots → architecture → limitations. Remove any claim that isn't true.
- [ ] T7.3 Case-study landing page in `web/` (`/case-study`): the story in 4 sections, aimed at a non-technical client.
- [ ] T7.4 60-second demo video walkthrough (overview → queue → dossier → model performance → PDF).
- [ ] T7.5 Final review: run the full flow on the deployed URLs, fix rough edges, and tag `v2.0`.

---

## Decisions & assumptions

**Decided:** Next.js + Tailwind + shadcn frontend; FastAPI on Render; Streamlit removed; PDS fraud framed as a case study; all four analytics upgrades in scope; tests/CI, upload validation, PDF export and pitch assets added; one ROADMAP.md drives the csuper `/next` loop.
**Assumed:** each task fits one session (40 tasks); csuper detects completion from the marker on the final output line; the demo stays synthetic (labelled), so the metrics show the method rather than real-world accuracy, and that is stated openly in the pitch.
**Open:** map library (MapLibre + deck.gl assumed); whether to keep the 3D tilt or use a flat choropleth by district; the client's real data source if this turns into paid work.
