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
web/  Next.js + Corbel shell: Landing · Overview · Queue · Map · Shops · Shop dossier · Model · Upload
```

---

## Design system (Corbel shell × OtherSync colours)

References live in `design/`: `corbel-sales-dashboard.tsx` (the source component; its broken CSV newline escapes are already fixed), `corbel-demo.tsx`, and `othersync-*.png` (stills from the OtherSync template). Read them before any Phase 4 task.

- **One app, Corbel everywhere.** Glass panes, dock, pill tabs, colour KPI tiles and motion vocabulary (EXPO/IN_OUT easings, count-ups, landing stagger). The landing at `/` is a Corbel-styled hero, not a separate site.
- **New `cobalt` palette as the default**, taken from OtherSync: ink/primary `#1A23A0`, accent `#1944F3`, background `#DDDFE5`, with tiles in cobalt tints and a dark variant. Mono, Ocean and Sage stay selectable in Settings. Status colours (up/down/warn) keep their meaning in every palette.
- **Type:** Inter Tight via `next/font`, replacing Urbanist; tabular numbers stay on.
- **Numbers:** replace the `$` helpers with en-IN formatters (`₹1,23,456`, `₹4.2 L`, `₹1.3 Cr`).
- **No fake UI.** Drop all 10 locked "full template" pages and their sketches. The live-now odometer only runs in **Replay mode** (a toggle that replays the 30-day stream); otherwise it shows "Last scored HH:MM". The bell shows real risk alerts. Avatars are **inspectors** assigned to cases, with no "team online" stack.

| Corbel element | VIGILANT-AI meaning |
|---|---|
| 4 KPI tiles | Transactions scanned · Flagged · Leakage ₹ · Precision (from `/metrics`) |
| Sales gauge + note | System integrity score 0–100 (per scope) + one-line verdict |
| Revenue bars + lens + hatched forecast | Monthly leakage ₹ vs the previous period; the current month is hatched as "projected" |
| Visits heatmap | Transactions by weekday × time of day, with the busiest off-hours cell annotated and linked to its transactions |
| Visits donut | Flagged cases by primary cause |
| Overview / Online / In store toggle | All districts / one district (top 3 + More) |
| Orders queue + status tabs | Inspection queue: Flagged → Under review → Inspection scheduled → Confirmed / Cleared |
| Order sheet (stepper, items, activity) | Case sheet: shop dossier summary, evidence list, score breakdown, assignee, notes, activity log |
| Settings | Profile → Inspector profile; Store → Data source & thresholds; Notifications → Alert rules; Team → Inspectors |

Case state (status, assignee, notes, history) is kept in **browser localStorage** under a versioned key, wrapped in try/catch, with a "Reset demo cases" button. Analytics stay server-side in FastAPI.

---

## Phase 1 — Engine unification ::COMPLETED::

- [ ] T1.1 Create `engine/` package and `engine/schema.py` with one canonical schema (TransactionID, ShopID, BeneficiaryID, Timestamp, Item, Quantity_kg, Amount, District, Lat, Lon, + optional fraud_type label). Add an entitlement/price table for each item (PDS price, market price, monthly quota). ::DONE::
- [ ] T1.2 Rewrite the generator into `engine/generate.py`: seeded RNG, fixed shop registry from `data/processed/delhi_shop_locations.csv`, fixed date anchor, the 5 fraud profiles labelled in `fraud_type`, 50k rows. Write `data/demo/transactions.parquet`. ::DONE::
- [ ] T1.3 `engine/features.py`: vectorised features (unit price ₹/kg, deviation from item median unit price, shop-hour velocity, card daily count, hour, qty vs quota). No `df.apply`. ::DONE::
- [ ] T1.4 `engine/rules.py`: each rule returns severity 0–1 plus an evidence string (e.g. "62 kg vs 35 kg quota (1.8×)"). Fix inverted thresholds, move price inflation to unit price, remove the variance multiplier. ::DONE::
- [ ] T1.5 `engine/model.py`: train Isolation Forest on the engineered features only, save with a version + feature list, and map the anomaly score to 0–1 via rank/percentile. ::DONE::
- [ ] T1.6 `engine/score.py`: risk = max-severity-weighted rule score blended with ML score (documented weights). Any rule at full severity can flag on its own. Primary cause = the highest contributor, not rule order. ::DONE::
- [ ] T1.7 Delete the Streamlit pipeline (`app.py`, `app/`, `src/*` UI files, `src/model.pkl`); keep useful bits moved into `engine/`. Update `requirements.txt`. ::DONE::

## Phase 2 — Analytics depth ::COMPLETED::

- [ ] T2.1 `engine/evaluate.py`: precision, recall and F1 per fraud type and overall; confusion matrix; PR curve; metrics at several thresholds. Save as `metrics.json`. ::DONE::
- [ ] T2.2 Threshold tuning: pick the default cut-off from the PR curve (state the target, e.g. recall ≥ 0.9 at the best precision) and record why. ::DONE::
- [ ] T2.3 Correct leakage model: excess qty × (market − PDS price) per transaction, aggregated per shop/district/month. Show whole flagged value separately as "value under review". ::DONE::
- [ ] T2.4 Shop-level risk: aggregate transaction risk into a shop score (share of flagged volume, recency-weighted) plus a breakdown by contributor. ::DONE::
- [ ] T2.5 Peer comparison: each shop's z-score against shops in its district for volume, night share, unit price and unique beneficiaries. ::DONE::
- [ ] T2.6 Trends: daily/weekly series per shop and district; flag shops whose risk is rising (week-over-week change). ::DONE::
- [ ] T2.7 Inspection queue: rank shops by expected recovery = leakage × confidence; output the top N with reasons. ::DONE::
- [ ] T2.8 Write `docs/METHODOLOGY.md`: features, rules, weights, model, evaluation results and known limitations (synthetic data, label leakage risks). ::DONE::

## Phase 3 — API (FastAPI) ::COMPLETED::

- [ ] T3.1 Scaffold `api/` with FastAPI, CORS for the web origin, settings via env, and the demo dataset scored once at startup and cached. ::DONE::
- [ ] T3.2 Endpoints: `GET /overview` (KPIs, composition, trend), `GET /shops` (filter/sort/paginate), `GET /shops/{id}` (dossier: scores, evidence, peers, timeline, txns). ::DONE::
- [ ] T3.3 Endpoints: `GET /metrics` (evaluation + threshold curve), `GET /queue`, `GET /map` (shop points with risk, leakage, district). ::DONE::
- [ ] T3.6 `GET /alerts`: new high-risk shops, week-over-week rising shops and threshold breaches, each with severity, shop, reason and timestamp, ready for the bell. ::DONE::
- [ ] T3.4 Pydantic response models for every endpoint, plus an OpenAPI check that the schema exports cleanly. ::DONE::
- [ ] T3.5 Deploy the API to Render (`render.yaml`), with a health check and README run instructions. ::DONE::

## Phase 4 — Frontend (Next.js + shadcn + Corbel)

- [ ] T4.1 Scaffold `web/`: Next.js App Router, TypeScript, **Tailwind v4** (Corbel relies on `@container`, `max-sm:` and arbitrary variants) and `shadcn init`, so components live in `web/components/ui`. Install `motion` and `lucide-react`. Copy `design/corbel-sales-dashboard.tsx` into `web/components/ui/` and render it at `/dev/corbel` to confirm it builds unchanged.
- [ ] T4.2 Licence check: read Code and Chill's terms for the free Corbel piece. Record what's allowed (commercial use, attribution) in `docs/CREDITS.md`, and add attribution in the footer/README if needed. If reuse for client work isn't allowed, write ::BLOCKED:: with the reason.
- [ ] T4.3 Split Corbel into modules: `components/corbel/{tokens.css, shell/, primitives/ (Count, Delta, Segmented, PillTabs, RiseTitle, Odometer, Land, Sheet, Switch), charts/ (Gauge, BarsLens, Heatmap, Donut, MiniBars, Spark, MiniRing)}`. Move the `STYLE` string into `tokens.css`. Delete the locked pages, sketches, `FULL` copy and seed orders. Charts take data via props, not module constants.
- [ ] T4.4 Theming: add the `cobalt` palette (light + dark) as the default, Inter Tight via `next/font`, and en-IN ₹ formatters in `lib/format.ts`. Re-point Settings → Colour to Cobalt/Mono/Ocean/Sage.
- [ ] T4.5 App shell + nav: pill tabs **Overview · Queue · Map · Shops · Model · Upload** (4 + More under 1440px, phone More sheet). Dock = Settings, Bell, Theme. Typed API client generated from OpenAPI, with loading/empty/error states for every view.
- [ ] T4.6 Overview: KPI tiles, integrity gauge, monthly leakage bars with lens/projection, weekday×time heatmap with the off-hours callout, cause donut, and a district scope switch — all wired to `/overview`.
- [ ] T4.7 Queue: status tabs with counts, district filter, search, a table ranked by expected recovery, and the case sheet (stepper, evidence, breakdown, assignee select, notes, activity). Cases persist in localStorage; add "Reset demo cases".
- [ ] T4.8 Map: MapLibre + deck.gl inside a Corbel pane, shops sized by volume and coloured by shop risk, district filter; clicking a shop opens the same case/dossier sheet.
- [ ] T4.9 Shops table + Shop dossier route (`/shops/[id]`): sortable table with risk bar, cause badge, leakage and CSV export; the dossier shows breakdown, peer comparison, risk timeline and transaction log with flagged rows highlighted.
- [ ] T4.10 Model page: per-type precision/recall tiles, confusion matrix, PR curve, and a threshold slider that recomputes counts live from `/metrics`.
- [ ] T4.11 Bell + Replay: the bell reads `/alerts` (unread state in localStorage). Replay mode toggle in the header drives the odometer and an alerts ticker from the time-ordered stream; it's off by default.
- [ ] T4.12 Landing at `/`: Corbel-styled hero (RiseTitle, cobalt callout, 3 animated KPI tiles from real metrics, "Open the dashboard" and "Read the methodology" CTAs) plus 4 numbered method cards.
- [ ] T4.13 Polish: reduced-motion pass, keyboard/a11y check on tabs, sheet and heatmap, mobile dock layout, and dark mode in every palette.
- [ ] T4.14 Deploy `web/` to Vercel pointed at the Render API.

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
- [ ] T7.3 Case-study page `/case-study` in the Corbel style: problem → approach → measured results → limitations, aimed at a non-technical client, linking from the landing hero.
- [ ] T7.4 60-second demo video walkthrough (overview → queue → dossier → model performance → PDF).
- [ ] T7.5 Final review: run the full flow on the deployed URLs, fix rough edges, and tag `v2.0`.

---

## Decisions & assumptions

**Decided:** Next.js + Tailwind v4 + shadcn frontend built on the Corbel component (one app, Corbel everywhere) with a new OtherSync-derived Cobalt palette as default, Inter Tight, and ₹/en-IN formatting; nav = Overview, Queue, Map, Shops, Model, Upload; inspection cases kept in localStorage (no database); locked template pages dropped; odometer only in Replay mode; bell = real alerts; avatars = inspectors; FastAPI on Render; Streamlit removed; PDS fraud framed as a case study; all four analytics upgrades in scope; tests/CI, upload validation, PDF export and pitch assets added; one ROADMAP.md drives the csuper `/next` loop.
**Assumed:** each task fits one session (47 tasks); csuper detects completion from the marker on the final output line; the demo stays synthetic (labelled), so the metrics show the method rather than real-world accuracy, and that is stated openly in the pitch.
**Open:** Corbel licence terms for client work (T4.2); map library (MapLibre + deck.gl assumed); whether to keep the 3D tilt or use a flat choropleth by district; the client's real data source if this turns into paid work.
