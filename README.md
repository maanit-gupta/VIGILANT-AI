# 🛡️ VIGILANT-AI: Intelligent PDS Fraud Detection & Geospatial Surveillance

[![Python](https://img.shields.io/badge/Python-3.9%20%7C%203.10%20%7C%203.11%20%7C%203.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Isolation%20Forest-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Deck.gl / PyDeck](https://img.shields.io/badge/PyDeck-Geospatial%203D-0075eb?logo=uber&logoColor=white)](https://deckgl.readthedocs.io/)
[![Tailwind CSS](https://img.shields.io/badge/TailwindCSS-Custom%20UI-38B2AC?logo=tailwindcss&logoColor=white)](https://tailwindcss.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

> **VIGILANT-AI** is a next-generation fraud detection, anomaly scoring, and geospatial intelligence platform engineered for India's **Public Distribution System (PDS)**. By combining **hybrid machine learning models** (Isolation Forest) with **granular deterministic heuristic scoring**, VIGILANT-AI detects grain leakage, illegal hoarding, price gouging, off-hours sales, and ration card exploitation in real time across Fair Price Shops (FPS).

---

## 📌 Table of Contents

- [The Problem](#-the-problem)
- [Key Features](#-key-features)
- [Fraud Detection Vectors](#-fraud-detection-vectors)
- [System Architecture](#-system-architecture)
- [Interactive Modules](#-interactive-modules)
  - [1. Executive Dashboard](#1-executive-dashboard)
  - [2. Live Geospatial Intelligence (Delhi NCT)](#2-live-geospatial-intelligence-delhi-nct)
  - [3. Shop Inspector & Evidence Locker](#3-shop-inspector--evidence-locker)
  - [4. Seamless Ingestion & Demo Engine](#4-seamless-ingestion--demo-engine)
- [Project Directory Structure](#-project-directory-structure)
- [Installation & Setup](#-installation--setup)
- [Data Schema](#-data-schema)
- [Retraining & Data Generation](#-retraining--data-generation)
- [Tech Stack](#-tech-stack)
- [Future Roadmap](#-future-roadmap)
- [Contributing](#-contributing)
- [License](#-license)

---

## 🚨 The Problem

India's Public Distribution System is the world's largest food security safety net, distributing subsidized grains (Rice, Wheat, Sugar, Salt, Kerosene) to over 800 million citizens. However, significant fiscal leakage occurs through:
- **Diversion & Leakage:** Subsidized rations diverted to the open market at inflated rates.
- **Ghost Transactions & Rapid Batching:** Dishonest FPS dealers rapidly recording fake sales.
- **Bulk Hoarding:** Single entities skimming bulk quotas meant for multiple underprivileged families.
- **Off-Hours Operation:** Black-market dispensations conducted past operational hours (midnight to dawn).
- **Ration Card Recycling:** Multiple illicit daily swipes against benami or stolen beneficiary cards.

**VIGILANT-AI** automates real-time surveillance, pinpointing high-risk shops and anomalies before financial leakage compounds.

---

## ✨ Key Features

- **Granular 0–100 Continuous Risk Engine:** Weighted multi-factor risk scoring with deterministic variance multipliers for consistent, reproducible audits.
- **Unsupervised Anomaly Detection:** Pre-trained **Isolation Forest** evaluating temporal gaps (`time_diff`), hourly distribution, transaction velocity, and commodity encoding.
- **3D Geospatial Map:** PyDeck-powered interactive map visualizing Fair Price Shops across Delhi NCT with radius sizing by volume and color-coded threat states.
- **Audit-Ready Evidence Locker:** Individual shop deep-dives displaying chronological transaction logs, violation tags, risk timelines, and revenue leakage calculations.
- **Zero-Latency In-Memory Architecture:** Streamlit caching with real-time reactive page routing and dynamic CSV template generation.
- **High-Fidelity Synthetic Simulation Suite:** Realistic generator producing 97% legitimate baseline transactions and 3% multi-pattern surgical fraud injections.

---

## 🧬 Fraud Detection Vectors

The platform evaluates each transaction across 5 distinct risk profiles:

| Vector | Trigger Condition | Severity Calculation | Impact Weight |
| :--- | :--- | :--- | :---: |
| **⚡ High Velocity** | Shop hourly transactions > 95th percentile (or > 20 txns/hr) | Proportional surge multiplier up to 3× threshold | **25 pts** |
| **📈 Price Inflation** | Transaction amount > 1.5× median price for commodity | Deviation ratio against statutory benchmark | **30 pts** |
| **🌾 Bulk Hoarding** | Rice > 45 kg or Salt > 2 kg per single purchase | Ratio of excess volume above quota | **28 pts** |
| **🌙 Off-Hours Sales** | Transactions processed before 07:00 or after 21:00 | Temporal distance from mid-business operating hours | **18 pts** |
| **🪪 Card Misuse** | Single Beneficiary ID swiped > 3× within 24 hours | Excess frequency multiple above daily limit | **22 pts** |

*Transactions scoring **> 50 Risk Score** are automatically flagged as **Fraud** with attached violation evidence tags.*

---

## 🏛️ System Architecture

```mermaid
flowchart TD
    A[Raw PDS Transaction Stream / CSV] --> B[Data Manager Ingestion]
    B --> C{Custom Data or Demo?}
    C -->|Demo Mode| D[Synthetic Generator: 97% Clean + 3% Fraud]
    C -->|Uploaded CSV| E[Schema Validator & Geocoding Mapper]
    
    D --> F[Hybrid ML & Heuristic Engine]
    E --> F
    
    subgraph Engine [Vigilance Core Engine]
        F --> G1[Velocity Anomaly Detector]
        F --> G2[Price Inflation Detector]
        F --> G3[Hoarding Volume Profiler]
        F --> G4[Temporal / Off-Hours Profiler]
        F --> G5[Card Frequency Profiler]
        F --> G6[Isolation Forest Outlier Model]
        
        G1 & G2 & G3 & G4 & G5 & G6 --> H[Normalized 0-100 Risk Scorer]
        H --> I[Status & Violation Tag Assignment]
    end
    
    I --> J[Streamlit Session Cache]
    
    subgraph UI [Analytical Interfaces]
        J --> K[Executive Dashboard: KPIs & Plotly Analytics]
        J --> L[Geospatial Intelligence: 3D PyDeck Map]
        J --> M[Shop Inspector: Evidence Locker & Time-Series]
    end
```

---

## 🖥️ Interactive Modules

### 1. Executive Dashboard
- **Real-Time KPIs:** Total scanned transaction volume, total fraud detected, overall system fraud percentage.
- **Health Progress Bar:** Visual health gauge categorized into *Healthy* (< 2%), *Moderate* (2–5%), and *Critical* (> 5%).
- **Composition Analysis:** Dual Plotly doughnut charts breaking down System Health and primary fraud causes.
- **Interactive Drill-Down:** Filter by specific violations (`Price Inflation`, `Bulk Hoarding`, etc.) to view implicated shops and estimated rupee leakage (`₹`).
- **High Priority Alerts:** Styled table with visual progress indicators for risk scores and detected violation badges.

### 2. Live Geospatial Intelligence (Delhi NCT)
- **Interactive 3D Scatterplot:** Built with PyDeck, centering on Delhi NCT coordinates.
- **Color Coding:** Green markers represent verified/normal shops; glowing red markers highlight high-risk/critical shops.
- **Volumetric Radius:** Shop node radii scale dynamically based on disbursed rupee volume.
- **Hover Tooltips & Drill-Down:** Inspect shop metadata on hover and select any shop to render its daily transaction frequency.

### 3. Shop Inspector & Evidence Locker
- **Strict Data Partitioning:** Mutually exclusive lists ensuring zero cross-contamination between *High Risk Shops* and *Verified Safe Shops*.
- **Evidence Locker:** Categorized violation badges (`🚨 High Velocity`, `🚨 Price Inflation`, `🚨 Bulk Hoarding (Rice)`).
- **Shop Metrics:** Aggregated transaction count, total physical volume disbursed (kg), and financial amount (₹).
- **Time-Series Activity Series:** Plotly chart displaying chronological risk scores across all shop transactions.
- **Audit Logs:** Expandable raw transaction logs with individual transaction IDs and timestamps.

### 4. Seamless Ingestion & Demo Engine
- **One-Click Demo:** Loads pre-configured 50,000-transaction simulation for instant evaluation.
- **Custom CSV Upload:** Upload arbitrary PDS datasets with automated coordinate assignment and missing-column backfilling.
- **Template Downloader:** Download standard CSV schema directly from the sidebar.

---

## 📂 Project Directory Structure

```plaintext
VIGILANT-AI/
├── app.py                     # Primary Streamlit web application & routing
├── requirements.txt           # Python package dependencies
├── .gitignore                 # Version control exclusions
├── app/
│   └── main.py                # Standalone application entrypoint
├── data/
│   ├── raw/
│   │   └── transactions.csv   # Raw PDS transaction records
│   └── processed/
│       ├── delhi_shop_locations.csv   # Geocoded Delhi FPS coordinates & districts
│       ├── scored_transactions.csv    # Scored transactions with anomaly tags
│       └── valid_shop_locations.csv   # Validated shop location references
└── src/
    ├── __init__.py            # Package initializer
    ├── components.py          # Tailwind styling injection, navbar, and metric cards
    ├── dashboard.py           # Executive analytics dashboard & Plotly charts
    ├── data_manager.py        # Ingestion, validation, caching & synthetic data logic
    ├── gen_locations.py       # Shapely polygon-based Delhi coordinates generator
    ├── generator.py           # Synthetic PDS transaction & fraud injection generator
    ├── hero_anim.json         # Lottie vector animation for hero section
    ├── inspector.py           # Shop Vigilance Portal & Evidence Locker
    ├── landing_page.py        # Landing page with Lottie animation & upload cards
    ├── map_view.py            # PyDeck 3D geospatial mapping view
    ├── ml_engine.py           # Granular 5-vector risk scoring engine
    ├── model.pkl              # Serialized Isolation Forest model
    └── model.py               # Isolation Forest model training & scoring pipeline
```

---

## 🚀 Installation & Setup

### Prerequisites
- **Python 3.9+** (Tested on Python 3.9, 3.10, 3.11, 3.12, 3.14)
- **pip** and **git**

### 1. Clone the Repository
```bash
git clone https://github.com/maanit-gupta/VIGILANT-AI.git
cd VIGILANT-AI
```

### 2. Set Up a Virtual Environment (Recommended)
```bash
# macOS / Linux
python3 -m venv venv
source venv/bin/activate

# Windows (Command Prompt)
python -m venv venv
venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Run the API locally
Python 3.11 is the tested version (it's what Render runs).
```bash
python -m engine.model                 # optional: pre-train models/isolation_forest.joblib (otherwise trained on first start)
uvicorn api.main:app --reload          # http://localhost:8000/docs
curl localhost:8000/health             # {"status":"ok","version":"2.0.0"}
```
The seeded demo dataset (`data/demo/transactions.parquet`) is scored once at startup and cached in memory (about 10–20 s).
Settings come from `VIGILANT_*` environment variables or a `.env` file. See `api/settings.py`:

| Variable | Default | Meaning |
| :--- | :--- | :--- |
| `VIGILANT_CORS_ORIGINS` | `http://localhost:3000` | Comma-separated web origins allowed by CORS |
| `VIGILANT_CORS_ORIGIN_REGEX` | unset | Optional regex, e.g. `https://.*\.vercel\.app` for preview deploys |
| `VIGILANT_DATASET_PATH` | `data/demo/transactions.parquet` | Dataset scored at startup |
| `VIGILANT_MODEL_PATH` | `models/isolation_forest.joblib` | Isolation Forest artifact (trained if missing) |
| `VIGILANT_QUEUE_TOP_N` | `20` | Shops kept in the inspection queue |

Check the API contract with `python -m api.check_openapi` (add `--write docs/openapi.json` to export it).

### 5. Deploy the API to Render
`render.yaml` is a Render Blueprint: Python 3.11, a build step that installs dependencies and pre-trains the model, `uvicorn` bound to `$PORT`, and a `/health` health check.
1. In the Render dashboard choose **New → Blueprint** and select this repository. Render creates the `vigilant-ai-api` web service.
2. Set `VIGILANT_CORS_ORIGINS` to the web app's URL (and optionally `VIGILANT_CORS_ORIGIN_REGEX` for Vercel previews).
3. When the deploy is live, `https://<service>.onrender.com/health` (live demo: https://vigilant-ai-api-fgji.onrender.com/docs) returns `{"status":"ok"}`. The free plan sleeps when idle, so the first request after a sleep re-scores the demo dataset and takes a little longer.

---

## 📊 Data Schema

When uploading custom transaction logs, provide a CSV matching the following schema (or use the **Download CSV Template** button inside the app):

| Column Name | Data Type | Description | Example |
| :--- | :--- | :--- | :--- |
| `TransactionID` | `String` | Unique transaction identifier | `TXN_0012485` |
| `Timestamp` | `Datetime` | ISO / Standard timestamp of transaction | `2024-05-15 14:32:00` |
| `CustomerID` | `String` | Ration card / Beneficiary ID | `RATION_CARD_0412` |
| `ShopID` | `String` | Fair Price Shop ID | `SHOP_042` |
| `Item_Type` | `String` | Subsidized commodity (`Rice`, `Wheat`, `Sugar`, `Salt`) | `Rice` |
| `Quantity_kg` | `Float` | Disbursed quantity in kilograms | `25.0` |
| `Amount` | `Float` | Amount charged in INR (`₹`) | `75.0` |
| `Lat` *(Optional)* | `Float` | Latitude coordinate of shop | `28.6139` |
| `Lon` *(Optional)* | `Float` | Longitude coordinate of shop | `77.2090` |

*If `Lat`/`Lon` are omitted, VIGILANT-AI will automatically map coordinates to known shop locations or assign valid coordinates within the Delhi NCT boundary.*

---

## 🛠️ Retraining & Data Generation

### Generate Fresh Synthetic Data
To generate a new baseline batch of 5,000 transactions with injected fraud vectors:
```bash
python3 src/generator.py
```

### Retrain the Isolation Forest Model
To retrain the Isolation Forest model on the latest transaction data and output updated decision scores:
```bash
python3 src/model.py
```

### Regenerate Geospatial Shop Coordinates
To generate shop coordinates bounded within administrative Delhi district polygons:
```bash
python3 src/gen_locations.py
```

---

## 🧰 Tech Stack

- **Framework & UI:** [Streamlit](https://streamlit.io/), [Tailwind CSS](https://tailwindcss.com/)
- **Machine Learning & Stats:** [Scikit-Learn](https://scikit-learn.org/) (Isolation Forest), [NumPy](https://numpy.org/), [Pandas](https://pandas.pydata.org/)
- **Geospatial & Spatial Geometry:** [PyDeck](https://deckgl.readthedocs.io/), [Shapely](https://shapely.readthedocs.io/)
- **Visual Analytics:** [Plotly Express & Graph Objects](https://plotly.com/python/)
- **Animations:** [LottieFiles](https://lottiefiles.com/) via `streamlit.components.v1`

---

## 🔮 Future Roadmap

- [ ] **Aadhaar e-KYC & Biometric Telemetry:** Correlate biometric failure rates with ghost transactions.
- [ ] **e-PoS Hardware Integration:** Direct MQTT/Kafka streaming from electronic Point-of-Sale (e-PoS) devices and electronic weighing scales.
- [ ] **Automated Vigilance Notice Generator:** Auto-draft formal inspection notices and license suspension memos for high-risk Fair Price Shops.
- [ ] **Multi-State Geo-Boundary Expansion:** Support for all Indian states and Union Territories with district and taluk-level shapefiles.
- [ ] **Graph Neural Networks (GNN):** Detect inter-shop collusion syndicates and illegal bulk grain redistribution networks.

---

## 🤝 Contributing

Contributions are welcome! Please follow these steps:

1. **Fork the Repository**
2. **Create a Feature Branch:**
   ```bash
   git checkout -b feature/AmazingFeature
   ```
3. **Commit your Changes:**
   ```bash
   git commit -m "Add AmazingFeature"
   ```
4. **Push to the Branch:**
   ```bash
   git push origin feature/AmazingFeature
   ```
5. **Open a Pull Request**

---

## 📄 License

Distributed under the **MIT License**. See `LICENSE` for more information.

---

<p align="center">
  Built with ❤️ for transparent, equitable, and fraud-free public food distribution.
</p>
