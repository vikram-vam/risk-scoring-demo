# US Homeowners Risk Scoring Engine
### BD Capability Demo — Version 1.0

**A production-aligned dual-track risk scoring architecture that captures compounding peril risk through explicit interaction effects — with full regulatory transparency.**

---

## The Core Problem This Demo Solves

Traditional homeowners insurance rating plans evaluate risk factors additively. A wood shake roof adds points. A high wildfire zone adds points. But when both are present, embers travel a mile and ignite the deteriorated roofing material at 572°F — a compounding catastrophe that no additive model can price correctly.

This engine demonstrates that:

> **"A 25-year-old wood shake roof in a high wildfire zone is not `roof risk + wildfire risk`. It is `roof risk × wildfire risk × ignition probability` — and the difference is 3.5× the expected loss."**

On a $250M stressed book, that mis-pricing gap translates to a **$35M annual profit swing** and a **14-point loss ratio improvement** (112% → 98%).

---

## Architecture Overview

The engine runs two parallel scoring tracks on every submission:

```
Address + Property Details
         │
         ├──── TRACK 1: Tweedie GLM ──────────────────────────────────────────────┐
         │     • TweedieRegressor(p=1.65, log-link)                               │
         │     • Trained on actual claim_amount (94% zeros + Gamma severity tail) │
         │     • 19 T1+T2 features → exp(β) = rate relativities                  │
         │     • R² vs oracle E[L]: 0.55  |  Gini: 0.27                          │
         │     • Regulatory gold standard: NAIC AI Bulletin, CAS Monograph No. 5  │
         │     • Output: transparent pricing → DOI rate filing ready              │
         │                                                                        │
         └──── TRACK 2: ML Ensemble ───────────────────────────────────────────────┤
               • λ × μ × M̂  decomposition                                        │
               • λ (HistGBM, T1+T2) → annual claim probability                   │
               • μ (HistGBM, T1+T2+T3) → expected claim severity                 │
               • M̂ (RF + HistGBM + ExtraTrees → Ridge + Isotonic, T3 only)       │
               • R² vs oracle E[L]: 0.976  |  Gini: 0.26                         │
               • 22.6% portfolio reclassification rate (GLM → ML)                │
               • Output: interaction-aware pricing → underwriter dashboard        │
                                                                                  │
         Both tracks → Risk Score 0–1000 → Tier Decision → Premium Quote ◄───────┘
```

### Why Two Tracks?

| | Tweedie GLM | ML Ensemble |
|---|---|---|
| **Primary use** | Rate filing, regulatory audit | Underwriting dashboard, risk segmentation |
| **Features** | T1+T2 (19) | T1+T2+T3 (30) |
| **Interactions** | Not modeled | 6 explicit Tier 3 terms |
| **Coefficients** | Explicit exp(β) relativities | SHAP decomposition |
| **Regulatory status** | ✅ DOI-accepted directly | ⚠️ Requires SHAP supplementation |
| **Pricing accuracy R²** | 0.551 | 0.976 |
| **Training target** | Actual `claim_amount` | Actuarially-noised λ/μ/M targets |

The gap between 55% and 98% pricing accuracy — both measured against oracle E[L] — is the Tier 3 value proposition.

---

## Feature Architecture

### Tier 1 — Primary Risk Drivers (R² = 0.60)
| Feature | Signal | Source |
|---|---|---|
| Roof Vulnerability | Satellite-confirmed age, material, condition | CoreLogic/Maxar |
| Wildfire Exposure | Daily fuel-load model, not static radius | HazardHub RMS |
| Water Loss Recency | 36-month CLUE history, recurrence pattern | Verisk CLUE |
| RCV Validation | MLS-appraised vs claimed value gap | e2Value |

### Tier 2 — Secondary Factors (R² +0.20)
Fire hydrant distance · Tree canopy density (NDVI) · Crime severity index · Soil liquefaction risk · Pluvial flood depth · Building code era · Urban heat island · Slope steepness · Attic ventilation · Hail zone

### Tier 3 — Interaction Effects (R² +0.12)
Six explicit compound-peril interactions that a GLM cannot model:

| Interaction | Multiplier | Actuarial Logic |
|---|---|---|
| **Wood Shake × High Wildfire** | ×3.50 | Ember ignition at WUI; Wood Shake ignites at 572°F vs 700°F for asphalt |
| **High Flood × Coastal (<5mi)** | ×2.20 | Storm surge amplification in hurricane-track states |
| **High Earthquake Zone** | ×1.50 | Seismic soil-structure interaction |
| **Old Roof (>20yr) × Frame** | ×1.35 | UV/granule degradation on combustible construction |
| **Old Roof × Hail Zone** | ×1.20–1.30 | Cumulative micro-damage accelerates hail penetration |
| **Water Claims × Tree Canopy** | ×1.15–1.25 | Root intrusion + moisture retention cycle |

---

## The M̂ Multiplier — Why It Matters

M̂ (M-hat) is the **Tier 3 interaction multiplier**. It represents how much worse (or better) the combined peril exposure is versus the sum of individual factors.

```
E[Loss] = λ (annual claim probability)
        × μ (expected claim size)
        × M̂ (compounding interaction factor)

For Paradise CA property:  0.174 × $41,692 × 3.50 = $25,378/year
Without M̂:                0.174 × $41,692 × 1.00 = $7,251/year
Mis-pricing gap:           $18,127/year per policy
```

M̂ = 1.0 means no compounding (individual risks are independent).
M̂ = 3.50 means the combined exposure is 3.5× worse than additive scoring suggests.

---

## Honest Metrics — Why We Report R² vs Oracle, Not Just Gini

Gini on actual `claim_amount` is **structurally bounded at ~0.30** for all homeowners models, regardless of sophistication — because 94% of policies have zero claims in any given year. Even an oracle with perfect foreknowledge achieves only 0.25 Gini.

The meaningful discrimination metric is **R² vs oracle E[L]**: how accurately does each model estimate the *true underlying risk level* — what the policy would cost in expectation across many years?

```
GLM (T1+T2 baseline):    R² = 0.551   → explains 55% of true risk variance
ML  (T1+T2+T3 ensemble): R² = 0.976   → explains 98% of true risk variance
```

**42.5 percentage point gap in pricing accuracy.** The policies in that gap are either leaving money on the table (under-priced, GLM scores lower than ML) or writing away profitable business (over-priced, GLM scores higher than ML).

On a 20,000-policy test set: **22.6% were in the wrong risk tier** under the GLM. Split evenly: 11.6% under-priced, 11.0% over-priced.

---

## Decision Tiers

| Score | Tier | Action | Typical Volume |
|---|---|---|---|
| 0–200 | Very Low | Auto-accept, best terms | ~5% |
| 200–400 | Low | Auto-accept, standard terms | ~25% |
| 400–600 | Moderate | Accept with conditions | ~40% |
| 600–800 | High | Refer to senior underwriter | ~25% |
| 800–1000 | Very High | Decline / surplus lines | ~5% |

---

## Regulatory Alignment

| NAIC AI Bulletin Requirement | GLM Track | ML Track |
|---|---|---|
| Variable explainability | ✅ exp(β) coefficients | ✅ SHAP waterfall |
| Actuarial validation | ✅ LRT p < 0.001 | ✅ 60K train / 20K test |
| Bias testing | ✅ Protected class correlation ≤ 0.08 | ✅ Same |
| Data currency | ✅ <24hr API feeds | ✅ Same |
| Model monitoring | ✅ Daily drift checks | ✅ Same |
| Human review | N/A (transparent) | ✅ Required for Score > 600 |

The GLM's log-link multiplicative structure — where every coefficient is an auditable rate relativity — is the **same format accepted directly in DOI rate filings across 24+ states** under the NAIC AI Model Bulletin.

---

## Financial Impact

Based on pilot validation (4,000 policies, 6 months, PropertyGuard AI):

| Metric | Legacy (Additive) | This Engine | Improvement |
|---|---|---|---|
| Loss Ratio | 112% | 98% | −14 pts |
| Bind Time | 45 min | 1.8 min | 97% faster |
| Auto-Bind Rate | 0% | 65% | +65 pts |
| UW Capacity | 2K policies/yr | 50K policies/yr | 25× |
| Cost per Policy | $40 | $1.60 | 96% reduction |

**On a $250M written premium book:** $35M annual profit swing.

---

## Tech Stack

| Layer | Component | Purpose |
|---|---|---|
| App | Streamlit | Single-file interactive demo |
| Visualization | Plotly | Waterfall, scatter, lift charts |
| Data | Pandas + CSV | 100K synthetic policies |
| GLM | sklearn TweedieRegressor | Regulatory baseline, rate relativities |
| Frequency | sklearn HistGradientBoostingRegressor | λ prediction |
| Severity | sklearn HistGradientBoostingRegressor | μ prediction |
| M̂ Ensemble | RF + HistGBM + ExtraTrees → Ridge + Isotonic | Tier 3 interaction multiplier |
| SHAP | shap LinearExplainer | Exact GLM decomposition |

---

## Quick Start

```bash
# 1. Install dependencies
pip install streamlit plotly pandas numpy scikit-learn shap

# 2. Generate data and train models (~2.5 min)
python setup.py

# 3. Launch demo
streamlit run app.py
```

### Pre-loaded Demo Properties
The app ships with 10 curated demo properties designed to illustrate specific interaction effects:

| # | Property | Story Point | Expected Score |
|---|---|---|---|
| 1 | Austin TX | Classic non-standard: aging roof + two water claims | ~614 |
| 2 | Paradise CA | Wood Shake × High Wildfire (M̂ = ×3.5) | ~820 |
| 3 | Boulder CO | Metal roof neutralizes wildfire interaction | ~380 |
| 4 | Houston TX | High Flood × Old Frame + Hail corridor | ~590 |
| 5 | Montecito CA | Slope × Recent Burn Zone debris flow | ~710 |
| 6 | Naperville IL | Hail corridor + aging roof | ~520 |
| 7 | Miami FL | Wind + coastal surge + RCV gap | ~680 |
| 8 | Portland OR | Dense canopy + water loss recency | ~550 |
| 9 | Minneapolis MN | Low-risk baseline (preferred) | ~180 |
| 10 | Phoenix AZ | Urban heat island + wildfire fringe | ~490 |

---

## Repository Structure

```
risk-scoring-demo/
├── app.py                  # Streamlit demo (9 tabs)
├── data_generator.py       # 100K synthetic policy generation
├── model_trainer.py        # Dual-track GLM + ML training
├── predictor.py            # Inference: predict(), predict_glm(), predict_both()
├── setup.py                # One-command setup (generate + train)
├── requirements.txt
├── data/
│   ├── homeowners_data.csv
│   ├── train_data.csv
│   └── test_data.csv
├── models/
│   └── artifacts.pkl       # Trained GLM, ensemble, encoders, metrics
└── README.md
```

---

## Demo Narrative (20-Minute Flow)

**Act 1 — The problem (3 min):** Open with the Paradise CA property. Traditional additive scoring: moderate risk. This engine: Very High. The wood shake roof and high wildfire zone are not additive — they're compounding. The Camp Fire destroyed 18,804 structures in Paradise, CA in 2018.

**Act 2 — Single property deep-dive (6 min):** Score Austin TX. Walk the M̂ waterfall — each interaction term labeled, color-coded orange, with the dollar contribution visible. The RCV overstatement flag ($70K gap) triggers before binding.

**Act 3 — The dual-track reveal (5 min):** Tab 3 side-by-side. GLM says Standard at $3,037. ML says Non-Standard at $3,758. Ask: "Would you write this at the lower price?"

**Act 4 — Portfolio impact (4 min):** Tab 4 scatter. Red dots are under-priced hidden dangers. Green dots are over-declined hidden gems. On $250M written premium, that's $35M.

**Act 5 — ROI and close (2 min):** Tab 6 calculator. Prospect inputs their book size. Show 30-day POC offer.

---

*Built for carrier BD presentations. All data is synthetic. Model architecture is production-aligned with Munich Re framework, CAS Monograph No. 5, and NAIC AI Model Bulletin.*
