"""
predictor.py  v6
================
Single-pipeline architecture: E[L] = λ × μ × M̂

The M̂ multiplier IS the Tier 3 value proposition.
It sits on top of the baseline λ × μ estimate and captures
compounding interactions that additive models miss.

predict_baseline()  → λ × μ × 1.0  (no interaction multiplier — the counterfactual)
predict()           → λ × μ × M̂    (full pipeline — the actual score)
predict_both()      → (baseline, full) for side-by-side M̂ impact demo
predict_whatif()    → what-if on full pipeline
batch_predict()     → batch inference: el_baseline, el_full, m_hat_pred, score_baseline, score_full
get_glm_relativities() → Tweedie GLM exp(β) rate relativities for regulatory display
get_shap_values()   → SHAP decomposition per model component
"""

import pickle, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
_arts = None

DEFAULT_PRICING_CFG = dict(
    target_lr    = 0.65,
    expense_load = 0.18,
    score_wf     = 0.45,
    score_ws     = 0.55,
    lam_cap      = 0.15,
    sev_cap      = 600_000,
    m_overrides  = dict(
        wood_wf_high = 3.50,
        wood_wf_mod  = 2.10,
        flood_coast  = 2.20,
        nonwood_wf   = 1.80,
        eq_high      = 1.50,
        old_frame    = 1.35,
    ),
)


def load_arts():
    global _arts
    if _arts is None:
        with open("models/artifacts.pkl", "rb") as f:
            _arts = pickle.load(f)
    return _arts


def validate_inputs(d: dict) -> list:
    out = []
    hv  = d.get("home_value", 0)
    ca  = d.get("coverage_amount", 0)
    yb  = d.get("year_built", 2000)
    ded = d.get("deductible", 1000)
    pc  = d.get("protection_class", 5)
    if ca < hv * 0.70:
        out.append(f"⚠️ Coverage (${ca:,.0f}) is below 70% of home value — underinsurance risk")
    if ca > hv * 1.30:
        out.append(f"⚠️ Coverage (${ca:,.0f}) exceeds 130% of home value — over-insurance / moral hazard signal")
    if yb > 2024:
        out.append("⚠️ Year built is in the future")
    if yb < 1900:
        out.append("⚠️ Year built before 1900 — unusual for active policy")
    if ded > hv * 0.06:
        out.append(f"⚠️ Deductible (${ded:,}) exceeds 6% of home value — high self-retention")
    if pc == 10 and d.get("dist_to_fire_station_mi", 3) < 1:
        out.append("⚠️ PC=10 but fire station distance < 1mi — data inconsistency")
    return out


def _encode_row(d: dict) -> pd.DataFrame:
    arts     = load_arts()
    enc      = arts["encoders"]
    cat_cols = arts["cat_cols"]
    row      = pd.DataFrame([d])
    for col in cat_cols:
        if col not in row.columns:
            continue
        le  = enc[col]
        val = str(row[col].iloc[0])
        if val not in le.classes_:
            val = le.classes_[0]
        row[col] = le.transform([val])
    return row


def _risk_band(score):
    if score < 200: return "Very Low",  "#059669"
    if score < 400: return "Low",       "#16A34A"
    if score < 600: return "Moderate",  "#CA8A04"
    if score < 800: return "High",      "#DC6803"
    return               "Very High",   "#DC2626"


def _uw_action(band):
    return {
        "Very Low":  ("✅ Accept — Best Terms",             "#059669"),
        "Low":       ("✅ Accept — Standard Terms",         "#16A34A"),
        "Moderate":  ("🔶 Accept with Conditions",         "#CA8A04"),
        "High":      ("🔴 Refer to Senior Underwriter",    "#DC6803"),
        "Very High": ("🚫 Decline / Surplus Lines Market", "#DC2626"),
    }[band]


def _get_interactions(inp: dict, m_overrides: dict = None) -> list:
    """Return list of (label, multiplier, color) for active Tier 3 interactions."""
    if m_overrides is None:
        m_overrides = DEFAULT_PRICING_CFG["m_overrides"]

    out   = []
    wood  = inp.get("roof_material") == "Wood Shake"
    wf    = inp.get("wildfire_zone", "Low")
    fl    = inp.get("flood_zone", "Low")
    eq    = inp.get("earthquake_zone", "Low")
    coast = inp.get("dist_to_coast_mi", 99) < 5
    old_r = inp.get("roof_age_yr", 0) > 20
    frame = inp.get("construction_type") == "Frame"
    hail  = inp.get("hail_zone", "Low")
    can   = inp.get("tree_canopy_ndvi", "Low")
    prior = inp.get("prior_claims_3yr", 0)

    if   wood and wf == "High":
        out.append(("Wood Shake × High Wildfire",      m_overrides["wood_wf_high"], "#DC2626"))
    elif wood and wf == "Moderate":
        out.append(("Wood Shake × Mod Wildfire",       m_overrides["wood_wf_mod"],  "#DC6803"))
    elif wf == "High":
        out.append(("Non-Wood × High Wildfire",        m_overrides["nonwood_wf"],   "#DC6803"))
    elif wood:
        out.append(("Wood Shake (base fire exposure)", 1.40,                        "#CA8A04"))

    if   fl == "High" and coast:
        out.append(("High Flood × Coastal Surge <5mi", m_overrides["flood_coast"],  "#DC2626"))
    elif fl == "High":
        out.append(("High Flood Zone",                 1.60,                        "#DC6803"))
    elif fl == "Moderate":
        out.append(("Moderate Flood Zone",             1.20,                        "#CA8A04"))

    if   eq == "High":
        out.append(("High Earthquake Zone",            m_overrides["eq_high"],      "#DC6803"))
    elif eq == "Moderate":
        out.append(("Moderate Earthquake Zone",        1.15,                        "#CA8A04"))

    if   old_r and frame:
        out.append(("Old Roof (>20yr) × Frame",        m_overrides["old_frame"],    "#DC6803"))
    elif old_r:
        out.append(("Aged Roof > 20 years",            1.15,                        "#CA8A04"))

    if   old_r and hail == "High":
        out.append(("Old Roof × High Hail Zone",       1.30,                        "#DC6803"))
    elif old_r and hail == "Moderate":
        out.append(("Old Roof × Mod Hail Zone",        1.20,                        "#DC6803"))

    if   prior >= 2 and can == "High":
        out.append(("Water Claims × High Tree Canopy", 1.25,                        "#DC6803"))
    elif prior >= 2 and can == "Moderate":
        out.append(("Water Claims × Mod Canopy",       1.15,                        "#CA8A04"))

    return out


def _el_to_score(el, arts):
    el_min = arts["el_min"]
    el_max = arts["el_max"]
    return float(np.clip(
        50 + 900 * (np.log1p(el) - np.log1p(el_min)) /
                   (np.log1p(el_max) - np.log1p(el_min)),
        50, 950
    ))


def _freq_sev(inp: dict, cfg: dict, arts) -> tuple:
    """Shared λ and μ computation used by both baseline and full pipeline."""
    row      = _encode_row(inp)
    Xf       = row[arts["t12"]].values
    lam_pred = float(np.clip(arts["freq_model"].predict(Xf)[0], 0.005, cfg["lam_cap"]))
    Xs       = row[arts["sev_feats"]].values
    mu_pred  = float(np.clip(arts["sev_model"].predict(Xs)[0], 1_000, 500_000))
    return lam_pred, mu_pred, row


# ──────────────────────────────────────────────────────────────────────────────
# BASELINE  λ × μ × 1.0  (no M̂ — the additive counterfactual)
# ──────────────────────────────────────────────────────────────────────────────
def predict_baseline(inp: dict, pricing_cfg: dict = None) -> dict:
    """
    Baseline score: λ × μ with M̂ forced to 1.0.
    This is what traditional additive models produce — no interaction multiplier.
    Used as the left panel in the M̂ Impact comparison tab.
    """
    cfg  = pricing_cfg if pricing_cfg is not None else DEFAULT_PRICING_CFG
    arts = load_arts()
    lam_pred, mu_pred, _ = _freq_sev(inp, cfg, arts)

    el      = lam_pred * mu_pred          # M̂ = 1.0
    score   = _el_to_score(el, arts)
    premium = el / cfg["target_lr"] * (1 + cfg["expense_load"])
    band, color   = _risk_band(score)
    action, acol  = _uw_action(band)

    return dict(
        lambda_pred   = round(lam_pred, 5),
        mu_pred       = round(mu_pred, 2),
        m_hat         = 1.0,
        expected_loss = round(el, 2),
        risk_score_a1 = round(score, 1),
        premium       = round(premium, 2),
        pure_premium  = round(el / cfg["target_lr"], 2),
        risk_band     = band,
        risk_color    = color,
        uw_action     = action,
        uw_color      = acol,
        interactions  = [],
        warnings      = validate_inputs(inp),
    )


# Backward-compat alias — kept so any existing call to predict_glm() still works
def predict_glm(inp: dict, pricing_cfg: dict = None) -> dict:
    return predict_baseline(inp, pricing_cfg)


# ──────────────────────────────────────────────────────────────────────────────
# FULL PIPELINE  λ × μ × M̂  (Tier 3 interactions applied)
# ──────────────────────────────────────────────────────────────────────────────
def predict(inp: dict, pricing_cfg: dict = None) -> dict:
    """
    Full pipeline: λ × μ × M̂ → E[L] → risk score → premium.
    M̂ captures the compounding interaction effects that the baseline misses.
    """
    cfg  = pricing_cfg if pricing_cfg is not None else DEFAULT_PRICING_CFG
    arts = load_arts()
    lam_pred, mu_pred, row = _freq_sev(inp, cfg, arts)

    # M̂ stacked ensemble (Tier 3 features only)
    Xm      = row[arts["t3"]].values
    meta_in = np.column_stack([
        arts["rf_m"].predict(Xm),
        arts["xgb_m"].predict(Xm),
        arts["lgb_m"].predict(Xm),
    ])
    m_hat = float(np.clip(
        arts["iso_meta"].predict([arts["ridge_meta"].predict(meta_in)[0]])[0], 1.0, 4.0
    ))

    el      = lam_pred * mu_pred * m_hat
    score   = _el_to_score(el, arts)
    premium = el / cfg["target_lr"] * (1 + cfg["expense_load"])

    # Score A2 (frequency + severity composite — displayed in Tab 1)
    lc = cfg["lam_cap"]; sc = cfg["sev_cap"]
    wf = cfg["score_wf"]; ws = cfg["score_ws"]
    f_score  = min(500.0, lam_pred / lc * 500)
    s_score  = min(500.0, (mu_pred * m_hat) / sc * 500)
    score_a2 = float(np.clip(
        (wf * (f_score + 1)**0.8 + ws * (s_score + 1)**0.8)**(1/0.8) - 1, 0, 1000))

    band,  color  = _risk_band(score)
    action, acol  = _uw_action(band)
    interactions  = _get_interactions(inp, cfg.get("m_overrides"))
    pct_from_t3   = (m_hat - 1.0) / m_hat * 100

    return dict(
        lambda_pred    = round(lam_pred, 5),
        mu_pred        = round(mu_pred, 2),
        m_hat          = round(m_hat, 3),
        expected_loss  = round(el, 2),
        risk_score_a1  = round(score, 1),
        risk_score_a2  = round(score_a2, 1),
        f_score        = round(f_score, 1),
        s_score        = round(s_score, 1),
        premium        = round(premium, 2),
        pure_premium   = round(el / cfg["target_lr"], 2),
        pct_from_tier3 = round(pct_from_t3, 1),
        risk_band      = band,
        risk_color     = color,
        uw_action      = action,
        uw_color       = acol,
        interactions   = interactions,
        warnings       = validate_inputs(inp),
    )


def predict_both(inp: dict, pricing_cfg: dict = None) -> tuple:
    """
    Return (baseline_result, full_result).
    baseline = λ × μ × 1.0  (no M̂, additive counterfactual)
    full     = λ × μ × M̂   (Tier 3 interactions applied)
    The delta between the two IS the M̂ value proposition.
    """
    return predict_baseline(inp, pricing_cfg), predict(inp, pricing_cfg)


def predict_whatif(base_inp: dict, changes: dict, pricing_cfg: dict = None) -> dict:
    return predict({**base_inp, **changes}, pricing_cfg=pricing_cfg)


def compute_tier2_only_score(inp: dict, pricing_cfg: dict = None) -> dict:
    """Alias for predict_baseline() — M̂ forced to 1.0."""
    return predict_baseline(inp, pricing_cfg)


# ──────────────────────────────────────────────────────────────────────────────
# BATCH INFERENCE
# ──────────────────────────────────────────────────────────────────────────────
def batch_predict(df: pd.DataFrame,
                  pricing_cfg: dict = None,
                  sample_n: int = 5000) -> pd.DataFrame:
    """
    Batch inference returning both baseline (M̂=1.0) and full (M̂ applied) predictions.
    el_baseline = λ × μ         (additive, no interactions)
    el_full     = λ × μ × M̂    (interaction-aware)
    The difference between these two is the portfolio-level M̂ impact story.
    """
    cfg  = pricing_cfg if pricing_cfg is not None else DEFAULT_PRICING_CFG
    arts = load_arts()

    samp = df.sample(min(sample_n, len(df)), random_state=42).copy()

    enc      = arts["encoders"]
    cat_cols = arts["cat_cols"]
    for col in cat_cols:
        if col not in samp.columns:
            continue
        le   = enc[col]
        raw  = samp[col].astype(str).values
        safe = np.where(np.isin(raw, le.classes_), raw, le.classes_[0])
        samp[col] = le.transform(safe)

    # Frequency + severity (shared)
    Xf  = samp[arts["t12"]].values
    lam = np.clip(arts["freq_model"].predict(Xf), 0.005, cfg["lam_cap"])

    Xs  = samp[arts["sev_feats"]].values
    mu  = np.clip(arts["sev_model"].predict(Xs), 1_000, 500_000)

    # M̂ ensemble
    Xm      = samp[arts["t3"]].values
    meta_in = np.column_stack([
        arts["rf_m"].predict(Xm),
        arts["xgb_m"].predict(Xm),
        arts["lgb_m"].predict(Xm),
    ])
    m_hat = np.clip(arts["iso_meta"].predict(arts["ridge_meta"].predict(meta_in)), 1.0, 4.0)

    # Baseline = λ × μ × 1.0  |  Full = λ × μ × M̂
    el_baseline = lam * mu
    el_full     = lam * mu * m_hat

    el_min, el_max = arts["el_min"], arts["el_max"]
    def _score(el):
        return np.clip(50 + 900*(np.log1p(el)-np.log1p(el_min)) /
                       (np.log1p(el_max)-np.log1p(el_min)), 50, 950)

    return pd.DataFrame({
        "lambda_pred"    : lam.round(5),
        "mu_pred"        : mu.round(0),
        "m_hat_pred"     : m_hat.round(3),
        "el_baseline"    : el_baseline.round(2),   # λ × μ, no M̂
        "el_full"        : el_full.round(2),        # λ × μ × M̂
        "score_baseline" : _score(el_baseline).round(1),
        "score_full"     : _score(el_full).round(1),
        # True values from synthetic data (for internal validation only)
        "lambda_true"    : samp["lambda_true"].values,
        "mu_true"        : samp["mu_true"].values,
        "M_true"         : samp["M_true"].values,
        "expected_loss_true": samp["expected_loss_true"].values,
        "claim_amount"   : samp["claim_amount"].values,
        "risk_score_true": samp["risk_score_true"].values,
        # Keep el_ml/el_glm aliases for any legacy tab references
        "el_ml"          : el_full.round(2),
        "el_glm"         : el_baseline.round(2),
        "score_ml"       : _score(el_full).round(1),
        "score_glm"      : _score(el_baseline).round(1),
    })


def get_glm_relativities() -> dict:
    """
    Return Tweedie GLM exp(β) rate relativities.
    Used in Methodology tab as the regulatory rate-filing artifact.
    The GLM is the actuarial foundation; M̂ is the interaction layer on top.
    """
    arts = load_arts()
    return arts.get("glm_relativities", {})


def get_shap_values(inp: dict) -> dict:
    import shap
    arts = load_arts()
    row  = _encode_row(inp)
    out  = {}
    for name, model, feats in [
        ("Frequency (λ)",  arts["freq_model"], arts["t12"]),
        ("Severity (μ)",   arts["sev_model"],  arts["sev_feats"]),
        ("M-hat (M̂)",     arts["xgb_m"],      arts["t3"]),
    ]:
        expl = shap.TreeExplainer(model)
        sv   = expl.shap_values(row[feats].values)
        if isinstance(sv, list):
            sv = sv[1]
        base = expl.expected_value
        if isinstance(base, (list, np.ndarray)):
            base = float(base[0])
        out[name] = dict(values=sv[0].tolist(), features=feats, base=float(base))
    return out