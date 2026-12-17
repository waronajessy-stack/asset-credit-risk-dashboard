"""Credit risk portfolio data model, Basel III IRB formulas, and stress testing engine.

All calculations are pure Python/NumPy/Pandas with zero Streamlit dependencies so they
can be cached cleanly and unit-tested directly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final

import numpy as np
import pandas as pd

ASSET_CLASSES: Final[list[str]] = [
    "Corporate loans",
    "Commercial real estate",
    "Infrastructure debt",
    "Sovereign & agency bonds",
    "Trade finance",
    "Asset-backed securities",
]

REGIONS: Final[list[str]] = [
    "Southern Africa",
    "EMEA",
    "North America",
    "Asia-Pacific",
]

SECTORS: Final[list[str]] = [
    "Energy & utilities",
    "Financial services",
    "Mining & materials",
    "Real estate",
    "Manufacturing",
    "Telecoms & tech",
    "Public sector",
    "Consumer & retail",
]

RATINGS: Final[list[str]] = ["AAA", "AA", "A", "BBB", "BB", "B", "CCC", "D"]

RATING_BASE_PD: Final[dict[str, float]] = {
    "AAA": 0.0004,
    "AA": 0.0012,
    "A": 0.0030,
    "BBB": 0.0085,
    "BB": 0.0260,
    "B": 0.0680,
    "CCC": 0.1850,
    "D": 1.0000,
}

IFRS9_STAGES: Final[list[str]] = [
    "Stage 1 (Performing)",
    "Stage 2 (Underperforming)",
    "Stage 3 (Credit-impaired)",
]

CURRENCIES: Final[dict[str, tuple[str, float]]] = {
    "USD ($)": ("$", 1.0),
    "BWP (P)": ("P", 13.65),
    "ZAR (R)": ("R", 18.20),
    "EUR (€)": ("€", 0.92),
}


@dataclass(frozen=True)
class StressScenario:
    """Macroeconomic stress parameters applied to the credit portfolio."""

    name: str
    description: str
    pd_multiplier: float
    lgd_uplift_pp: float  # percentage points added to LGD (e.g. 5.0 = +0.05)
    collateral_drop_pct: float  # % drop in collateral valuation
    rate_shock_bps: int  # parallel interest rate increase in basis points


PRESET_SCENARIOS: Final[dict[str, StressScenario]] = {
    "Base case": StressScenario(
        name="Base case",
        description="Baseline macroeconomic outlook with benign default rates and stable collateral values.",
        pd_multiplier=1.00,
        lgd_uplift_pp=0.0,
        collateral_drop_pct=0.0,
        rate_shock_bps=0,
    ),
    "Mild downturn": StressScenario(
        name="Mild downturn",
        description="Moderate GDP slowdown (+100 bps rates, 10% collateral hair-cut, 1.45x PD stress).",
        pd_multiplier=1.45,
        lgd_uplift_pp=4.0,
        collateral_drop_pct=10.0,
        rate_shock_bps=100,
    ),
    "Severe recession": StressScenario(
        name="Severe recession",
        description="Deep credit contraction (+250 bps rates, 25% collateral drop, 2.35x PD stress).",
        pd_multiplier=2.35,
        lgd_uplift_pp=10.0,
        collateral_drop_pct=25.0,
        rate_shock_bps=250,
    ),
    "Stagflation shock": StressScenario(
        name="Stagflation shock",
        description="Persistent inflation with +350 bps rate shock pressuring floating-rate borrowers.",
        pd_multiplier=1.95,
        lgd_uplift_pp=7.0,
        collateral_drop_pct=15.0,
        rate_shock_bps=350,
    ),
}

REQUIRED_UPLOAD_COLUMNS: Final[list[str]] = [
    "asset_id",
    "counterparty",
    "asset_class",
    "region",
    "sector",
    "rating",
    "ead_usd_m",
    "pd",
    "lgd",
    "ltv_pct",
    "maturity_years",
    "coupon_pct",
    "floating_rate",
    "dscr",
    "dpd",
]


def _norm_cdf(x: np.ndarray) -> np.ndarray:
    """Standard normal CDF using vectorized math.erf (no scipy dependency)."""
    vec_erf = np.vectorize(math.erf)
    return 0.5 * (1.0 + vec_erf(x / math.sqrt(2.0)))


def _norm_ppf_scalar(p: float) -> float:
    """Acklam's rational approximation for the standard normal inverse CDF."""
    p = min(max(p, 1e-9), 1.0 - 1e-9)
    a = [
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    ]
    b = [
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    ]
    c = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    ]
    d = [
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    ]
    plow = 0.02425
    phigh = 1.0 - plow
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    if p > phigh:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    q = p - 0.5
    r = q * q
    return (
        (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
        / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
    )


_NORM_PPF_VEC = np.vectorize(_norm_ppf_scalar)


def compute_basel_irb_rwa(
    ead: np.ndarray,
    pd_arr: np.ndarray,
    lgd_arr: np.ndarray,
    maturity: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Basel III Corporate IRB capital requirement K and RWA.

    Returns (capital_requirement_usd_m, rwa_usd_m) using the Vasicek single-factor
    model at 99.9% confidence with Basel maturity adjustment.
    """
    pd_clamped = np.clip(pd_arr, 0.0003, 0.999)
    lgd_clamped = np.clip(lgd_arr, 0.05, 0.95)
    mat_clamped = np.clip(maturity, 1.0, 5.0)

    # Basel III corporate asset correlation R
    exp_term = (1.0 - np.exp(-50.0 * pd_clamped)) / (1.0 - math.exp(-50.0))
    rho = 0.12 * exp_term + 0.24 * (1.0 - exp_term)

    # Maturity adjustment b(PD)
    b = (0.11852 - 0.05478 * np.log(pd_clamped)) ** 2
    mat_adj = (1.0 + (mat_clamped - 2.5) * b) / (1.0 - 1.5 * b)

    # Conditional 99.9% default rate via Vasicek formula
    z_pd = _NORM_PPF_VEC(pd_clamped)
    z_999 = _norm_ppf_scalar(0.999)
    cond_pd = _norm_cdf((z_pd + np.sqrt(rho) * z_999) / np.sqrt(1.0 - rho))

    # Capital requirement K per unit of EAD (for non-defaulted exposures)
    k = np.maximum(0.0, (lgd_clamped * cond_pd - lgd_clamped * pd_clamped) * mat_adj)
    # Defaulted assets carry specific provisions rather than IRB unexpected loss K
    k = np.where(pd_arr >= 0.999, 0.0, k)

    capital_req = ead * k
    rwa = capital_req * 12.5
    return capital_req, rwa


def classify_ifrs9_stage(
    pd_arr: np.ndarray,
    origination_pd: np.ndarray,
    dpd: np.ndarray,
    rating: pd.Series,
) -> pd.Series:
    """Assign IFRS 9 staging based on credit impairment and SICR thresholds."""
    stages = np.where(
        (dpd >= 90) | (pd_arr >= 0.95) | (rating == "D"),
        "Stage 3 (Credit-impaired)",
        np.where(
            (dpd >= 30) | (pd_arr >= np.maximum(origination_pd * 2.0, 0.045)),
            "Stage 2 (Underperforming)",
            "Stage 1 (Performing)",
        ),
    )
    return pd.Series(stages, index=rating.index, dtype="string")


def generate_portfolio(seed: int = 42, n_assets: int = 180) -> pd.DataFrame:
    """Generate a deterministic, realistic institutional credit asset portfolio."""
    rng = np.random.default_rng(seed)

    counterparty_prefixes = [
        "Kalahari",
        "Okavango",
        "Meridian",
        "Gaborone",
        "Southern Cross",
        "Vanguard",
        "Summit",
        "Baobab",
        "Nordic",
        "Atlantic",
        "Savannah",
        "Pinnacle",
        "Horizon",
        "Apex",
        "Sterling",
        "Zambezi",
        "Helios",
        "Veridian",
        "Cobalt",
        "Aurelia",
        "Karoo",
        "Atlas",
        "Limpopo",
        "Crestline",
    ]
    counterparty_suffixes = [
        "Holdings",
        "Energy Corp",
        "Properties REIT",
        "Infrastructure Trust",
        "Minerals Ltd",
        "Logistics Group",
        "Capital Partners",
        "Industrials",
        "Telecom plc",
        "Treasury Bond",
        "Trade Finance SPV",
        "Securitization Trust",
        "Manufacturing",
        "Retail Group",
        "Power Grid",
    ]

    asset_class_weights = [0.30, 0.20, 0.16, 0.14, 0.10, 0.10]
    region_weights = [0.38, 0.27, 0.20, 0.15]
    rating_weights = [0.07, 0.11, 0.19, 0.26, 0.18, 0.11, 0.055, 0.025]

    asset_classes = rng.choice(ASSET_CLASSES, size=n_assets, p=asset_class_weights)
    regions = rng.choice(REGIONS, size=n_assets, p=region_weights)
    ratings = rng.choice(RATINGS, size=n_assets, p=rating_weights)

    # Align sectors plausibly with asset classes
    sectors: list[str] = []
    for ac in asset_classes:
        if ac == "Commercial real estate":
            sectors.append("Real estate")
        elif ac == "Sovereign & agency bonds":
            sectors.append("Public sector")
        elif ac == "Infrastructure debt":
            sectors.append(rng.choice(["Energy & utilities", "Telecoms & tech", "Public sector"]))
        elif ac == "Asset-backed securities":
            sectors.append(rng.choice(["Financial services", "Consumer & retail", "Real estate"]))
        else:
            sectors.append(rng.choice(SECTORS))

    # Exposure sizes (USD millions) by asset class
    ead_scales = {
        "Corporate loans": (12.0, 0.65),
        "Commercial real estate": (15.0, 0.60),
        "Infrastructure debt": (18.0, 0.55),
        "Sovereign & agency bonds": (22.0, 0.50),
        "Trade finance": (7.5, 0.55),
        "Asset-backed securities": (11.0, 0.60),
    }
    ead_usd_m = np.array(
        [
            round(float(np.clip(rng.lognormal(math.log(ead_scales[ac][0]), ead_scales[ac][1]), 1.5, 95.0)), 2)
            for ac in asset_classes
        ]
    )

    # Probability of default anchored to rating with borrower-specific dispersion
    base_pd = np.array([RATING_BASE_PD[r] for r in ratings], dtype=float)
    pd_noise = rng.uniform(0.80, 1.25, size=n_assets)
    pd_val = np.where(ratings == "D", 1.0, np.clip(base_pd * pd_noise, 0.0003, 0.45))

    # Origination PD (slightly better than current PD for deteriorating loans)
    deterioration_factor = rng.choice([0.55, 0.85, 1.0, 1.15], size=n_assets, p=[0.12, 0.25, 0.48, 0.15])
    origination_pd = np.clip(pd_val * deterioration_factor, 0.0003, 0.35)

    # LTV (%) and LGD anchored to asset class collateral quality
    ltv_ranges = {
        "Corporate loans": (45, 82),
        "Commercial real estate": (50, 88),
        "Infrastructure debt": (40, 75),
        "Sovereign & agency bonds": (0, 15),
        "Trade finance": (30, 68),
        "Asset-backed securities": (42, 78),
    }
    ltv_pct = np.array([round(float(rng.uniform(*ltv_ranges[ac])), 1) for ac in asset_classes])

    lgd_base = {
        "Corporate loans": 0.42,
        "Commercial real estate": 0.34,
        "Infrastructure debt": 0.30,
        "Sovereign & agency bonds": 0.22,
        "Trade finance": 0.26,
        "Asset-backed securities": 0.38,
    }
    lgd = np.array(
        [
            round(
                float(np.clip(lgd_base[ac] + 0.18 * max(0.0, (ltv - 60.0) / 40.0) + rng.normal(0.0, 0.04), 0.12, 0.78)),
                4,
            )
            for ac, ltv in zip(asset_classes, ltv_pct)
        ]
    )

    maturity_years = np.round(rng.uniform(0.8, 9.5, size=n_assets), 1)
    floating_rate = rng.choice([True, False], size=n_assets, p=[0.62, 0.38])
    coupon_pct = np.round(4.2 + 5.5 * np.sqrt(pd_val) + rng.normal(0.0, 0.35, size=n_assets), 2)
    coupon_pct = np.clip(coupon_pct, 3.25, 16.5)

    # Debt service coverage ratio (DSCR) and days past due (DPD)
    dscr = np.round(np.clip(2.35 - 3.2 * np.sqrt(pd_val) + rng.normal(0.0, 0.22, size=n_assets), 0.55, 3.60), 2)
    dpd = np.where(
        ratings == "D",
        rng.integers(95, 240, size=n_assets),
        np.where(
            ratings == "CCC",
            rng.choice([0, 35, 62, 95], size=n_assets, p=[0.30, 0.35, 0.25, 0.10]),
            np.where(
                ratings == "B",
                rng.choice([0, 15, 38], size=n_assets, p=[0.78, 0.12, 0.10]),
                0,
            ),
        ),
    )

    # 6-month PD history sparkline per asset
    pd_history: list[list[float]] = []
    for p_now, p_orig in zip(pd_val, origination_pd):
        trend = np.linspace(p_orig, p_now, 6)
        jitter = rng.normal(0.0, max(p_now * 0.04, 0.0001), size=6)
        series = np.clip(trend + jitter, 0.0002, 1.0)
        series[-1] = p_now
        pd_history.append([round(float(v * 100.0), 3) for v in series])

    counterparties = [
        f"{rng.choice(counterparty_prefixes)} {rng.choice(counterparty_suffixes)}"
        for _ in range(n_assets)
    ]
    asset_ids = [f"CR-{2026001 + i}" for i in range(n_assets)]

    df = pd.DataFrame(
        {
            "asset_id": asset_ids,
            "counterparty": counterparties,
            "asset_class": asset_classes,
            "region": regions,
            "sector": sectors,
            "rating": ratings,
            "ead_usd_m": ead_usd_m,
            "pd": np.round(pd_val, 5),
            "origination_pd": np.round(origination_pd, 5),
            "lgd": lgd,
            "ltv_pct": ltv_pct,
            "maturity_years": maturity_years,
            "coupon_pct": coupon_pct,
            "floating_rate": floating_rate,
            "dscr": dscr,
            "dpd": dpd.astype(int),
            "pd_trend_6m": pd_history,
        }
    )

    # Enforce strict IFRS 9 stage & baseline credit metrics
    df["ifrs9_stage"] = classify_ifrs9_stage(df["pd"].to_numpy(), df["origination_pd"].to_numpy(), df["dpd"].to_numpy(), df["rating"])
    df["el_usd_m"] = np.round(df["ead_usd_m"] * df["pd"] * df["lgd"], 4)

    cap_req, rwa = compute_basel_irb_rwa(
        df["ead_usd_m"].to_numpy(),
        df["pd"].to_numpy(),
        df["lgd"].to_numpy(),
        df["maturity_years"].to_numpy(),
    )
    df["capital_req_usd_m"] = np.round(cap_req, 4)
    df["rwa_usd_m"] = np.round(rwa, 2)
    return df


def normalize_uploaded_portfolio(raw_df: pd.DataFrame) -> tuple[pd.DataFrame | None, list[str]]:
    """Validate and enrich an uploaded portfolio CSV into the dashboard schema."""
    missing = [col for col in REQUIRED_UPLOAD_COLUMNS if col not in raw_df.columns]
    if missing:
        return None, missing

    df = raw_df.copy()
    numeric_cols = ["ead_usd_m", "pd", "lgd", "ltv_pct", "maturity_years", "coupon_pct", "dscr", "dpd"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    df["pd"] = df["pd"].clip(0.0001, 1.0)
    df["lgd"] = df["lgd"].clip(0.05, 0.95)
    df["ead_usd_m"] = df["ead_usd_m"].clip(lower=0.01)
    df["maturity_years"] = df["maturity_years"].clip(0.25, 30.0)
    df["floating_rate"] = df["floating_rate"].astype(bool)

    if "origination_pd" not in df.columns:
        df["origination_pd"] = (df["pd"] * 0.85).clip(0.0001, 1.0)
    if "pd_trend_6m" not in df.columns:
        df["pd_trend_6m"] = [
            [round(float(p * f * 100.0), 3) for f in (0.86, 0.89, 0.92, 0.95, 0.98, 1.0)]
            for p in df["pd"]
        ]

    df["ifrs9_stage"] = classify_ifrs9_stage(
        df["pd"].to_numpy(),
        df["origination_pd"].to_numpy(),
        df["dpd"].to_numpy(),
        df["rating"].astype(str),
    )
    df["el_usd_m"] = np.round(df["ead_usd_m"] * df["pd"] * df["lgd"], 4)
    cap_req, rwa = compute_basel_irb_rwa(
        df["ead_usd_m"].to_numpy(),
        df["pd"].to_numpy(),
        df["lgd"].to_numpy(),
        df["maturity_years"].to_numpy(),
    )
    df["capital_req_usd_m"] = np.round(cap_req, 4)
    df["rwa_usd_m"] = np.round(rwa, 2)
    return df, []


def apply_stress_scenario(df: pd.DataFrame, scenario: StressScenario) -> pd.DataFrame:
    """Apply macroeconomic shocks and compute stressed PD, LGD, ECL, Stage, and RWA."""
    out = df.copy()
    if out.empty:
        for col in (
            "stressed_pd",
            "stressed_lgd",
            "stressed_ltv_pct",
            "stressed_dscr",
            "stressed_el_usd_m",
            "el_delta_usd_m",
            "stressed_rwa_usd_m",
            "stressed_stage",
            "risk_flags",
        ):
            out[col] = pd.Series(dtype="object")
        return out

    # Interest rate shock hurts floating-rate borrowers and low-DSCR assets disproportionately
    rate_factor = np.where(
        out["floating_rate"].to_numpy(),
        1.0 + (scenario.rate_shock_bps / 1000.0) * 1.15,
        1.0 + (scenario.rate_shock_bps / 1000.0) * 0.25,
    )
    dscr_penalty = np.where(out["dscr"].to_numpy() < 1.25, 1.18, 1.0)
    effective_pd_mult = np.where(
        scenario.pd_multiplier == 1.0 and scenario.rate_shock_bps == 0,
        1.0,
        scenario.pd_multiplier * rate_factor * dscr_penalty,
    )

    stressed_pd = np.where(
        out["pd"].to_numpy() >= 0.999,
        1.0,
        np.clip(out["pd"].to_numpy() * effective_pd_mult, 0.0003, 0.999),
    )

    # Collateral drop increases effective LTV and pushes LGD upward
    coll_factor = max(0.30, 1.0 - scenario.collateral_drop_pct / 100.0)
    stressed_ltv = np.round(np.clip(out["ltv_pct"].to_numpy() / coll_factor, 0.0, 140.0), 1)
    ltv_lgd_bump = np.maximum(0.0, (stressed_ltv - out["ltv_pct"].to_numpy()) * 0.0035)
    stressed_lgd = np.clip(out["lgd"].to_numpy() + scenario.lgd_uplift_pp / 100.0 + ltv_lgd_bump, 0.05, 0.95)

    # Stressed DSCR declines with rate shock on floating-rate facilities
    dscr_drag = np.where(out["floating_rate"].to_numpy(), (scenario.rate_shock_bps / 100.0) * 0.11, (scenario.rate_shock_bps / 100.0) * 0.03)
    stressed_dscr = np.round(np.clip(out["dscr"].to_numpy() - dscr_drag, 0.35, 4.0), 2)

    stressed_el = out["ead_usd_m"].to_numpy() * stressed_pd * stressed_lgd
    # Regulatory Basel III IRB RWA uses Through-The-Cycle (TTC) PD (~35% pass-through from PIT stress)
    ttc_stressed_pd = np.where(
        out["pd"].to_numpy() >= 0.999,
        1.0,
        np.clip(out["pd"].to_numpy() + 0.35 * (stressed_pd - out["pd"].to_numpy()), 0.0003, 0.999),
    )
    _, stressed_rwa = compute_basel_irb_rwa(
        out["ead_usd_m"].to_numpy(),
        ttc_stressed_pd,
        stressed_lgd,
        out["maturity_years"].to_numpy(),
    )

    # IFRS 9 stressed stage migration
    stressed_stage = np.where(
        (out["dpd"].to_numpy() >= 90) | (stressed_pd >= 0.35) | (out["rating"] == "D"),
        "Stage 3 (Credit-impaired)",
        np.where(
            (out["dpd"].to_numpy() >= 30)
            | (stressed_pd >= np.maximum(out["origination_pd"].to_numpy() * 2.0, 0.045))
            | (stressed_dscr < 1.10),
            "Stage 2 (Underperforming)",
            "Stage 1 (Performing)",
        ),
    )

    # Explicit multi-label risk flags (text labels so status is never color-only)
    flags: list[list[str]] = []
    for stg, ltv, dscr_v, dpd_v, orig_stg in zip(
        stressed_stage, stressed_ltv, stressed_dscr, out["dpd"].to_numpy(), out["ifrs9_stage"].to_numpy()
    ):
        row_flags: list[str] = []
        if stg == "Stage 3 (Credit-impaired)":
            row_flags.append("Default / Impaired")
        elif stg == "Stage 2 (Underperforming)" and orig_stg == "Stage 1 (Performing)":
            row_flags.append("Stage migration")
        if ltv >= 85.0:
            row_flags.append("High LTV")
        if dscr_v < 1.15:
            row_flags.append("Tight DSCR")
        if dpd_v >= 30:
            row_flags.append("Past due")
        if not row_flags:
            row_flags.append("Within appetite")
        flags.append(row_flags)

    out["stressed_pd"] = np.round(stressed_pd, 5)
    out["stressed_lgd"] = np.round(stressed_lgd, 4)
    out["stressed_ltv_pct"] = stressed_ltv
    out["stressed_dscr"] = stressed_dscr
    out["stressed_el_usd_m"] = np.round(stressed_el, 4)
    out["el_delta_usd_m"] = np.round(stressed_el - out["el_usd_m"].to_numpy(), 4)
    out["stressed_rwa_usd_m"] = np.round(stressed_rwa, 2)
    out["stressed_stage"] = pd.Series(stressed_stage, index=out.index, dtype="string")
    out["risk_flags"] = flags
    return out


def compute_portfolio_kpis(
    stressed_df: pd.DataFrame,
    base_cet1_ratio_pct: float = 13.8,
) -> dict[str, float]:
    """Summarize portfolio-level credit risk & Basel III capital KPIs."""
    if stressed_df.empty:
        return {
            "total_ead": 0.0,
            "base_el": 0.0,
            "stressed_el": 0.0,
            "el_delta": 0.0,
            "wa_pd_base": 0.0,
            "wa_pd_stressed": 0.0,
            "wa_lgd_stressed": 0.0,
            "npl_ratio_base": 0.0,
            "npl_ratio_stressed": 0.0,
            "base_rwa": 0.0,
            "stressed_rwa": 0.0,
            "cet1_base_pct": base_cet1_ratio_pct,
            "cet1_stressed_pct": base_cet1_ratio_pct,
            "cet1_delta_bps": 0.0,
            "stage2_share": 0.0,
            "stage3_share": 0.0,
            "asset_count": 0.0,
        }

    total_ead = float(stressed_df["ead_usd_m"].sum())
    base_el = float(stressed_df["el_usd_m"].sum())
    stressed_el = float(stressed_df["stressed_el_usd_m"].sum())
    el_delta = stressed_el - base_el

    wa_pd_base = float((stressed_df["ead_usd_m"] * stressed_df["pd"]).sum() / total_ead)
    wa_pd_stressed = float((stressed_df["ead_usd_m"] * stressed_df["stressed_pd"]).sum() / total_ead)
    wa_lgd_stressed = float((stressed_df["ead_usd_m"] * stressed_df["stressed_lgd"]).sum() / total_ead)

    base_s3_ead = float(stressed_df.loc[stressed_df["ifrs9_stage"] == "Stage 3 (Credit-impaired)", "ead_usd_m"].sum())
    stressed_s3_ead = float(
        stressed_df.loc[stressed_df["stressed_stage"] == "Stage 3 (Credit-impaired)", "ead_usd_m"].sum()
    )
    stressed_s2_ead = float(
        stressed_df.loc[stressed_df["stressed_stage"] == "Stage 2 (Underperforming)", "ead_usd_m"].sum()
    )

    npl_base = base_s3_ead / total_ead
    npl_stressed = stressed_s3_ead / total_ead

    base_rwa = float(stressed_df["rwa_usd_m"].sum())
    stressed_rwa = float(stressed_df["stressed_rwa_usd_m"].sum())

    # CET1 capital absorbs incremental ECL (after 25% tax shield) while denominator RWA expands
    cet1_capital_base = base_rwa * (base_cet1_ratio_pct / 100.0)
    net_capital_hit = max(0.0, el_delta) * 0.75
    cet1_capital_stressed = max(0.0, cet1_capital_base - net_capital_hit)
    cet1_stressed_pct = (cet1_capital_stressed / stressed_rwa * 100.0) if stressed_rwa > 0 else base_cet1_ratio_pct

    return {
        "total_ead": total_ead,
        "base_el": base_el,
        "stressed_el": stressed_el,
        "el_delta": el_delta,
        "wa_pd_base": wa_pd_base,
        "wa_pd_stressed": wa_pd_stressed,
        "wa_lgd_stressed": wa_lgd_stressed,
        "npl_ratio_base": npl_base,
        "npl_ratio_stressed": npl_stressed,
        "base_rwa": base_rwa,
        "stressed_rwa": stressed_rwa,
        "cet1_base_pct": base_cet1_ratio_pct,
        "cet1_stressed_pct": cet1_stressed_pct,
        "cet1_delta_bps": (cet1_stressed_pct - base_cet1_ratio_pct) * 100.0,
        "stage2_share": stressed_s2_ead / total_ead,
        "stage3_share": npl_stressed,
        "asset_count": float(len(stressed_df)),
    }


def build_monthly_history(
    stressed_df: pd.DataFrame,
    kpis: dict[str, float],
    fx_rate: float = 1.0,
) -> pd.DataFrame:
    """Build 12 historical months + 3 forward stress-projection months for trend charts."""
    months = pd.date_range("2026-01-01", periods=15, freq="MS")
    labels = [m.strftime("%b %Y") for m in months]

    ead_now = kpis["total_ead"] * fx_rate
    el_base = kpis["base_el"] * fx_rate
    el_stressed = kpis["stressed_el"] * fx_rate
    wa_pd_now = kpis["wa_pd_base"] * 100.0
    wa_pd_str = kpis["wa_pd_stressed"] * 100.0
    npl_now = kpis["npl_ratio_base"] * 100.0
    npl_str = kpis["npl_ratio_stressed"] * 100.0

    # Smooth historical trajectory into current month (index 11), then ramp to stressed level (12..14)
    hist_ead_factors = np.array([0.89, 0.90, 0.915, 0.93, 0.94, 0.955, 0.96, 0.97, 0.985, 0.99, 0.995, 1.0])
    hist_el_factors = np.array([0.82, 0.85, 0.84, 0.88, 0.91, 0.90, 0.93, 0.96, 0.95, 0.98, 0.99, 1.0])
    hist_pd_factors = np.array([0.88, 0.89, 0.87, 0.91, 0.93, 0.92, 0.95, 0.97, 0.96, 0.98, 0.99, 1.0])
    hist_npl_factors = np.array([0.84, 0.86, 0.85, 0.89, 0.90, 0.92, 0.94, 0.96, 0.97, 0.98, 0.99, 1.0])

    proj_ramps = np.array([0.45, 0.78, 1.0])
    ead_series = np.concatenate([ead_now * hist_ead_factors, ead_now * np.array([1.005, 1.01, 1.015])])
    el_series = np.concatenate([el_base * hist_el_factors, el_base + (el_stressed - el_base) * proj_ramps])
    pd_series = np.concatenate([wa_pd_now * hist_pd_factors, wa_pd_now + (wa_pd_str - wa_pd_now) * proj_ramps])
    npl_series = np.concatenate([npl_now * hist_npl_factors, npl_now + (npl_str - npl_now) * proj_ramps])

    return pd.DataFrame(
        {
            "month": labels,
            "is_forecast": [False] * 12 + [True] * 3,
            "ead_m": np.round(ead_series, 2),
            "el_m": np.round(el_series, 2),
            "wa_pd_pct": np.round(pd_series, 2),
            "npl_pct": np.round(npl_series, 2),
        }
    )


def compare_all_scenarios(
    df: pd.DataFrame,
    custom_scenario: StressScenario,
    base_cet1_ratio_pct: float,
    fx_rate: float = 1.0,
) -> pd.DataFrame:
    """Evaluate all preset scenarios plus the active custom scenario side by side."""
    scenarios = list(PRESET_SCENARIOS.values())
    if custom_scenario.name == "Custom":
        scenarios.append(custom_scenario)

    rows = []
    for sc in scenarios:
        res = apply_stress_scenario(df, sc)
        k = compute_portfolio_kpis(res, base_cet1_ratio_pct=base_cet1_ratio_pct)
        rows.append(
            {
                "scenario": sc.name,
                "expected_loss_m": round(k["stressed_el"] * fx_rate, 2),
                "el_uplift_m": round(k["el_delta"] * fx_rate, 2),
                "wa_pd_pct": round(k["wa_pd_stressed"] * 100.0, 2),
                "npl_ratio_pct": round(k["npl_ratio_stressed"] * 100.0, 2),
                "rwa_m": round(k["stressed_rwa"] * fx_rate, 1),
                "cet1_ratio_pct": round(k["cet1_stressed_pct"], 2),
                "cet1_buffer_pct": round(k["cet1_stressed_pct"] - 10.5, 2),
            }
        )
    return pd.DataFrame(rows)


def build_stage_migration_matrix(stressed_df: pd.DataFrame) -> pd.DataFrame:
    """Count facility transitions from baseline IFRS 9 stage to stressed IFRS 9 stage."""
    short_map = {
        "Stage 1 (Performing)": "Stage 1",
        "Stage 2 (Underperforming)": "Stage 2",
        "Stage 3 (Credit-impaired)": "Stage 3",
    }
    if stressed_df.empty:
        return pd.DataFrame(
            {"baseline_stage": ["Stage 1", "Stage 2", "Stage 3"], "Stage 1": [0, 0, 0], "Stage 2": [0, 0, 0], "Stage 3": [0, 0, 0]}
        )

    base_s = stressed_df["ifrs9_stage"].map(short_map)
    str_s = stressed_df["stressed_stage"].map(short_map)
    ct = pd.crosstab(base_s, str_s).reindex(index=["Stage 1", "Stage 2", "Stage 3"], columns=["Stage 1", "Stage 2", "Stage 3"], fill_value=0)
    ct.index.name = "baseline_stage"
    return ct.reset_index()


def build_template_csv() -> str:
    """Return a compact 6-row sample CSV matching REQUIRED_UPLOAD_COLUMNS."""
    sample = generate_portfolio(seed=7, n_assets=6)[REQUIRED_UPLOAD_COLUMNS]
    return sample.to_csv(index=False)
