"""Asset Financial Credit Risk Management Dashboard.

Executive BI dashboard for monitoring credit exposure (EAD), Expected Credit Loss (ECL),
IFRS 9 staging, Basel III IRB RWA/CET1 capital adequacy, and macroeconomic stress testing.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from charts import (
    render_asset_class_chart,
    render_el_trend_chart,
    render_ifrs9_donut_chart,
    render_pd_lgd_scatter_chart,
    render_rating_heatmap,
    render_scenario_comparison_chart,
    render_sector_stress_uplift_chart,
)
from risk_data import (
    ASSET_CLASSES,
    CURRENCIES,
    IFRS9_STAGES,
    PRESET_SCENARIOS,
    RATINGS,
    REGIONS,
    StressScenario,
    apply_stress_scenario,
    build_monthly_history,
    build_stage_migration_matrix,
    build_template_csv,
    compare_all_scenarios,
    compute_portfolio_kpis,
    generate_portfolio,
    normalize_uploaded_portfolio,
)

st.set_page_config(
    page_title="Asset financial credit risk management",
    page_icon=":material/account_balance:",
    layout="wide",
)


@st.cache_data(ttl="1h")
def load_default_portfolio() -> pd.DataFrame:
    return generate_portfolio(seed=42, n_assets=180)


@st.cache_data(ttl="1h")
def load_template_csv() -> str:
    return build_template_csv()


def card_header(title: str, caption: str | None = None, *, certified: bool = False):
    """Consistent BI card header with bold title, optional caption, and right-aligned controls."""
    with st.container(horizontal=True, vertical_alignment="center"):
        with st.container(gap=None):
            badge = " :green-badge[:material/verified:]" if certified else ""
            st.markdown(f"**{title}**{badge}")
            if caption:
                st.caption(caption)
        return st.container(horizontal=True, horizontal_alignment="right", width="content")


@st.dialog("Credit risk methodology & formulas", width="medium", position="right")
def show_methodology_drawer(topic: str) -> None:
    """Side drawer documenting certified Basel III IRB and IFRS 9 metric definitions."""
    st.caption(f"Certified risk governance reference — {topic}")
    st.markdown(
        """
        - **Exposure at default (EAD):** Total drawn and credit-converted undrawn facility balance at risk.
        - **Expected credit loss (ECL):** Computed per facility as $\\text{ECL} = \\text{EAD} \\times \\text{PD} \\times \\text{LGD}$.
        - **IFRS 9 staging:**
          - **Stage 1 (Performing):** 12-month ECL; current and below SICR threshold.
          - **Stage 2 (Underperforming):** Lifetime ECL; 30+ days past due, DSCR below 1.10x under stress, or PD doubled since origination.
          - **Stage 3 (Credit-impaired):** 90+ days past due, rating `D`, or stressed PD at or above 35%.
        - **Basel III Corporate IRB RWA:** Derived via the Vasicek 99.9% single-factor model with PD-dependent asset correlation $R \\in [0.12, 0.24]$ and maturity adjustment $b(\\text{PD})$, multiplied by $12.5 \\times \\text{EAD}$.
        - **Post-stress CET1 ratio:** Baseline CET1 capital absorbs incremental stressed ECL (net of a 25% tax shield) over stressed RWA, benchmarked against the **10.5%** regulatory minimum (8.0% Pillar 1 + 2.5% Capital Conservation Buffer).
        """
    )


@st.dialog("Credit facility dossier", width="medium", position="right")
def show_facility_drawer(row: pd.Series, currency_symbol: str, fx_rate: float, scenario_name: str) -> None:
    """Side drawer displaying detailed risk metrics and stress impact for a single credit asset."""
    st.subheader(f"{row['counterparty']}", anchor=False)
    st.caption(f"{row['asset_id']} · {row['asset_class']} · {row['sector']} · {row['region']}")

    flags_text = " · ".join(row["risk_flags"])
    if row["stressed_stage"].startswith("Stage 3"):
        st.error(f"Status: {row['stressed_stage']} — {flags_text}", title="Impaired exposure")
    elif row["stressed_stage"].startswith("Stage 2"):
        st.warning(f"Status: {row['stressed_stage']} — {flags_text}", title="Watchlist / SICR trigger")
    else:
        st.success(f"Status: {row['stressed_stage']} — {flags_text}", title="Performing within appetite")

    ead_disp = row["ead_usd_m"] * fx_rate
    base_el_disp = row["el_usd_m"] * fx_rate
    str_el_disp = row["stressed_el_usd_m"] * fx_rate
    el_diff_disp = row["el_delta_usd_m"] * fx_rate
    str_rwa_disp = row["stressed_rwa_usd_m"] * fx_rate

    with st.grid(2, gap="small"):
        st.metric("Exposure (EAD)", f"{currency_symbol}{ead_disp:,.2f}M", border=True, height="stretch")
        st.metric(
            f"ECL ({scenario_name})",
            f"{currency_symbol}{str_el_disp:,.2f}M",
            delta=0 if abs(el_diff_disp) < 0.005 else f"+{currency_symbol}{el_diff_disp:,.2f}M",
            delta_color="inverse",
            delta_description="vs. base case",
            border=True,
            height="stretch",
        )
        st.metric(
            "Stressed PD",
            f"{row['stressed_pd'] * 100:.2f}%",
            delta=0 if abs(row["stressed_pd"] - row["pd"]) < 1e-4 else f"+{(row['stressed_pd'] - row['pd']) * 100:.2f} pp",
            delta_color="inverse",
            delta_description=f"base {row['pd'] * 100:.2f}%",
            border=True,
            height="stretch",
        )
        st.metric(
            "Stressed RWA",
            f"{currency_symbol}{str_rwa_disp:,.2f}M",
            delta=f"{(row['stressed_rwa_usd_m'] / max(row['ead_usd_m'], 0.01)) * 100:.0f}% density",
            delta_color="off",
            border=True,
            height="stretch",
        )

    st.markdown("**Facility risk profile**")
    st.table(
        {
            ":material/grade: Credit rating": f"**{row['rating']}** (origination PD {row['origination_pd'] * 100:.2f}%)",
            ":material/shield: Collateral LTV": f"{row['ltv_pct']:.1f}% base → **{row['stressed_ltv_pct']:.1f}%** stressed",
            ":material/percent: Loss given default (LGD)": f"{row['lgd'] * 100:.1f}% base → **{row['stressed_lgd'] * 100:.1f}%** stressed",
            ":material/payments: Debt service coverage (DSCR)": f"{row['dscr']:.2f}x base → **{row['stressed_dscr']:.2f}x** stressed",
            ":material/schedule: Maturity & rate type": f"{row['maturity_years']:.1f} yrs · {'Floating' if row['floating_rate'] else 'Fixed'} ({row['coupon_pct']:.2f}%)",
            ":material/event_busy: Days past due (DPD)": f"{int(row['dpd'])} days",
            ":material/calculate: Baseline ECL": f"{currency_symbol}{base_el_disp:,.2f}M",
        },
        border="horizontal",
        alt=f"Detailed risk terms and stressed covenant ratios for {row['counterparty']}",
    )


def reset_filters() -> None:
    """Reset URL-bound portfolio filters and stress scenario back to defaults."""
    st.session_state["scenario_choice"] = "Base case"
    st.session_state["currency_choice"] = "USD ($)"
    st.session_state["filter_asset_classes"] = []
    st.session_state["filter_regions"] = []
    st.session_state["filter_stages"] = []
    st.session_state["filter_ratings"] = []


# ---------------------------------------------------------------------------
# Sidebar: Data source & Stress test controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Risk controls", anchor=False)

    data_source = st.segmented_control(
        "Portfolio source",
        ["Sample portfolio", "Upload CSV"],
        default="Sample portfolio",
        required=True,
        key="data_source",
    )

    base_df = load_default_portfolio()
    if data_source == "Upload CSV":
        uploaded = st.file_uploader(
            "Upload portfolio CSV",
            type=["csv"],
            key="portfolio_csv_uploader",
            help="Upload a CSV matching the template columns to run live credit risk and stress analytics.",
        )
        st.download_button(
            "Download CSV template",
            data=load_template_csv(),
            file_name="credit_portfolio_template.csv",
            mime="text/csv",
            icon=":material/download:",
            width="stretch",
        )
        if uploaded is not None:
            try:
                raw_upload = pd.read_csv(uploaded)
                parsed_df, missing_cols = normalize_uploaded_portfolio(raw_upload)
                if parsed_df is None:
                    st.error(
                        f"Missing required columns: {', '.join(missing_cols)}. Showing sample portfolio instead.",
                        title="Invalid CSV schema",
                    )
                else:
                    base_df = parsed_df
                    st.success(f"Loaded {len(base_df):,} assets from {uploaded.name}.", title="Portfolio imported")
            except Exception as exc:
                st.error(f"Could not read CSV file: {exc}", title="Upload error")

    st.divider()
    st.subheader("Stress scenario", anchor=False)

    scenario_options = [*PRESET_SCENARIOS.keys(), "Custom"]
    scenario_choice = st.selectbox(
        "Macroeconomic scenario",
        scenario_options,
        index=0,
        key="scenario_choice",
        bind="query-params",
    )

    if scenario_choice == "Custom":
        pd_mult = st.slider("PD stress multiplier", 0.75, 3.50, 1.80, step=0.05, format="%.2fx", key="custom_pd_mult")
        lgd_up = st.slider("LGD floor uplift (pp)", 0.0, 20.0, 6.0, step=1.0, format="+%.0f pp", key="custom_lgd_up")
        coll_drop = st.slider("Collateral valuation drop (%)", 0.0, 45.0, 18.0, step=1.0, format="-%.0f%%", key="custom_coll_drop")
        rate_bps = st.slider("Interest rate shock (bps)", 0, 500, 200, step=25, format="+%d bps", key="custom_rate_bps")
        active_scenario = StressScenario(
            name="Custom",
            description=f"Custom shock ({pd_mult:.2f}x PD, +{lgd_up:.0f} pp LGD, -{coll_drop:.0f}% collateral, +{rate_bps} bps rates).",
            pd_multiplier=pd_mult,
            lgd_uplift_pp=lgd_up,
            collateral_drop_pct=coll_drop,
            rate_shock_bps=rate_bps,
        )
    else:
        active_scenario = PRESET_SCENARIOS[scenario_choice]
        st.caption(active_scenario.description)

    st.divider()
    st.subheader("Capital assumptions", anchor=False)
    base_cet1_pct = st.slider(
        "Baseline CET1 capital ratio (%)",
        min_value=10.0,
        max_value=20.0,
        value=13.8,
        step=0.1,
        format="%.1f%%",
        key="base_cet1_pct",
        help="Starting Common Equity Tier 1 ratio prior to stress scenario losses. Regulatory minimum + buffer is 10.5%.",
    )
    currency_choice = st.selectbox(
        "Reporting currency",
        list(CURRENCIES.keys()),
        index=0,
        key="currency_choice",
        bind="query-params",
    )

currency_symbol, fx_rate = CURRENCIES[currency_choice]

# ---------------------------------------------------------------------------
# Top header & global filter toolbar
# ---------------------------------------------------------------------------
with st.container(horizontal=True, vertical_alignment="center"):
    st.title("Asset financial credit risk management", icon=":material/account_balance:", anchor=False)
    with st.container(horizontal=True, horizontal_alignment="right", width="content"):
        st.button("Reset filters", icon=":material/restart_alt:", type="tertiary", on_click=reset_filters)

with st.container(horizontal=True, vertical_alignment="center"):
    active_view = st.segmented_control(
        "Dashboard view",
        [
            ":material/dashboard: Portfolio overview",
            ":material/monitoring: Stress testing & capital",
            ":material/table_view: Watchlist & asset register",
        ],
        default=":material/dashboard: Portfolio overview",
        required=True,
        key="active_view",
        label_visibility="collapsed",
    )

    with st.popover("Portfolio filters", icon=":material/tune:"):
        sel_asset_classes = st.pills(
            "Asset classes",
            ASSET_CLASSES,
            selection_mode="multi",
            key="filter_asset_classes",
            bind="query-params",
        )
        sel_regions = st.pills(
            "Regions",
            REGIONS,
            selection_mode="multi",
            key="filter_regions",
            bind="query-params",
        )
        sel_stages = st.pills(
            "Baseline IFRS 9 stage",
            IFRS9_STAGES,
            selection_mode="multi",
            key="filter_stages",
            bind="query-params",
        )
        sel_ratings = st.multiselect(
            "Credit ratings",
            RATINGS,
            key="filter_ratings",
            bind="query-params",
        )

# Apply interactive filters outside cached source loader
filtered_df = base_df.copy()
if sel_asset_classes:
    filtered_df = filtered_df[filtered_df["asset_class"].isin(sel_asset_classes)]
if sel_regions:
    filtered_df = filtered_df[filtered_df["region"].isin(sel_regions)]
if sel_stages:
    filtered_df = filtered_df[filtered_df["ifrs9_stage"].isin(sel_stages)]
if sel_ratings:
    filtered_df = filtered_df[filtered_df["rating"].isin(sel_ratings)]

# Summarize active scope in a visible caption so closed filter popovers never hide state
scope_parts = [
    f"Scenario: **{active_scenario.name}**",
    f"Assets: **{len(filtered_df):,}** of {len(base_df):,}",
    f"Currency: **{currency_choice}**",
]
if sel_asset_classes:
    scope_parts.append(f"Classes: {', '.join(sel_asset_classes)}")
if sel_regions:
    scope_parts.append(f"Regions: {', '.join(sel_regions)}")
if sel_stages:
    scope_parts.append(f"Stages: {', '.join(s.split(' ')[0] + ' ' + s.split(' ')[1] for s in sel_stages)}")
if sel_ratings:
    scope_parts.append(f"Ratings: {', '.join(sel_ratings)}")
st.caption(" · ".join(scope_parts))

if filtered_df.empty:
    st.warning(
        "No credit assets match the current filter combination. Clear one or more filters to view metrics.",
        title="Empty portfolio slice",
    )
    st.stop()

# Compute stressed portfolio, KPIs, and monthly trend series
stressed_df = apply_stress_scenario(filtered_df, active_scenario)
kpis = compute_portfolio_kpis(stressed_df, base_cet1_ratio_pct=base_cet1_pct)
history_df = build_monthly_history(stressed_df, kpis, fx_rate=fx_rate)

# Capital breach alert if post-stress CET1 drops below 10.5% regulatory floor
if kpis["cet1_stressed_pct"] < 10.5:
    st.error(
        f"Under **{active_scenario.name}**, post-stress CET1 falls to **{kpis['cet1_stressed_pct']:.2f}%**, "
        f"breaching the 10.50% regulatory minimum + Capital Conservation Buffer by "
        f"**{(10.5 - kpis['cet1_stressed_pct']) * 100:.0f} bps**.",
        title="Capital adequacy alert",
    )

# ---------------------------------------------------------------------------
# Certified KPI row (consistent parts + sparklines + non-color-only text)
# ---------------------------------------------------------------------------
ead_total_disp = kpis["total_ead"] * fx_rate
el_stressed_disp = kpis["stressed_el"] * fx_rate
el_delta_disp = kpis["el_delta"] * fx_rate
pd_delta_bps = (kpis["wa_pd_stressed"] - kpis["wa_pd_base"]) * 10_000.0
npl_delta_bps = (kpis["npl_ratio_stressed"] - kpis["npl_ratio_base"]) * 10_000.0
cet1_delta_bps = kpis["cet1_delta_bps"]
cet1_headroom = kpis["cet1_stressed_pct"] - 10.5

with st.grid(5, gap="small"):
    st.metric(
        "Total exposure (EAD) :green[:material/verified:]",
        f"{currency_symbol}{ead_total_disp:,.1f}M",
        delta=f"{int(kpis['asset_count'])} facilities",
        delta_color="off",
        chart_data=history_df["ead_m"].iloc[:12].tolist(),
        chart_type="area",
        help="Total drawn and credit-converted undrawn exposure across filtered facilities.",
        border=True,
        height="stretch",
    )
    st.metric(
        "Expected credit loss :green[:material/verified:]",
        f"{currency_symbol}{el_stressed_disp:,.2f}M",
        delta=0 if abs(el_delta_disp) < 0.005 else f"+{currency_symbol}{el_delta_disp:,.2f}M",
        delta_color="inverse",
        delta_description="no stress impact" if abs(el_delta_disp) < 0.005 else "vs. base case",
        chart_data=history_df["el_m"].tolist(),
        chart_type="line",
        help="Portfolio Expected Credit Loss (EAD × PD × LGD) under the active macroeconomic scenario.",
        border=True,
        height="stretch",
    )
    st.metric(
        "Weighted avg PD :green[:material/verified:]",
        f"{kpis['wa_pd_stressed'] * 100:.2f}%",
        delta=0 if abs(pd_delta_bps) < 0.5 else f"+{pd_delta_bps:.0f} bps",
        delta_color="inverse",
        delta_description="at baseline" if abs(pd_delta_bps) < 0.5 else "stress uplift",
        chart_data=history_df["wa_pd_pct"].tolist(),
        chart_type="line",
        help="Exposure-weighted 1-year Probability of Default across filtered credit assets.",
        border=True,
        height="stretch",
    )
    st.metric(
        "NPL ratio (Stage 3) :green[:material/verified:]",
        f"{kpis['npl_ratio_stressed'] * 100:.2f}%",
        delta=0 if abs(npl_delta_bps) < 0.5 else f"+{npl_delta_bps:.0f} bps",
        delta_color="inverse",
        delta_description=f"Stage 2: {kpis['stage2_share'] * 100:.1f}%",
        chart_data=history_df["npl_pct"].tolist(),
        chart_type="bar",
        help="Share of total EAD classified in IFRS 9 Stage 3 (credit-impaired / 90+ DPD).",
        border=True,
        height="stretch",
    )
    st.metric(
        "Post-stress CET1 :green[:material/verified:]",
        f"{kpis['cet1_stressed_pct']:.2f}%",
        delta=0 if abs(cet1_delta_bps) < 0.5 else f"{cet1_delta_bps:+.0f} bps",
        delta_color="normal",
        delta_description=f"{'Buffer' if cet1_headroom >= 0 else 'Deficit'}: {cet1_headroom:+.2f} pp vs 10.5%",
        chart_data=[round(base_cet1_pct, 2), round(base_cet1_pct + cet1_delta_bps / 250.0, 2), round(kpis["cet1_stressed_pct"], 2)],
        chart_type="line",
        help="Basel III Common Equity Tier 1 ratio after absorbing net incremental stressed ECL over stressed RWA.",
        border=True,
        height="stretch",
    )

# ---------------------------------------------------------------------------
# View 1: Portfolio overview
# ---------------------------------------------------------------------------
if active_view == ":material/dashboard: Portfolio overview":
    col_trend, col_stage = st.columns([1.65, 1.0], gap="medium")

    with col_trend:
        with st.container(border=True):
            controls = card_header(
                "Exposure & expected credit loss trajectory",
                f"12-month history plus 3-month {active_scenario.name.lower()} projection",
                certified=True,
            )
            action = controls.menu_button(
                ":material/more_vert:",
                [":material/menu_book: Methodology & formulas"],
                type="tertiary",
                help="Card options",
                key="trend_card_menu",
            )
            if action:
                show_methodology_drawer("Expected Credit Loss trajectory")
            render_el_trend_chart(history_df, currency_symbol, active_scenario.name)

    with col_stage:
        with st.container(border=True):
            controls = card_header(
                "IFRS 9 staging distribution",
                "Exposure split by credit impairment stage",
                certified=True,
            )
            action = controls.menu_button(
                ":material/more_vert:",
                [":material/menu_book: IFRS 9 staging rules"],
                type="tertiary",
                help="Card options",
                key="stage_card_menu",
            )
            if action:
                show_methodology_drawer("IFRS 9 staging rules")
            render_ifrs9_donut_chart(stressed_df, currency_symbol, fx_rate)

    col_ac, col_heat = st.columns([1.0, 1.15], gap="medium")

    with col_ac:
        with st.container(border=True):
            controls = card_header(
                "Exposure by asset class",
                "Compare EAD, share of book, or Base vs. Stressed ECL",
                certified=True,
            )
            metric_mode = controls.segmented_control(
                "Asset class metric",
                ["EAD", "Share (%)", "ECL"],
                default="EAD",
                required=True,
                key="asset_class_metric_mode",
                label_visibility="collapsed",
            )
            render_asset_class_chart(stressed_df, currency_symbol, fx_rate, metric_mode)

    with col_heat:
        with st.container(border=True):
            card_header(
                "Credit rating concentration matrix",
                f"Exposure ({currency_symbol}M) across asset classes and rating grades",
            )
            render_rating_heatmap(stressed_df, currency_symbol, fx_rate)

    with st.container(border=True):
        card_header(
            "Facility PD vs. LGD risk map",
            "Hover any point for borrower rating, EAD, and expected credit loss",
        )
        render_pd_lgd_scatter_chart(stressed_df, currency_symbol, fx_rate)

# ---------------------------------------------------------------------------
# View 2: Stress testing & capital
# ---------------------------------------------------------------------------
elif active_view == ":material/monitoring: Stress testing & capital":
    scenario_summary = compare_all_scenarios(
        filtered_df,
        custom_scenario=active_scenario,
        base_cet1_ratio_pct=base_cet1_pct,
        fx_rate=fx_rate,
    )

    col_sc, col_sec = st.columns([1.15, 1.0], gap="medium")

    with col_sc:
        with st.container(border=True):
            controls = card_header(
                "Macroeconomic scenario comparison",
                "Expected credit loss vs. post-stress CET1 ratio against 10.5% regulatory floor",
                certified=True,
            )
            action = controls.menu_button(
                ":material/more_vert:",
                [":material/menu_book: Basel III IRB capital formulas"],
                type="tertiary",
                help="Card options",
                key="scenario_card_menu",
            )
            if action:
                show_methodology_drawer("Basel III IRB stress testing")
            render_scenario_comparison_chart(scenario_summary, currency_symbol)

    with col_sec:
        with st.container(border=True):
            card_header(
                "Sector stress loss uplift",
                f"Baseline ECL plus incremental stress loss under {active_scenario.name}",
            )
            render_sector_stress_uplift_chart(stressed_df, currency_symbol, fx_rate)

    col_tbl, col_mig = st.columns([1.45, 1.0], gap="medium")

    with col_tbl:
        with st.container(border=True):
            card_header(
                "Scenario capital adequacy summary",
                "Side-by-side ECL, RWA, NPL ratio, and CET1 buffer over 10.5% minimum",
            )
            st.dataframe(
                scenario_summary,
                hide_index=True,
                alt="Comparison of expected credit loss, RWA, NPL ratio, and CET1 capital buffer across stress scenarios",
                column_config={
                    "scenario": st.column_config.TextColumn("Scenario", pinned=True),
                    "expected_loss_m": st.column_config.NumberColumn(
                        f"Expected loss ({currency_symbol}M)", format=f"{currency_symbol}%.2fM"
                    ),
                    "el_uplift_m": st.column_config.NumberColumn(
                        f"Stress uplift ({currency_symbol}M)", format=f"+{currency_symbol}%.2fM"
                    ),
                    "wa_pd_pct": st.column_config.NumberColumn("Weighted PD", format="%.2f%%"),
                    "npl_ratio_pct": st.column_config.NumberColumn("NPL ratio", format="%.2f%%"),
                    "rwa_m": st.column_config.NumberColumn(f"RWA ({currency_symbol}M)", format=f"{currency_symbol}%.1fM"),
                    "cet1_ratio_pct": st.column_config.NumberColumn("Post-stress CET1", format="%.2f%%"),
                    "cet1_buffer_pct": st.column_config.NumberColumn("Buffer vs 10.5%", format="%+.2f pp"),
                },
            )

    with col_mig:
        with st.container(border=True):
            card_header(
                "IFRS 9 stage migration matrix",
                f"Facility count moving from baseline (rows) to {active_scenario.name} (columns)",
            )
            migration_df = build_stage_migration_matrix(stressed_df)
            st.dataframe(
                migration_df,
                hide_index=True,
                alt=f"IFRS 9 stage migration counts from baseline to {active_scenario.name}",
                column_config={
                    "baseline_stage": st.column_config.TextColumn("Baseline stage", pinned=True),
                    "Stage 1": st.column_config.NumberColumn("To Stage 1", format="%d"),
                    "Stage 2": st.column_config.NumberColumn("To Stage 2", format="%d"),
                    "Stage 3": st.column_config.NumberColumn("To Stage 3", format="%d"),
                },
            )
            migrated_down = int(
                (
                    (stressed_df["ifrs9_stage"] == "Stage 1 (Performing)")
                    & (stressed_df["stressed_stage"] != "Stage 1 (Performing)")
                ).sum()
                + (
                    (stressed_df["ifrs9_stage"] == "Stage 2 (Underperforming)")
                    & (stressed_df["stressed_stage"] == "Stage 3 (Credit-impaired)")
                ).sum()
            )
            st.caption(f"Facilities migrating to a higher risk stage under {active_scenario.name}: **{migrated_down}**")

# ---------------------------------------------------------------------------
# View 3: Watchlist & asset register
# ---------------------------------------------------------------------------
else:
    with st.container(border=True):
        controls = card_header(
            "Credit asset register & watchlist",
            "Click Inspect on any row to open the full borrower credit dossier",
            certified=True,
        )
        watchlist_only = controls.toggle(
            "Watchlist only (Stage 2 & 3)",
            value=False,
            key="watchlist_only_toggle",
        )

        with st.container(horizontal=True, vertical_alignment="bottom"):
            search_query = st.text_input(
                "Search counterparty, asset ID, or sector",
                placeholder="Type counterparty name, CR-2026..., or sector",
                key="asset_search_query",
            )
            sort_by = st.selectbox(
                "Sort facilities by",
                ["Stressed ECL (highest)", "Exposure EAD (highest)", "Stressed PD (highest)", "LTV (highest)"],
                index=0,
                key="asset_sort_by",
            )

        table_df = stressed_df.copy()
        if watchlist_only:
            table_df = table_df[table_df["stressed_stage"] != "Stage 1 (Performing)"]
        if search_query.strip():
            q = search_query.strip().lower()
            mask = (
                table_df["counterparty"].str.lower().str.contains(q, regex=False)
                | table_df["asset_id"].str.lower().str.contains(q, regex=False)
                | table_df["sector"].str.lower().str.contains(q, regex=False)
            )
            table_df = table_df[mask]

        sort_map = {
            "Stressed ECL (highest)": "stressed_el_usd_m",
            "Exposure EAD (highest)": "ead_usd_m",
            "Stressed PD (highest)": "stressed_pd",
            "LTV (highest)": "stressed_ltv_pct",
        }
        table_df = table_df.sort_values(sort_map[sort_by], ascending=False).reset_index(drop=True)

        display_df = pd.DataFrame(
            {
                "asset_id": table_df["asset_id"],
                "counterparty": table_df["counterparty"],
                "asset_class": table_df["asset_class"],
                "rating": table_df["rating"],
                "stressed_stage": table_df["stressed_stage"].apply(lambda s: [s]),
                "risk_flags": table_df["risk_flags"],
                "ead_m": (table_df["ead_usd_m"] * fx_rate).round(2),
                "stressed_pd": table_df["stressed_pd"],
                "stressed_lgd": table_df["stressed_lgd"],
                "stressed_ltv_pct": table_df["stressed_ltv_pct"],
                "stressed_el_m": (table_df["stressed_el_usd_m"] * fx_rate).round(2),
                "pd_trend_6m": table_df["pd_trend_6m"],
                "action": [":material/visibility: Inspect"] * len(table_df),
            }
        )

        st.dataframe(
            display_df,
            hide_index=True,
            height=480,
            key="asset_register_table",
            alt="Credit asset register showing exposure, stressed PD, LGD, LTV, IFRS 9 stage, risk flags, and 6-month PD trend",
            column_config={
                "asset_id": st.column_config.TextColumn("Asset ID", pinned=True),
                "counterparty": st.column_config.TextColumn("Counterparty", pinned=True),
                "asset_class": st.column_config.TextColumn("Asset class"),
                "rating": st.column_config.TextColumn("Rating"),
                "stressed_stage": st.column_config.MultiselectColumn(
                    "IFRS 9 stage",
                    options=IFRS9_STAGES,
                    color=["green", "orange", "red"],
                ),
                "risk_flags": st.column_config.MultiselectColumn(
                    "Risk flags",
                    options=["Within appetite", "Stage migration", "High LTV", "Tight DSCR", "Past due", "Default / Impaired"],
                    color=["green", "yellow", "orange", "orange", "red", "red"],
                ),
                "ead_m": st.column_config.NumberColumn(f"EAD ({currency_symbol}M)", format=f"{currency_symbol}%.2fM"),
                "stressed_pd": st.column_config.NumberColumn("Stressed PD", format="percent"),
                "stressed_lgd": st.column_config.NumberColumn("Stressed LGD", format="percent"),
                "stressed_ltv_pct": st.column_config.ProgressColumn(
                    "Stressed LTV", min_value=0, max_value=120, format="%.1f%%"
                ),
                "stressed_el_m": st.column_config.NumberColumn(
                    f"Stressed ECL ({currency_symbol}M)", format=f"{currency_symbol}%.2fM"
                ),
                "pd_trend_6m": st.column_config.LineChartColumn("6M PD trend (%)", y_min=0),
                "action": st.column_config.ButtonColumn(
                    "Dossier",
                    key="inspect_facility_btn",
                    type="secondary",
                ),
            },
        )

        click_state = st.session_state.get("inspect_facility_btn")
        if click_state is not None and 0 <= click_state["row"] < len(table_df):
            show_facility_drawer(
                table_df.iloc[click_state["row"]],
                currency_symbol=currency_symbol,
                fx_rate=fx_rate,
                scenario_name=active_scenario.name,
            )

        export_cols = [
            "asset_id",
            "counterparty",
            "asset_class",
            "region",
            "sector",
            "rating",
            "ifrs9_stage",
            "stressed_stage",
            "ead_usd_m",
            "pd",
            "stressed_pd",
            "lgd",
            "stressed_lgd",
            "ltv_pct",
            "stressed_ltv_pct",
            "dscr",
            "stressed_dscr",
            "el_usd_m",
            "stressed_el_usd_m",
            "rwa_usd_m",
            "stressed_rwa_usd_m",
        ]
        with st.container(horizontal=True, vertical_alignment="center"):
            st.caption(f"Showing **{len(table_df):,}** credit facilities.")
            with st.container(horizontal=True, horizontal_alignment="right", width="content"):
                st.download_button(
                    "Export register CSV",
                    data=table_df[export_cols].to_csv(index=False),
                    file_name=f"credit_risk_register_{active_scenario.name.lower().replace(' ', '_')}.csv",
                    mime="text/csv",
                    icon=":material/download:",
                )
