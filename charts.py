"""Reusable Apache ECharts 6.1 builders for the credit risk management dashboard.

All charts use st.echarts_chart with pandas DataFrames in dataset.source where supported,
follow the active Streamlit theme automatically, and supply takeaway alt= descriptions.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from risk_data import RATINGS


def render_el_trend_chart(
    history_df: pd.DataFrame,
    currency_symbol: str,
    scenario_name: str,
    *,
    key: str = "el_trend_chart",
) -> None:
    """Dual-axis historical + 3-month stress projection of EAD and Expected Credit Loss."""
    if history_df.empty:
        st.info("No historical series available for the current filter selection.")
        return

    first_forecast_month = history_df.loc[history_df["is_forecast"], "month"].iloc[0]
    last_forecast_month = history_df["month"].iloc[-1]
    latest_el = history_df["el_m"].iloc[-1]
    start_el = history_df["el_m"].iloc[0]
    direction = "rising" if latest_el > start_el * 1.02 else "easing" if latest_el < start_el * 0.98 else "stable"

    option = {
        "legend": {"top": 0},
        "tooltip": {"trigger": "axis"},
        "grid": {"left": 60, "right": 60, "top": 42, "bottom": 62},
        "dataset": {"source": history_df[["month", "ead_m", "el_m", "wa_pd_pct"]]},
        "xAxis": {"type": "category"},
        "yAxis": [
            {
                "type": "value",
                "name": f"Exposure ({currency_symbol}M)",
                "axisLabel": {"formatter": f"{currency_symbol}%,.0fM"},
            },
            {
                "type": "value",
                "name": f"ECL ({currency_symbol}M)",
                "splitLine": {"show": False},
                "axisLabel": {"formatter": f"{currency_symbol}%,.1fM"},
            },
        ],
        "dataZoom": [
            {"type": "inside"},
            {"type": "slider", "height": 20, "bottom": 8},
        ],
        "series": [
            {
                "type": "bar",
                "name": "Total exposure (EAD)",
                "yAxisIndex": 0,
                "encode": {"x": "month", "y": "ead_m"},
                "tooltip": {"valueFormatter": f"{currency_symbol}%,.1fM"},
                "barMaxWidth": 26,
            },
            {
                "type": "line",
                "name": "Expected credit loss (ECL)",
                "yAxisIndex": 1,
                "smooth": True,
                "symbolSize": 6,
                "encode": {"x": "month", "y": "el_m"},
                "tooltip": {"valueFormatter": f"{currency_symbol}%,.2fM"},
                "markArea": {
                    "label": {"position": "top"},
                    "data": [
                        [
                            {"name": f"{scenario_name} horizon", "xAxis": first_forecast_month},
                            {"xAxis": last_forecast_month},
                        ]
                    ],
                },
            },
        ],
    }
    st.echarts_chart(
        option,
        height=340,
        key=key,
        alt=(
            f"Monthly portfolio exposure and expected credit loss {direction} to "
            f"{currency_symbol}{latest_el:,.2f}M under {scenario_name}"
        ),
    )


def render_asset_class_chart(
    stressed_df: pd.DataFrame,
    currency_symbol: str,
    fx_rate: float,
    metric_mode: str,
    *,
    key: str = "asset_class_chart",
) -> None:
    """Horizontal bar breakdown of Exposure or Expected Credit Loss by asset class."""
    if stressed_df.empty:
        st.info("No exposures match the active filters.")
        return

    grouped = (
        stressed_df.groupby("asset_class", as_index=False)
        .agg(
            ead_m=("ead_usd_m", "sum"),
            base_el_m=("el_usd_m", "sum"),
            stressed_el_m=("stressed_el_usd_m", "sum"),
        )
        .assign(
            ead_m=lambda d: (d["ead_m"] * fx_rate).round(2),
            base_el_m=lambda d: (d["base_el_m"] * fx_rate).round(2),
            stressed_el_m=lambda d: (d["stressed_el_m"] * fx_rate).round(2),
        )
    )

    if metric_mode == "Share (%)":
        total_ead = max(grouped["ead_m"].sum(), 1e-6)
        grouped["value"] = (grouped["ead_m"] / total_ead).round(4)
        grouped = grouped.sort_values("value", ascending=True)
        top_row = grouped.iloc[-1]
        series = [
            {
                "type": "bar",
                "name": "Exposure share",
                "encode": {"x": "value", "y": "asset_class"},
                "tooltip": {"valueFormatter": "percent"},
                "label": {"show": True, "position": "right", "formatter": "percent"},
            }
        ]
        x_axis = {"type": "value", "axisLabel": {"formatter": "percent"}}
        alt_text = (
            f"Portfolio exposure share by asset class, led by {top_row['asset_class']} "
            f"at {top_row['value'] * 100:.1f}%"
        )
    elif metric_mode == "ECL":
        grouped = grouped.sort_values("stressed_el_m", ascending=True)
        top_row = grouped.iloc[-1]
        series = [
            {
                "type": "bar",
                "name": "Base ECL",
                "encode": {"x": "base_el_m", "y": "asset_class"},
                "tooltip": {"valueFormatter": f"{currency_symbol}%,.2fM"},
            },
            {
                "type": "bar",
                "name": "Stressed ECL",
                "encode": {"x": "stressed_el_m", "y": "asset_class"},
                "tooltip": {"valueFormatter": f"{currency_symbol}%,.2fM"},
            },
        ]
        x_axis = {"type": "value", "axisLabel": {"formatter": f"{currency_symbol}%,.1fM"}}
        alt_text = (
            f"Base and stressed expected credit loss by asset class, highest in "
            f"{top_row['asset_class']} at {currency_symbol}{top_row['stressed_el_m']:,.2f}M"
        )
    else:
        grouped = grouped.sort_values("ead_m", ascending=True)
        top_row = grouped.iloc[-1]
        series = [
            {
                "type": "bar",
                "name": "Exposure (EAD)",
                "encode": {"x": "ead_m", "y": "asset_class"},
                "tooltip": {"valueFormatter": f"{currency_symbol}%,.1fM"},
                "label": {"show": True, "position": "right", "formatter": f"{currency_symbol}%,.0fM"},
            }
        ]
        x_axis = {"type": "value", "axisLabel": {"formatter": f"{currency_symbol}%,.0fM"}}
        alt_text = (
            f"Portfolio exposure by asset class, largest in {top_row['asset_class']} "
            f"at {currency_symbol}{top_row['ead_m']:,.1f}M"
        )

    chart_height = max(260, 76 + 38 * grouped["asset_class"].nunique())
    option = {
        "legend": {"top": 0} if len(series) > 1 else {"show": False},
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "grid": {"left": 165, "right": 56, "top": 34 if len(series) > 1 else 14, "bottom": 32},
        "dataset": {"source": grouped},
        "xAxis": x_axis,
        "yAxis": {"type": "category"},
        "series": series,
    }
    st.echarts_chart(option, height=chart_height, key=key, alt=alt_text)


def render_ifrs9_donut_chart(
    stressed_df: pd.DataFrame,
    currency_symbol: str,
    fx_rate: float,
    *,
    key: str = "ifrs9_donut_chart",
) -> None:
    """Donut chart showing exposure split across IFRS 9 Stages 1, 2, and 3."""
    if stressed_df.empty:
        st.info("No exposures match the active filters.")
        return

    stage_summary = (
        stressed_df.groupby("stressed_stage", as_index=False)
        .agg(ead_m=("ead_usd_m", "sum"), assets=("asset_id", "count"))
        .assign(ead_m=lambda d: (d["ead_m"] * fx_rate).round(2))
    )
    total_ead = max(stage_summary["ead_m"].sum(), 1e-6)
    s1 = stage_summary.loc[stage_summary["stressed_stage"].str.startswith("Stage 1"), "ead_m"].sum()
    s1_pct = s1 / total_ead * 100.0

    option = {
        "legend": {"bottom": 0},
        "tooltip": {"trigger": "item", "valueFormatter": f"{currency_symbol}%,.1fM"},
        "dataset": {"source": stage_summary[["stressed_stage", "ead_m", "assets"]]},
        "series": [
            {
                "type": "pie",
                "name": "IFRS 9 exposure",
                "radius": ["46%", "72%"],
                "center": ["50%", "44%"],
                "encode": {"itemName": "stressed_stage", "value": "ead_m"},
                "label": {"formatter": "{d}%"},
            }
        ],
    }
    st.echarts_chart(
        option,
        height=310,
        key=key,
        alt=f"Exposure distribution across IFRS 9 stages with {s1_pct:.1f}% performing in Stage 1",
    )


def render_pd_lgd_scatter_chart(
    stressed_df: pd.DataFrame,
    currency_symbol: str,
    fx_rate: float,
    *,
    key: str = "pd_lgd_scatter",
) -> None:
    """PD vs LGD risk concentration scatter plot split by IFRS 9 stage."""
    if stressed_df.empty:
        st.info("No exposures match the active filters.")
        return

    plot_df = stressed_df.assign(
        pd_pct=(stressed_df["stressed_pd"] * 100.0).round(2),
        lgd_pct=(stressed_df["stressed_lgd"] * 100.0).round(1),
        ead_m=(stressed_df["ead_usd_m"] * fx_rate).round(2),
        el_m=(stressed_df["stressed_el_usd_m"] * fx_rate).round(2),
    )[["counterparty", "stressed_stage", "pd_pct", "lgd_pct", "ead_m", "el_m", "rating"]]

    present_stages = [s for s in ["Stage 1 (Performing)", "Stage 2 (Underperforming)", "Stage 3 (Credit-impaired)"] if (plot_df["stressed_stage"] == s).any()]

    datasets: list[dict] = [{"source": plot_df}]
    series: list[dict] = []
    for idx, stage in enumerate(present_stages, start=1):
        datasets.append(
            {
                "transform": {
                    "type": "filter",
                    "config": {"dimension": "stressed_stage", "=": stage},
                }
            }
        )
        series.append(
            {
                "type": "scatter",
                "name": stage,
                "datasetIndex": idx,
                "symbolSize": 11,
                "encode": {
                    "x": "pd_pct",
                    "y": "lgd_pct",
                    "tooltip": ["counterparty", "rating", "pd_pct", "lgd_pct", "ead_m", "el_m"],
                },
            }
        )

    high_risk_count = int((plot_df["pd_pct"] >= 10.0).sum())
    option = {
        "legend": {"top": 0},
        "tooltip": {"trigger": "item"},
        "grid": {"left": 56, "right": 26, "top": 40, "bottom": 46},
        "dataset": datasets,
        "xAxis": {
            "type": "value",
            "name": "Stressed PD (%)",
            "nameLocation": "middle",
            "nameGap": 28,
            "axisLabel": {"formatter": "%.0f%%"},
        },
        "yAxis": {
            "type": "value",
            "name": "Stressed LGD (%)",
            "axisLabel": {"formatter": "%.0f%%"},
        },
        "series": series,
    }
    st.echarts_chart(
        option,
        height=340,
        key=key,
        alt=(
            f"Facility risk distribution comparing stressed PD and LGD across {len(plot_df)} assets, "
            f"with {high_risk_count} exposures at 10% PD or higher"
        ),
    )


def render_rating_heatmap(
    stressed_df: pd.DataFrame,
    currency_symbol: str,
    fx_rate: float,
    *,
    key: str = "rating_heatmap",
) -> None:
    """Asset class by credit rating exposure concentration heatmap."""
    if stressed_df.empty:
        st.info("No exposures match the active filters.")
        return

    asset_classes = sorted(stressed_df["asset_class"].unique().tolist())
    ratings_present = [r for r in RATINGS if (stressed_df["rating"] == r).any()]

    pivot = (
        stressed_df.pivot_table(
            index="asset_class",
            columns="rating",
            values="ead_usd_m",
            aggfunc="sum",
            fill_value=0.0,
        )
        .reindex(index=asset_classes, columns=ratings_present, fill_value=0.0)
        * fx_rate
    ).round(1)

    heat_rows = (
        pivot.reset_index()
        .melt(id_vars="asset_class", var_name="rating", value_name="ead_m")
    )
    max_val = max(float(heat_rows["ead_m"].max()), 1.0)
    peak = heat_rows.loc[heat_rows["ead_m"].idxmax()]

    option = {
        "tooltip": {"position": "top", "valueFormatter": f"{currency_symbol}%,.1fM"},
        "grid": {"left": 165, "right": 24, "top": 16, "bottom": 66},
        "dataset": {"source": heat_rows},
        "xAxis": {"type": "category", "data": ratings_present, "splitArea": {"show": True}},
        "yAxis": {"type": "category", "data": asset_classes, "splitArea": {"show": True}},
        "visualMap": {
            "min": 0,
            "max": round(max_val, 1),
            "calculable": True,
            "orient": "horizontal",
            "left": "center",
            "bottom": 4,
        },
        "series": [
            {
                "type": "heatmap",
                "name": "Exposure",
                "encode": {"x": "rating", "y": "asset_class", "value": "ead_m"},
                "label": {"show": True, "formatter": "{@ead_m}"},
            }
        ],
    }
    st.echarts_chart(
        option,
        height=320,
        key=key,
        alt=(
            f"Exposure concentration across asset classes and ratings, peaking in "
            f"{peak['asset_class']} rated {peak['rating']} at {currency_symbol}{peak['ead_m']:,.1f}M"
        ),
    )


def render_scenario_comparison_chart(
    scenario_df: pd.DataFrame,
    currency_symbol: str,
    *,
    key: str = "scenario_comparison_chart",
) -> None:
    """Grouped bar + line chart comparing Expected Loss and post-stress CET1 across scenarios."""
    if scenario_df.empty:
        st.info("No scenario results available.")
        return

    worst = scenario_df.loc[scenario_df["expected_loss_m"].idxmax()]
    option = {
        "legend": {"top": 0},
        "tooltip": {"trigger": "axis"},
        "grid": {"left": 62, "right": 56, "top": 42, "bottom": 36},
        "dataset": {"source": scenario_df[["scenario", "expected_loss_m", "cet1_ratio_pct"]]},
        "xAxis": {"type": "category"},
        "yAxis": [
            {
                "type": "value",
                "name": f"ECL ({currency_symbol}M)",
                "axisLabel": {"formatter": f"{currency_symbol}%,.1fM"},
            },
            {
                "type": "value",
                "name": "CET1 (%)",
                "min": 6,
                "max": 18,
                "splitLine": {"show": False},
                "axisLabel": {"formatter": "%.1f%%"},
            },
        ],
        "series": [
            {
                "type": "bar",
                "name": "Expected credit loss",
                "yAxisIndex": 0,
                "barMaxWidth": 40,
                "encode": {"x": "scenario", "y": "expected_loss_m"},
                "tooltip": {"valueFormatter": f"{currency_symbol}%,.2fM"},
            },
            {
                "type": "line",
                "name": "Post-stress CET1 ratio",
                "yAxisIndex": 1,
                "symbolSize": 8,
                "encode": {"x": "scenario", "y": "cet1_ratio_pct"},
                "tooltip": {"valueFormatter": "%.2f%%"},
                "markLine": {
                    "symbol": "none",
                    "data": [
                        {
                            "yAxis": 10.5,
                            "name": "Regulatory minimum + CCB (10.5%)",
                            "label": {"formatter": "Min 10.5%"},
                        }
                    ],
                },
            },
        ],
    }
    st.echarts_chart(
        option,
        height=340,
        key=key,
        alt=(
            f"Expected credit loss and CET1 capital ratio across stress scenarios, "
            f"most severe under {worst['scenario']} at {currency_symbol}{worst['expected_loss_m']:,.2f}M "
            f"and {worst['cet1_ratio_pct']:.2f}% CET1"
        ),
    )


def render_sector_stress_uplift_chart(
    stressed_df: pd.DataFrame,
    currency_symbol: str,
    fx_rate: float,
    *,
    key: str = "sector_stress_uplift_chart",
) -> None:
    """Stacked bar chart of Base ECL + Incremental Stress ECL by industry sector."""
    if stressed_df.empty:
        st.info("No exposures match the active filters.")
        return

    sec = (
        stressed_df.groupby("sector", as_index=False)
        .agg(base_el=("el_usd_m", "sum"), stress_add=("el_delta_usd_m", "sum"))
        .assign(
            base_el=lambda d: (d["base_el"] * fx_rate).round(2),
            stress_add=lambda d: (d["stress_add"].clip(lower=0.0) * fx_rate).round(2),
        )
    )
    sec["total_el"] = sec["base_el"] + sec["stress_add"]
    sec = sec.sort_values("total_el", ascending=True)
    top_sec = sec.iloc[-1]

    option = {
        "legend": {"top": 0},
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}, "valueFormatter": f"{currency_symbol}%,.2fM"},
        "grid": {"left": 145, "right": 34, "top": 36, "bottom": 32},
        "dataset": {"source": sec[["sector", "base_el", "stress_add"]]},
        "xAxis": {"type": "value", "axisLabel": {"formatter": f"{currency_symbol}%,.1fM"}},
        "yAxis": {"type": "category"},
        "series": [
            {
                "type": "bar",
                "name": "Baseline ECL",
                "stack": "ecl",
                "encode": {"x": "base_el", "y": "sector"},
            },
            {
                "type": "bar",
                "name": "Incremental stress ECL",
                "stack": "ecl",
                "encode": {"x": "stress_add", "y": "sector"},
            },
        ],
    }
    st.echarts_chart(
        option,
        height=max(280, 68 + 34 * sec["sector"].nunique()),
        key=key,
        alt=(
            f"Baseline and incremental stress expected loss by sector, highest in "
            f"{top_sec['sector']} at {currency_symbol}{top_sec['total_el']:,.2f}M total ECL"
        ),
    )
