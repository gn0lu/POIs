"""
Streamlit web app for the POI field-operations optimizer.

Run locally with:
    streamlit run app.py

The app is intentionally designed for operations managers: upload a POI file,
set commercial assumptions, run the analysis, inspect the dashboard, and
download all generated outputs without touching the command line again.
"""

from __future__ import annotations

import argparse
import io
import math
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import pandas as pd
import streamlit as st

from poi_optimizer import (
    KEY_COLUMNS,
    TIER_CONFIG,
    TIER_ORDER,
    AnalysisContext,
    fmt_pct,
    run_analysis,
    safe_divide,
    slugify,
    write_outputs,
)


REQUIRED_DOWNLOADS = [
    "poi_analysis_report.md",
    "poi_execution_model.xlsx",
    "city_distribution.csv",
    "district_distribution.csv",
    "category_distribution.csv",
    "long_tail_locations.csv",
    "route_clusters.csv",
]


TIER_COLORS = {
    "A": [22, 163, 74, 185],
    "B": [59, 130, 246, 185],
    "C": [245, 158, 11, 185],
    "D": [249, 115, 22, 185],
    "E": [220, 38, 38, 190],
}


def configure_page() -> None:
    """Set page-level Streamlit configuration and light visual styling."""

    st.set_page_config(
        page_title="POI Field Operations Optimizer",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(
        """
        <style>
        .block-container { padding-top: 1.25rem; padding-bottom: 2rem; }
        div[data-testid="stMetric"] {
            border: 1px solid #E5E7EB;
            border-radius: 8px;
            padding: 0.85rem 1rem;
            background: #FFFFFF;
        }
        div[data-testid="stMetric"] label {
            color: #475569;
            font-weight: 600;
        }
        div[data-testid="stMetricValue"] {
            color: #0F172A !important;
        }
        div[data-testid="stMetricDelta"] {
            color: #166534 !important;
        }
        div[data-testid="stMetric"] div {
            color: #0F172A;
        }
        .small-muted {
            color: #64748B;
            font-size: 0.92rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def sidebar_settings() -> Dict[str, float | str | int]:
    """Collect user-editable settings from the sidebar."""

    st.sidebar.header("Project Settings")
    country = st.sidebar.text_input("Country", value="Germany", help="Used for coordinate quality checks.")
    region = st.sidebar.text_input(
        "Region / batch name",
        value="",
        help="Optional label used in the report, e.g. Hesse, Bangkok Wave 1, or Thailand Pilot.",
    )

    st.sidebar.header("Commercial Assumptions")
    price_usd = st.sidebar.number_input("Price per accepted POI (USD)", min_value=0.0, value=2.71, step=0.01)
    fx = st.sidebar.number_input("FX rate", min_value=0.0, value=36.0, step=0.1)
    currency = st.sidebar.text_input("Local currency code", value="THB").strip().upper() or "THB"
    qa_cost = st.sidebar.number_input(
        f"QA cost per submitted POI ({currency})",
        min_value=0.0,
        value=6.0,
        step=0.5,
    )
    management_overhead_pct = st.sidebar.number_input(
        "Management overhead %",
        min_value=0.0,
        max_value=100.0,
        value=12.0,
        step=0.5,
    )

    st.sidebar.header("Scenario Rejection Rates")
    st.sidebar.caption("Applied globally across route tiers for the dashboard scenario model.")
    best_rejection = st.sidebar.slider("Best case rejection rate", 0.0, 45.0, 5.0, 0.5) / 100.0
    base_rejection = st.sidebar.slider("Base case rejection rate", 0.0, 45.0, 10.0, 0.5) / 100.0
    worst_rejection = st.sidebar.slider("Worst case rejection rate", 0.0, 45.0, 20.0, 0.5) / 100.0

    with st.sidebar.expander("Advanced route settings"):
        cluster_engine = st.selectbox(
            "Route clustering engine",
            options=["auto", "grid", "sklearn"],
            index=0,
            help="Auto uses scikit-learn when installed and a deterministic grid fallback otherwise.",
        )
        target_cluster_size = st.number_input("Target POIs per route cluster", min_value=5, max_value=250, value=60, step=5)
        cluster_radius_km = st.number_input("Fallback grid radius (km)", min_value=0.25, max_value=25.0, value=2.5, step=0.25)
        rework_pay_factor = st.number_input(
            "Rework payout factor",
            min_value=0.0,
            max_value=2.0,
            value=0.50,
            step=0.05,
            help="Fraction of collector pay reserved for rejected/reworked attempts.",
        )

    return {
        "country": country,
        "region": region,
        "price_usd": price_usd,
        "fx": fx,
        "currency": currency,
        "qa_cost_per_poi": qa_cost,
        "management_overhead_pct": management_overhead_pct,
        "scenario_rejection_best": best_rejection,
        "scenario_rejection_base": base_rejection,
        "scenario_rejection_worst": worst_rejection,
        "cluster_engine": cluster_engine,
        "target_cluster_size": int(target_cluster_size),
        "cluster_radius_km": float(cluster_radius_km),
        "rework_pay_factor": rework_pay_factor,
    }


def optimizer_args(input_path: Path, output_dir: Path, settings: Dict[str, float | str | int]) -> argparse.Namespace:
    """Build the argparse.Namespace expected by poi_optimizer.run_analysis."""

    args = argparse.Namespace(
        input=str(input_path),
        sheet=None,
        output_dir=str(output_dir),
        country=str(settings["country"]),
        region=str(settings["region"]),
        price_usd=float(settings["price_usd"]),
        fx=float(settings["fx"]),
        currency=str(settings["currency"]),
        qa_cost_per_poi=float(settings["qa_cost_per_poi"]),
        management_overhead_pct=float(settings["management_overhead_pct"]),
        rework_pay_factor=float(settings["rework_pay_factor"]),
        cluster_engine=str(settings["cluster_engine"]),
        target_cluster_size=int(settings["target_cluster_size"]),
        cluster_radius_km=float(settings["cluster_radius_km"]),
        random_state=42,
        scenario_rejection_best=float(settings["scenario_rejection_best"]),
        scenario_rejection_base=float(settings["scenario_rejection_base"]),
        scenario_rejection_worst=float(settings["scenario_rejection_worst"]),
    )

    # The core model remains tier-aware for pay and transport assumptions. The
    # Streamlit app keeps these defaults hidden to avoid overwhelming managers
    # during first use; they can still be adjusted in poi_optimizer.py or exposed
    # later if needed.
    for tier in TIER_ORDER:
        lower = tier.lower()
        setattr(args, f"pay_tier_{lower}", TIER_CONFIG[tier]["default_pay"])
        setattr(args, f"transport_tier_{lower}", TIER_CONFIG[tier]["default_transport"])
        setattr(args, f"rejection_tier_{lower}", TIER_CONFIG[tier]["default_rejection"])

    return args


def save_uploaded_file(uploaded_file: st.runtime.uploaded_file_manager.UploadedFile, settings: Dict[str, float | str | int]) -> tuple[Path, Path]:
    """Persist the upload into a unique run folder and return input/output paths."""

    uploads_root = Path("outputs") / "streamlit_runs"
    uploads_root.mkdir(parents=True, exist_ok=True)

    suffix = Path(uploaded_file.name).suffix.lower()
    safe_name = slugify(Path(uploaded_file.name).stem, fallback="poi_upload")
    region = slugify(settings.get("region") or settings.get("country") or "batch", fallback="batch")
    run_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{region}_{safe_name}"
    output_dir = uploads_root / run_id
    output_dir.mkdir(parents=True, exist_ok=True)

    input_path = output_dir / f"uploaded_poi_file{suffix}"
    input_path.write_bytes(uploaded_file.getbuffer())
    return input_path, output_dir


def run_uploaded_analysis(uploaded_file: st.runtime.uploaded_file_manager.UploadedFile, settings: Dict[str, float | str | int]) -> AnalysisContext:
    """Save an uploaded file, run the optimizer, write outputs, and return context."""

    input_path, output_dir = save_uploaded_file(uploaded_file, settings)
    args = optimizer_args(input_path, output_dir, settings)
    ctx = run_analysis(args)
    write_outputs(ctx)
    return ctx


def scenario_row(ctx: AnalysisContext, scenario: str) -> pd.Series:
    """Return one scenario summary row, or an empty typed row."""

    rows = ctx.scenario_summary[ctx.scenario_summary["scenario"] == scenario]
    if rows.empty:
        return pd.Series(dtype=object)
    return rows.iloc[0]


def currency_value(value: float, currency: str) -> str:
    """Format local-currency values for dashboard metrics."""

    return f"{value:,.0f} {currency}"


def numeric_value(row: pd.Series, column: str, default: float = 0.0) -> float:
    """Safely extract a numeric value from a possibly empty Series."""

    if row.empty or column not in row:
        return default
    try:
        return float(row[column])
    except Exception:
        return default


def long_tail_metrics(ctx: AnalysisContext) -> tuple[int, int, float]:
    """Return long-tail city count, POI count, and POI share for 1-19 POI cities."""

    if ctx.long_tail_summary.empty:
        return 0, 0, 0.0
    long_tail = ctx.long_tail_summary[ctx.long_tail_summary["count_bucket"].isin(["1-9", "10-19"])]
    city_count = int(long_tail["city_count"].sum())
    poi_count = int(long_tail["poi_count"].sum())
    share = safe_divide(poi_count, len(ctx.working_df))
    return city_count, poi_count, share


def show_input_guidance() -> None:
    """Explain the workflow clearly for non-technical users."""

    st.info(
        "Upload a POI file, confirm the sidebar assumptions, then click "
        "**Run POI Optimization**. The app will detect columns automatically, "
        "cluster routes where coordinates exist, model workforce and margin, "
        "and generate downloadable reports."
    )
    st.markdown(
        """
        **Expected file columns, if available:** POI name, city/town, district/county,
        region/state, category/type, address, latitude, and longitude.

        The file can be messy. The optimizer will still run when some fields are
        missing, but records without coordinates are treated as high-risk Tier E
        until they are geocoded or clarified.
        """
    )


def show_data_quality_warnings(ctx: AnalysisContext) -> None:
    """Display practical warnings for common messy-file problems."""

    missing_keys = [key for key, source in ctx.detected_columns.items() if source is None]
    if missing_keys:
        st.warning(
            "Some columns could not be detected automatically: "
            + ", ".join(missing_keys)
            + ". The analysis still ran, but those gaps increase execution risk."
        )

    if ctx.detected_columns.get("city") is None:
        st.error(
            "City/town was not detected. Distribution and long-tail analysis will be weak until the file includes a city-like field."
        )

    if ctx.detected_columns.get("latitude") is None or ctx.detected_columns.get("longitude") is None:
        st.warning(
            "Latitude/longitude were not fully detected. Route optimization is limited and affected records are assigned to Tier E."
        )

    total = len(ctx.working_df)
    if total:
        valid_coord_ratio = float(ctx.working_df["has_valid_coordinates"].mean())
        missing_city_ratio = float(ctx.working_df["city_clean"].isna().mean())
        if valid_coord_ratio < 0.5:
            st.warning(
                f"Only {fmt_pct(valid_coord_ratio)} of POIs have valid coordinates. Expect manual geocoding, batching, or repricing before dispatch."
            )
        if missing_city_ratio > 0.2:
            st.warning(
                f"{fmt_pct(missing_city_ratio)} of POIs are missing city/town. Long-tail and staffing estimates may be understated."
            )


def show_dashboard_metrics(ctx: AnalysisContext) -> None:
    """Render the executive KPI section."""

    total_pois = len(ctx.working_df)
    valid_coord_ratio = float(ctx.working_df["has_valid_coordinates"].mean()) if total_pois else 0.0
    city_count = len(ctx.city_distribution)

    if ctx.city_distribution.empty:
        top_city = "None"
        top_city_share = 0.0
    else:
        top_city_row = ctx.city_distribution.iloc[0]
        top_city = str(top_city_row["city"])
        top_city_share = float(top_city_row["share_of_total"])

    top10 = ctx.concentration[ctx.concentration["top_n_cities"] == 10]
    top10_share = float(top10.iloc[0]["share_of_total"]) if not top10.empty else 0.0
    long_tail_city_count, _, long_tail_share = long_tail_metrics(ctx)

    base = scenario_row(ctx, "base")
    best = scenario_row(ctx, "best")
    worst = scenario_row(ctx, "worst")
    revenue_col = f"revenue_{ctx.args.currency.lower()}"
    revenue = numeric_value(base, revenue_col)
    cost = numeric_value(base, "total_cost")
    profit = numeric_value(base, "gross_margin")
    margin = numeric_value(base, "gross_margin_pct")

    st.subheader("Executive Dashboard")
    kpi_row_1 = st.columns(4)
    kpi_row_1[0].metric("Total POIs", f"{total_pois:,}")
    kpi_row_1[1].metric("Valid Coordinates", fmt_pct(valid_coord_ratio))
    kpi_row_1[2].metric("Cities / Towns", f"{city_count:,}")
    kpi_row_1[3].metric("Top City", top_city, delta=fmt_pct(top_city_share))

    kpi_row_2 = st.columns(4)
    kpi_row_2[0].metric("Top 10 City Concentration", fmt_pct(top10_share))
    kpi_row_2[1].metric("Long-Tail Cities", f"{long_tail_city_count:,}")
    kpi_row_2[2].metric("Long-Tail POI Share", fmt_pct(long_tail_share))
    kpi_row_2[3].metric("Base Revenue", currency_value(revenue, ctx.args.currency))

    kpi_row_3 = st.columns(4)
    kpi_row_3[0].metric("Base Cost", currency_value(cost, ctx.args.currency))
    kpi_row_3[1].metric("Base Gross Profit", currency_value(profit, ctx.args.currency))
    kpi_row_3[2].metric("Base Gross Margin", fmt_pct(margin))
    kpi_row_3[3].metric(
        "Collector-Days Best / Base / Worst",
        f"{numeric_value(best, 'estimated_collector_days'):,.1f} / "
        f"{numeric_value(base, 'estimated_collector_days'):,.1f} / "
        f"{numeric_value(worst, 'estimated_collector_days'):,.1f}",
    )


def route_tier_summary(ctx: AnalysisContext) -> pd.DataFrame:
    """Aggregate route clusters into a compact tier summary table."""

    if ctx.route_clusters.empty:
        return pd.DataFrame()
    summary = (
        ctx.route_clusters.groupby("route_tier", dropna=False)
        .agg(
            route_count=("route_cluster_id", "count"),
            poi_count=("poi_count", "sum"),
            collector_days_base=("collector_days_base", "sum"),
        )
        .reindex(TIER_ORDER)
        .fillna(0)
        .reset_index()
    )
    summary["tier_name"] = summary["route_tier"].map(lambda tier: TIER_CONFIG.get(tier, {}).get("name", ""))
    summary["route_count"] = summary["route_count"].astype(int)
    summary["poi_count"] = summary["poi_count"].astype(int)
    return summary[["route_tier", "tier_name", "route_count", "poi_count", "collector_days_base"]]


def map_zoom_for_bounds(df: pd.DataFrame) -> float:
    """Choose a reasonable map zoom from coordinate spread."""

    if df.empty:
        return 5.0
    lat_span = float(df["latitude"].max() - df["latitude"].min())
    lon_span = float(df["longitude"].max() - df["longitude"].min())
    span = max(lat_span, lon_span)
    if span < 0.08:
        return 12.0
    if span < 0.25:
        return 10.0
    if span < 0.75:
        return 8.5
    if span < 2.5:
        return 7.0
    if span < 6.0:
        return 6.0
    return 5.0


def poi_map_dataframe(ctx: AnalysisContext, max_points: int) -> pd.DataFrame:
    """Return valid-coordinate POIs for point/density maps."""

    df = ctx.working_df[ctx.working_df["has_valid_coordinates"]].copy()
    if df.empty:
        return pd.DataFrame()

    city_counts = ctx.city_distribution[["city", "poi_count", "count_bucket"]].rename(
        columns={"poi_count": "city_poi_count"}
    )
    df = df.merge(city_counts, left_on="city_group", right_on="city", how="left")
    df["city_poi_count"] = df["city_poi_count"].fillna(0).astype(int)
    df["planning_risk"] = df["city_poi_count"].map(
        lambda count: "Long-tail city" if count < 20 else "Normal city"
    )
    df["tier_color"] = df["operational_tier"].map(lambda tier: TIER_COLORS.get(tier, TIER_COLORS["E"]))

    if len(df) > max_points:
        df = df.sample(max_points, random_state=42)

    return pd.DataFrame(
        {
            "latitude": df["latitude_clean"].astype(float),
            "longitude": df["longitude_clean"].astype(float),
            "poi_name": df["poi_name_clean"].fillna("Unnamed POI").astype(str),
            "city": df["city_group"].astype(str),
            "district": df["district_group"].astype(str),
            "category": df["category_group"].astype(str),
            "route_cluster_id": df["route_cluster_id"].astype(str),
            "tier": df["operational_tier"].astype(str),
            "planning_risk": df["planning_risk"].astype(str),
            "color": df["tier_color"],
        }
    )


def cluster_map_dataframe(ctx: AnalysisContext) -> pd.DataFrame:
    """Return route cluster centroids with planning fields for maps."""

    if ctx.route_clusters.empty:
        return pd.DataFrame()
    df = ctx.route_clusters.dropna(subset=["centroid_latitude", "centroid_longitude"]).copy()
    if df.empty:
        return pd.DataFrame()

    df["latitude"] = df["centroid_latitude"].astype(float)
    df["longitude"] = df["centroid_longitude"].astype(float)
    df["tier"] = df["route_tier"].astype(str)
    df["color"] = df["tier"].map(lambda tier: TIER_COLORS.get(tier, TIER_COLORS["E"]))
    df["radius_m"] = df["poi_count"].map(lambda count: min(2500, max(180, math.sqrt(max(float(count), 1.0)) * 110)))
    df["planning_flag"] = df["tier"].map(
        lambda tier: "Dense launch route" if tier in {"A", "B"} else "Batch / local dispatch" if tier in {"C", "D"} else "Tail or data-risk route"
    )
    return df


def city_planning_dataframe(ctx: AnalysisContext) -> pd.DataFrame:
    """Create an executive city planning table from city and route outputs."""

    if ctx.city_distribution.empty:
        return pd.DataFrame()

    route_by_city = pd.DataFrame()
    if not ctx.route_clusters.empty:
        route_by_city = (
            ctx.route_clusters.groupby("city", dropna=False)
            .agg(
                route_count=("route_cluster_id", "count"),
                collector_days_base=("collector_days_base", "sum"),
                route_dominant_tier=("route_tier", lambda s: s.value_counts().index[0] if len(s) else "E"),
                avg_route_density=("poi_density_per_km2", "mean"),
            )
            .reset_index()
        )

    planning = ctx.city_distribution.merge(route_by_city, on="city", how="left")
    planning["route_count"] = planning["route_count"].fillna(0).astype(int)
    planning["collector_days_base"] = planning["collector_days_base"].fillna(0.0)
    if "dominant_route_tier" not in planning.columns:
        planning["dominant_route_tier"] = pd.NA
    if "route_dominant_tier" in planning.columns:
        planning["dominant_route_tier"] = planning["dominant_route_tier"].fillna(planning["route_dominant_tier"])
    planning["dominant_route_tier"] = planning["dominant_route_tier"].fillna(planning.get("operational_tier", "E"))
    planning["avg_route_density"] = planning["avg_route_density"].fillna(0.0)

    def recommended_wave(row: pd.Series) -> str:
        tier = str(row.get("operational_tier", "E"))
        count = int(row.get("poi_count", 0))
        valid_ratio = float(row.get("valid_coordinate_ratio", 0.0))
        if valid_ratio < 0.60:
            return "Wave 0 - data cleanup"
        if tier in {"A", "B"} and count >= 50:
            return "Wave 1 - dense launch"
        if tier in {"B", "C"} or count >= 20:
            return "Wave 2 - secondary sweep"
        if count >= 10:
            return "Wave 3 - batched tail"
        return "Wave 4 - reprice / combine"

    def execution_mode(row: pd.Series) -> str:
        tier = str(row.get("operational_tier", "E"))
        count = int(row.get("poi_count", 0))
        if tier == "A":
            return "Dedicated city team"
        if tier == "B":
            return "City lead + routed collectors"
        if tier == "C":
            return "Local collector sweep"
        if count >= 10:
            return "Batch with nearby towns"
        return "Hold, combine, or surcharge"

    planning["recommended_wave"] = planning.apply(recommended_wave, axis=1)
    planning["execution_mode"] = planning.apply(execution_mode, axis=1)
    planning["planning_priority"] = (
        planning["poi_count"].astype(float)
        * planning["valid_coordinate_ratio"].astype(float)
        / (1.0 + planning["missing_address_ratio"].astype(float) * 5.0)
    )
    planning = planning.sort_values(["recommended_wave", "planning_priority"], ascending=[True, False])

    cols = [
        "recommended_wave",
        "city",
        "district",
        "poi_count",
        "share_of_total",
        "operational_tier",
        "dominant_route_tier",
        "route_count",
        "collector_days_base",
        "avg_route_density",
        "valid_coordinate_ratio",
        "execution_mode",
    ]
    return select_existing_columns(planning, cols)


def show_pydeck_map(map_df: pd.DataFrame, layers: List[object], tooltip: Dict[str, str]) -> bool:
    """Render a pydeck map when available; return False if fallback is needed."""

    try:
        import pydeck as pdk
    except Exception:
        return False

    if map_df.empty:
        return False

    view_state = pdk.ViewState(
        latitude=float(map_df["latitude"].mean()),
        longitude=float(map_df["longitude"].mean()),
        zoom=map_zoom_for_bounds(map_df),
        pitch=25,
    )
    deck = pdk.Deck(
        layers=layers,
        initial_view_state=view_state,
        tooltip=tooltip,
        map_style="https://basemaps.cartocdn.com/gl/positron-gl-style/style.json",
    )
    st.pydeck_chart(deck, use_container_width=True)
    return True


def show_geography_planning(ctx: AnalysisContext) -> None:
    """Render advanced-but-simple geography and planning visuals."""

    st.subheader("Geography & Planning")
    st.caption(
        "Use these views to decide launch cities, route batching, and which long-tail areas need cleanup or repricing."
    )

    valid_count = int(ctx.working_df["has_valid_coordinates"].sum()) if len(ctx.working_df) else 0
    if valid_count == 0:
        st.warning("No valid coordinates were found, so geography maps cannot be generated.")
        return

    control_cols = st.columns([2, 1])
    with control_cols[0]:
        map_mode = st.selectbox(
            "Map view",
            [
                "POI density heat map",
                "Route cluster planning map",
                "Long-tail risk map",
                "Sample POI point map",
            ],
        )
    with control_cols[1]:
        max_points = st.slider("Max POIs on map", min_value=1000, max_value=10000, value=5000, step=1000)

    point_df = poi_map_dataframe(ctx, max_points=max_points)
    cluster_df = cluster_map_dataframe(ctx)

    if map_mode == "POI density heat map":
        st.caption("Higher columns indicate denser POI zones. Use this to identify walking clusters and launch cities.")
        try:
            import pydeck as pdk

            layer = pdk.Layer(
                "HexagonLayer",
                data=point_df,
                get_position="[longitude, latitude]",
                radius=1200,
                elevation_scale=35,
                elevation_range=[0, 1000],
                extruded=True,
                pickable=True,
                coverage=0.82,
            )
            rendered = show_pydeck_map(point_df, [layer], {"text": "POI density cell"})
        except Exception:
            rendered = False
        if not rendered:
            st.map(point_df[["latitude", "longitude"]], use_container_width=True)

    elif map_mode == "Route cluster planning map":
        st.caption("Each circle is a generated route cluster. Size indicates POI volume; color indicates route tier.")
        if cluster_df.empty:
            st.warning("Route cluster centroids are unavailable.")
        else:
            try:
                import pydeck as pdk

                layer = pdk.Layer(
                    "ScatterplotLayer",
                    data=cluster_df,
                    get_position="[longitude, latitude]",
                    get_fill_color="color",
                    get_radius="radius_m",
                    pickable=True,
                    opacity=0.72,
                    stroked=True,
                    get_line_color=[15, 23, 42, 180],
                    line_width_min_pixels=1,
                )
                tooltip = {
                    "html": "<b>{route_cluster_id}</b><br>{city}<br>Tier {tier}<br>{poi_count} POIs<br>{planning_flag}",
                    "style": {"backgroundColor": "#0F172A", "color": "white"},
                }
                rendered = show_pydeck_map(cluster_df, [layer], tooltip)
            except Exception:
                rendered = False
            if not rendered:
                st.map(cluster_df[["latitude", "longitude"]], use_container_width=True)

    elif map_mode == "Long-tail risk map":
        st.caption("Highlights Tier D/E and low-volume city records that should be batched, cleaned, or repriced.")
        risk_points = point_df[(point_df["tier"].isin(["D", "E"])) | (point_df["planning_risk"] == "Long-tail city")].copy()
        if risk_points.empty:
            st.success("No long-tail risk points found in the sampled map data.")
        else:
            try:
                import pydeck as pdk

                layer = pdk.Layer(
                    "ScatterplotLayer",
                    data=risk_points,
                    get_position="[longitude, latitude]",
                    get_fill_color="color",
                    get_radius=95,
                    pickable=True,
                    opacity=0.7,
                )
                tooltip = {
                    "html": "<b>{poi_name}</b><br>{city}<br>{category}<br>Tier {tier}<br>{planning_risk}",
                    "style": {"backgroundColor": "#0F172A", "color": "white"},
                }
                rendered = show_pydeck_map(risk_points, [layer], tooltip)
            except Exception:
                rendered = False
            if not rendered:
                st.map(risk_points[["latitude", "longitude"]], use_container_width=True)

    else:
        st.caption("Sample of individual POIs, useful for a quick sanity check of coordinate placement.")
        try:
            import pydeck as pdk

            layer = pdk.Layer(
                "ScatterplotLayer",
                data=point_df,
                get_position="[longitude, latitude]",
                get_fill_color="color",
                get_radius=55,
                pickable=True,
                opacity=0.55,
            )
            tooltip = {
                "html": "<b>{poi_name}</b><br>{city}<br>{route_cluster_id}<br>Tier {tier}",
                "style": {"backgroundColor": "#0F172A", "color": "white"},
            }
            rendered = show_pydeck_map(point_df, [layer], tooltip)
        except Exception:
            rendered = False
        if not rendered:
            st.map(point_df[["latitude", "longitude"]], use_container_width=True)

    planning = city_planning_dataframe(ctx)
    if planning.empty:
        return

    st.markdown("**Planning Wave Summary**")
    wave_summary = (
        planning.groupby("recommended_wave", as_index=False)
        .agg(
            cities=("city", "count"),
            poi_count=("poi_count", "sum"),
            collector_days_base=("collector_days_base", "sum"),
        )
        .sort_values("recommended_wave")
    )
    summary_cols = st.columns([1, 1])
    with summary_cols[0]:
        st.bar_chart(wave_summary.set_index("recommended_wave")[["poi_count"]], use_container_width=True)
    with summary_cols[1]:
        st.bar_chart(wave_summary.set_index("recommended_wave")[["collector_days_base"]], use_container_width=True)

    with st.expander("City planning table", expanded=True):
        st.dataframe(planning.head(100), use_container_width=True, height=360)


def show_charts(ctx: AnalysisContext) -> None:
    """Render the simple requested charts with Streamlit-native components."""

    st.subheader("Charts")
    chart_cols = st.columns(2)

    with chart_cols[0]:
        st.caption("Top 20 city distribution")
        if ctx.city_distribution.empty:
            st.write("No city data available.")
        else:
            city_chart = ctx.city_distribution.head(20).set_index("city")[["poi_count"]]
            st.bar_chart(city_chart, use_container_width=True)

    with chart_cols[1]:
        st.caption("Tier POI distribution")
        tier_summary = route_tier_summary(ctx)
        if tier_summary.empty:
            st.write("No route tier data available.")
        else:
            st.bar_chart(tier_summary.set_index("route_tier")[["poi_count"]], use_container_width=True)

    st.caption("Revenue / cost / profit by tier, base case")
    base_by_tier = ctx.scenario_model[ctx.scenario_model["scenario"] == "base"].copy()
    if base_by_tier.empty:
        st.write("No commercial model data available.")
    else:
        revenue_col = f"revenue_{ctx.args.currency.lower()}"
        chart_df = base_by_tier.set_index("tier")[[revenue_col, "total_cost", "gross_margin"]]
        chart_df = chart_df.rename(
            columns={
                revenue_col: f"Revenue ({ctx.args.currency})",
                "total_cost": f"Cost ({ctx.args.currency})",
                "gross_margin": f"Gross profit ({ctx.args.currency})",
            }
        )
        st.bar_chart(chart_df, use_container_width=True)


def show_tables(ctx: AnalysisContext) -> None:
    """Render the requested analytical tables."""

    st.subheader("Tables")
    tab_cities, tab_tail, tab_tiers, tab_routes = st.tabs(
        ["Top Cities", "Long-Tail Summary", "Route Tier Summary", "Route Clusters"]
    )

    with tab_cities:
        cols = [
            "city",
            "poi_count",
            "share_of_total",
            "cumulative_share",
            "valid_coordinate_ratio",
            "count_bucket",
            "operational_tier",
            "dominant_route_tier",
        ]
        st.dataframe(select_existing_columns(ctx.city_distribution, cols).head(50), use_container_width=True)

    with tab_tail:
        st.dataframe(ctx.long_tail_summary, use_container_width=True)

    with tab_tiers:
        st.dataframe(route_tier_summary(ctx), use_container_width=True)

    with tab_routes:
        cols = [
            "route_cluster_id",
            "city",
            "district",
            "poi_count",
            "route_tier",
            "tier_name",
            "centroid_latitude",
            "centroid_longitude",
            "bbox_diagonal_km",
            "poi_density_per_km2",
            "collector_days_base",
            "route_note",
        ]
        st.dataframe(select_existing_columns(ctx.route_clusters, cols), use_container_width=True, height=420)


def select_existing_columns(df: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    """Avoid UI errors when a messy file produces a reduced table."""

    return df[[column for column in columns if column in df.columns]].copy()


def download_bytes(path: Path) -> Optional[bytes]:
    """Read an output file for Streamlit download buttons."""

    if not path.exists():
        return None
    return path.read_bytes()


def outputs_zip(output_dir: Path, filenames: List[str]) -> bytes:
    """Build an in-memory ZIP containing all downloadable outputs."""

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for filename in filenames:
            path = output_dir / filename
            if path.exists():
                archive.write(path, arcname=filename)
    buffer.seek(0)
    return buffer.getvalue()


def show_downloads(ctx: AnalysisContext) -> None:
    """Render individual and ZIP download buttons."""

    st.subheader("Downloads")
    available_files = [filename for filename in REQUIRED_DOWNLOADS if (ctx.output_dir / filename).exists()]
    if not available_files:
        st.warning("No output files were found. Re-run the optimization.")
        return

    st.download_button(
        "Download all outputs as ZIP",
        data=outputs_zip(ctx.output_dir, available_files),
        file_name="poi_optimizer_outputs.zip",
        mime="application/zip",
        use_container_width=True,
    )

    cols = st.columns(2)
    for idx, filename in enumerate(available_files):
        file_bytes = download_bytes(ctx.output_dir / filename)
        if file_bytes is None:
            continue
        mime = "text/csv"
        if filename.endswith(".xlsx"):
            mime = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        elif filename.endswith(".md"):
            mime = "text/markdown"
        cols[idx % 2].download_button(
            label=f"Download {filename}",
            data=file_bytes,
            file_name=filename,
            mime=mime,
            use_container_width=True,
        )


def show_detected_columns(ctx: AnalysisContext) -> None:
    """Show users what the app inferred from their file."""

    with st.expander("Detected columns and file diagnostics"):
        diagnostics = pd.DataFrame(
            [{"Field": key, "Detected source column": ctx.detected_columns.get(key) or "Not detected"} for key in KEY_COLUMNS]
        )
        st.dataframe(diagnostics, use_container_width=True, hide_index=True)
        st.caption(f"Sheet: {ctx.sheet_name or 'N/A'} | Header row: {ctx.header_row if ctx.header_row is not None else 'N/A'} | Cluster engine: {ctx.cluster_engine}")


def main() -> None:
    """Streamlit entry point."""

    configure_page()

    st.title("POI Field Operations Optimizer")
    st.markdown(
        '<p class="small-muted">Upload a POI file and generate route, workforce, QA, long-tail, and margin analysis for real-world field collection.</p>',
        unsafe_allow_html=True,
    )

    settings = sidebar_settings()

    uploaded_file = st.file_uploader(
        "Upload POI file",
        type=["xlsx", "xls", "csv"],
        help="Supported formats: .xlsx, .xls, .csv",
    )

    show_input_guidance()

    run_clicked = st.button("Run POI Optimization", type="primary", use_container_width=True, disabled=uploaded_file is None)

    if run_clicked and uploaded_file is not None:
        try:
            with st.spinner("Analyzing POIs, clustering routes, modeling workforce, and generating outputs..."):
                ctx = run_uploaded_analysis(uploaded_file, settings)
            st.session_state["poi_optimizer_ctx"] = ctx
            st.success("Analysis complete. Dashboard and downloads are ready.")
        except Exception as exc:
            st.session_state.pop("poi_optimizer_ctx", None)
            st.error("The optimizer could not finish this file.")
            st.write(
                "Common causes: unsupported workbook structure, password-protected file, missing readable sheet, or columns that need manual cleanup."
            )
            st.exception(exc)

    ctx = st.session_state.get("poi_optimizer_ctx")
    if ctx is None:
        return

    show_data_quality_warnings(ctx)
    show_detected_columns(ctx)
    show_dashboard_metrics(ctx)
    show_geography_planning(ctx)
    show_charts(ctx)
    show_tables(ctx)
    show_downloads(ctx)


if __name__ == "__main__":
    main()
