import pathlib

import numpy as np
import pandas as pd
import streamlit as st
import altair as alt

# -------------------------------------------------------------------
# 🔧 CONFIG – EDIT THESE PATHS / FILENAMES TO MATCH YOUR CSV EXPORTS
# -------------------------------------------------------------------
DATA_DIR = pathlib.Path(__file__).parent

# Inventory policy per city
INVENTORY_CSV = DATA_DIR / "city_newsvendor_policy.csv"

# Cluster forecast accuracy
FORECAST_CLUSTER_CSV = DATA_DIR / "cluster_wise_forecast_accuracy.csv"

# Inventory tradeoff curve
TRADEOFF_CSV = DATA_DIR / "inventory_tradeoff_curve.csv"

# -------------------------------------------------------------------
# 🔁 LOADERS
# -------------------------------------------------------------------
@st.cache_data
def load_inventory():
    df = pd.read_csv(INVENTORY_CSV)
    # standardise some expected column names if needed
    rename_map = {
        "city": "city_id",
        "forecast": "forecast_mean",
        "Q_opt": "Q_opt_newsvendor",
        "s_point": "s_reorder_point",
        "S_point": "S_base_stock",
    }
    for old, new in rename_map.items():
        if old in df.columns and new not in df.columns:
            df = df.rename(columns={old: new})
    return df


@st.cache_data
def load_forecast_clusters():
    try:
        df = pd.read_csv(FORECAST_CLUSTER_CSV)
    except FileNotFoundError:
        return None
    return df


# -------------------------------------------------------------------
# 📈 SIMPLE SCENARIO ENGINE
#   Uses the effect sizes you reported in the poster:
#   - Promo baseline lift ~29%
#   - Medium/low stores ~40% lift, high-demand ~19%
#   - Warm weather +11.3pp, rain +2.5pp (we compress into one slider)
#   - Holidays slightly negative on average
# -------------------------------------------------------------------
def compute_adjusted_demand(
    baseline,
    promo_intensity,
    weather_severity,
    holiday_week,
    demand_segment,
):
    """
    baseline: float, baseline weekly demand
    promo_intensity: 0–2 (0 = no promo, 1 = typical, 2 = heavy)
    weather_severity: -2–2 (neg = bad weather, pos = favorable)
    holiday_week: bool
    demand_segment: 'High', 'Medium', 'Low'
    """

    segment_lifts = {
    "High": 0.148,
    "Medium": 0.297,
    "Low": 0.217,  # not significantly different from High; using population estimate
    }
    base_lift = segment_lifts.get(demand_segment, 0.217)

    # promo slider: 0 → no promo (0 lift), 1 → base_lift, 2 → ~2x base_lift
    promo_mult = 1 + base_lift * promo_intensity

    # weather: we squash warm/rain effects into one slider
    # weather_severity ∈ [-2,2]
    # +2 ≈ strong warm/rain → +13.8pp (11.3 + 2.5)
    # -2 ≈ very bad conditions → -10% (rough heuristic)
    if weather_severity >= 0:
        weather_mult = 1 + 0.069 * weather_severity  # 2 * 6.9pp ≈ 13.8pp
    else:
        weather_mult = 1 + 0.05 * weather_severity   # -10% at -2

    # holidays: on average your EDA showed lower per-row sales on holidays
    holiday_mult = 0.9 if holiday_week else 1.0

    adjusted = baseline * promo_mult * weather_mult * holiday_mult
    return adjusted


def build_inventory_tradeoff_curve(demand, q_star, h=1.0, p=5.0):
    """
    Simple Newsvendor trade-off curve:
    vary order quantity around q_star and compute holding vs stockout cost
    """
    factors = np.linspace(0.7, 1.3, 25)
    q_vals = q_star * factors

    # expected overage (inventory left) and underage (lost sales) in a toy way
    overage = np.maximum(q_vals - demand, 0.0)
    underage = np.maximum(demand - q_vals, 0.0)

    holding_cost = h * overage
    stockout_cost = p * underage
    total_cost = holding_cost + stockout_cost

    df = pd.DataFrame(
        {
            "Order Qty": q_vals,
            "Holding cost": holding_cost,
            "Stockout cost": stockout_cost,
            "Total cost": total_cost,
        }
    )
    return df


# -------------------------------------------------------------------
# 🌐 APP
# -------------------------------------------------------------------
def main():
    st.set_page_config(
        page_title="Retail Demand Scenario Simulator",
        layout="wide",
    )
    st.markdown(
    """
    <style>
    h1 { margin-bottom: -0.5rem; }
    </style>
    """,
    unsafe_allow_html=True,
    )

    st.title("Demand & Inventory Scenario Simulator")
    st.write(
    "Interactive **what-if** tool built on the causal, forecasting, and inventory "
    "models from our capstone. The promotion effect (21.7% lift, 95% CI 19.8-23.5%) is "
    "a Difference-in-Differences estimate controlling for city and day-of-week effects "
    "(p < 0.001). Weather and holiday effects are illustrative estimates for directional "
    "intuition only."
   )

    inv = load_inventory()
    cluster_err = load_forecast_clusters()

    if inv is None or inv.empty:
        st.error(
            f"Could not load inventory CSV at `{INVENTORY_CSV}`. "
            "Check the path / filename at the top of `app.py`."
        )
        return

    # ------------------------------------------------------------------
    # SIDEBAR CONTROLS
    # ------------------------------------------------------------------
    st.sidebar.header("Scenario Controls")

    city_ids = sorted(inv["city_id"].unique().astype(int))
    city_id = st.sidebar.selectbox(
                                    "Region",
                                    city_ids,
                                    format_func=lambda x: f"Region {x}"
                                )

    demand_segment = st.sidebar.selectbox(
        "Demand segment",
        ["High", "Medium", "Low"],
        help="Matches the store clusters from the analysis.",
    )
    st.sidebar.caption("Promo lift varies by segment: High 14.8%, Medium 29.7%, Low 21.7% (Low not statistically distinguishable from High; population estimate used).")

    promo_intensity = st.sidebar.slider(
        "Promotion intensity",
        min_value=0.0,
        max_value=2.0,
        value=1.0,
        step=0.1,
    )
    st.sidebar.caption("0 = no promo · 1 = typical promo · 2 = heavy multi-channel campaign")

    weather_severity = st.sidebar.slider(
          "Weather severity",
           min_value=-2.0,
           max_value=2.0,
           value=0.0,
           step=0.1,
        )
    st.sidebar.caption("−2 = unfavorable (cold/severe rain) · 0 = average · +2 = favorable (warm + rain)")

    holiday_week = st.sidebar.checkbox(
        "Holiday week", value=False, help="Tick to simulate a week with major holidays."
    )

    st.sidebar.caption(
        "Scenario engine uses our estimated promo, weather, and holiday effects. "
        "Numbers are approximate and meant for intuition, not exact budgeting."
    )

    # ------------------------------------------------------------------
    # DATA FOR SELECTED CITY
    # ------------------------------------------------------------------
    row = inv[inv["city_id"] == city_id].iloc[0]

    baseline_weekly = float(
        row["weekly_demand_units"] if "weekly_demand_units" in row else row["forecast_mean"]
    )
    q_star = float(row["Q_opt_newsvendor"])
    s_point = float(row["s_reorder_point"])
    S_point = float(row["S_base_stock"])

    adjusted_weekly = compute_adjusted_demand(
        baseline=baseline_weekly,
        promo_intensity=promo_intensity,
        weather_severity=weather_severity,
        holiday_week=holiday_week,
        demand_segment=demand_segment,
    )

    # ------------------------------------------------------------------
    # LAYOUT
    # ------------------------------------------------------------------
    col1, col2 = st.columns([1.2, 1.0])

    # === LEFT: Adjusted forecast line + high-level KPIs ===
    with col1:
        st.subheader("Adjusted Forecast — Baseline vs Scenario")

        horizon_weeks = np.arange(1, 9)  # 8-week horizon just to show a line
        baseline_series = np.full_like(horizon_weeks, baseline_weekly, dtype=float)
        adjusted_series = np.full_like(horizon_weeks, adjusted_weekly, dtype=float)

        df_forecast = pd.DataFrame(
            {
                "Week": np.concatenate([horizon_weeks, horizon_weeks]),
                "Demand": np.concatenate([baseline_series, adjusted_series]),
                "Scenario": ["Baseline"] * len(horizon_weeks)
                + ["Adjusted"] * len(horizon_weeks),
            }
        )

        chart = (
            alt.Chart(df_forecast)
            .mark_line(point=True)
            .encode(
                x="Week:O",
                y="Demand:Q",
                color="Scenario:N",
            )
            .properties(height=350)
        )
        st.altair_chart(chart, use_container_width=True)

        # KPIs
        delta_units = adjusted_weekly - baseline_weekly
        delta_pct = (delta_units / baseline_weekly * 100) if baseline_weekly > 0 else 0

        kcol1, kcol2 = st.columns(2)
        kcol1.metric("Baseline demand", f"{baseline_weekly/1000:.0f}K")
        kcol2.metric("Scenario demand", f"{adjusted_weekly/1000:.0f}K", f"{delta_units/1000:+.0f}K ({delta_pct:+.0f}%)")

    # === RIGHT: Inventory trade-off + (s,S) table ===
    with col2:
        st.subheader("Inventory Trade-Off Analysis")
        st.caption("How much to order to balance the cost of having too much stock vs. too little.")
        df_tradeoff = build_inventory_tradeoff_curve(
            demand=adjusted_weekly, q_star=q_star
        )

        base_chart = (
            alt.Chart(df_tradeoff.melt(
                id_vars=["Order Qty"],
                value_vars=["Holding cost", "Stockout cost", "Total cost"],
                var_name="Cost type",
                value_name="Cost",
            ))
            .mark_line()
            .encode(
    x=alt.X("Order Qty:Q"),
    y=alt.Y(
        "Cost:Q",
        scale=alt.Scale(domainMin=0, nice=True),
        title="Cost ($)"
    ),
    color="Cost type:N",
)
            .properties(height=280)
        )

        st.altair_chart(base_chart, use_container_width=True)

        st.caption(
            "We vary the order quantity around the analytical Newsvendor optimum (Q*). "
            "The curve illustrates the trade-off between over-stocking (holding cost) "
            "and under-stocking (lost sales)."
        )

    st.subheader("(s, S) Policy Recommendation")
    st.caption(
            "**Reorder point (s):** inventory level that triggers a new order.  \n"
            "**Base stock (S):** target inventory level after restocking.   \n"
            "**Optimal order (Q\*):** how many units to order each time.  \n"
        )

    scale = adjusted_weekly / baseline_weekly if baseline_weekly > 0 else 1.0
    rec_s = round(s_point * scale)
    rec_S = round(S_point * scale)
    rec_Q = round(q_star * scale)

    policy_table = pd.DataFrame(
      {
        "Policy": ["Current", "Scenario-adjusted"],
        "Reorder point s": [f"{round(s_point):,}", f"{rec_s:,}"],
        "Base stock S": [f"{round(S_point):,}", f"{rec_S:,}"],
        "Optimal order Q*": [f"{round(q_star):,}", f"{rec_Q:,}"],
        "Weekly demand": [f"{round(baseline_weekly):,}", f"{round(adjusted_weekly):,}"],
       }
    )
    st.table(policy_table)

    # ------------------------------------------------------------------
    # OPTIONAL: Cluster-wise forecast error summary
    # ------------------------------------------------------------------
    if cluster_err is not None and not cluster_err.empty:
        st.markdown("---")
        st.subheader("Forecast Accuracy by Demand Cluster")
        st.caption(
                   "How reliable our demand predictions are for each customer segment. "
                   "Lower values (MAPE, RMSE) mean more accurate forecasts — this section is for "
                   "technical reference and isn't required to use the scenario tool above."
                   )
        st.info("A MAPE under 10% is generally considered a strong forecast in retail demand planning.")

        # Try to standardise expected column names
        ren = {}
        if "cluster" in cluster_err.columns and "cluster_label" not in cluster_err.columns:
            ren["cluster"] = "cluster_label"
        if "Cluster" in cluster_err.columns and "cluster_label" not in cluster_err.columns:
            ren["Cluster"] = "cluster_label"
        cluster_err = cluster_err.rename(columns=ren)

        cluster_err["MAPE"] = cluster_err["MAPE"].apply(lambda x: f"{x:.1f}%")
        cluster_err["RMSE"] = cluster_err["RMSE"].apply(lambda x: f"{x:,.0f} units")
        st.dataframe(cluster_err)

        st.caption(
            "These diagnostics support using different forecasting models for high- vs. low-demand segments."
        )

    st.markdown("---")
    st.info(
       "Scenario logic is derived from the causal and forecasting analyses "
       "(promo lift: 14.8-29.7% by segment, DiD-estimated with city/day-of-week controls). "
       "This dashboard is meant for **intuition and communication**, not precise budgeting."
       )


if __name__ == "__main__":
    main()
