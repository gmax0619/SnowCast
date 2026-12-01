import plotly.graph_objects as go
import streamlit as st
from data_engine import build_summary_payload, fetch_forecast, fetch_historical_baseline
from llm_analyst import find_llama_server_port, generate_forecast_brief

st.set_page_config(page_title="Berthoud Pass Snow Intelligence", page_icon="❄️", layout="wide")

st.title("❄️ Berthoud Pass (11,307 ft) — Snow & Historical Forecast")
st.caption("Elevation-corrected multi-model forecast paired with 30-year ERA5 historical context & local LLM synthesis.")

# Sidebar controls
with st.sidebar:
    st.header("Local LLM Settings")
    detected_port = find_llama_server_port()
    st.write(f"Detected `llama-server` port: **{detected_port or 'Not found'}**")
    manual_port = st.number_input(
        "Override Port (0 = auto-detect)", min_value=0, max_value=65535, value=0, step=1
    )
    if st.button("🔄 Refresh Weather Data"):
        st.cache_data.clear()


@st.cache_data(ttl=1800)
def load_all_weather_data():
    df_forecast = fetch_forecast()
    hist_stats = fetch_historical_baseline(days_ahead=7)
    summary = build_summary_payload(df_forecast, hist_stats)
    return df_forecast, hist_stats, summary


with st.spinner("Fetching Berthoud Pass models & 30-year historical baseline..."):
    df, hist, summary = load_all_weather_data()

# --- Top Row: KPI Metrics ---
col1, col2, col3, col4 = st.columns(4)
col1.metric(
    "7-Day Snow Range (GFS / ECMWF)",
    f"{summary['snow_range_in']}\"",
    f"GFS: {summary['gfs_snow_in']}\" | ECMWF: {summary['ecmwf_snow_in']}\"",
)
col2.metric(
    "Avg Snow Ratio (Quality)",
    summary["avg_snow_to_liquid_ratio"],
    f"Storm Temp: {summary['avg_storm_temp_f']}°F",
)
col3.metric(
    "30-Yr Moisture Rank",
    f"{summary['historical_swe_percentile']}th Percentile",
    f"Forecast: {summary['forecast_avg_swe_in']}\" vs Median: {summary['historical_30yr_median_swe_in']}\" SWE",
)
col4.metric(
    "Peak Ridge Wind",
    f"{summary['peak_wind_mph']} mph",
    "Watch wind loading above treeline",
)

# --- Middle Section: Local LLM Forecaster Briefing ---
st.subheader("🧠 Local Forecaster Briefing (Llama 3.2)")
port_to_use = int(manual_port) if manual_port > 0 else None

if "briefing" not in st.session_state or st.button("✨ Regenerate AI Briefing"):
    with st.spinner("Synthesizing forecast with local Llama 3.2..."):
        st.session_state["briefing"] = generate_forecast_brief(summary, manual_port=port_to_use)

st.info(st.session_state["briefing"])

# --- Bottom Section: Interactive Charts ---
chart_col1, chart_col2 = st.columns([2, 1])

with chart_col1:
    st.subheader("Hourly Snowfall Spread: GFS vs. ECMWF")
    fig_snow = go.Figure()
    fig_snow.add_trace(
        go.Bar(
            x=df["time"],
            y=df["GFS_snow_in"],
            name="GFS Snow (in/hr)",
            marker_color="#1f77b4",
            opacity=0.75,
        )
    )
    fig_snow.add_trace(
        go.Bar(
            x=df["time"],
            y=df["ECMWF_snow_in"],
            name="ECMWF Snow (in/hr)",
            marker_color="#2ca02c",
            opacity=0.75,
        )
    )
    fig_snow.update_layout(
        barmode="group",
        xaxis_title="Date / Time (Mountain Time)",
        yaxis_title="Snowfall (inches / hr)",
        height=380,
        margin=dict(l=20, r=20, t=30, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_snow, use_container_width=True)

with chart_col2:
    st.subheader("30-Year Historical SWE Context")
    fig_hist = go.Figure()
    fig_hist.add_trace(
        go.Box(
            y=hist["history_swe_list"],
            name="1995–2025 (Same Week)",
            boxpoints="all",
            jitter=0.35,
            pointpos=-1.6,
            marker_color="#636efa",
        )
    )
    fig_hist.add_hline(
        y=summary["forecast_avg_swe_in"],
        line_dash="dash",
        line_color="#ef553b",
        annotation_text=f"This Week Forecast ({summary['forecast_avg_swe_in']}\")",
        annotation_position="top left",
    )
    fig_hist.update_layout(
        yaxis_title="7-Day Water Equivalent (SWE Inches)",
        height=380,
        margin=dict(l=20, r=20, t=30, b=20),
        showlegend=False,
    )
    st.plotly_chart(fig_hist, use_container_width=True)

with st.expander("Inspect Raw Summary JSON Sent to LLM"):
    st.json(summary)