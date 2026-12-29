"""
Live Store Intelligence Dashboard (Streamlit)

Displays:
  - Live visitor count + conversion rate (auto-refreshes every 5s)
  - Queue depth indicator
  - Conversion funnel chart
  - Zone heatmap
  - Active anomalies
  - Event replay control

Run:
  streamlit run dashboard/streamlit_app.py
"""

from __future__ import annotations

import os
import sys
import time
from datetime import datetime

import httpx
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

API_BASE = os.getenv("API_BASE_URL", "http://localhost:8000")
STORE_ID = os.getenv("STORE_ID", "STORE_BLR_002")
REFRESH_INTERVAL = 5  # seconds

st.set_page_config(
    page_title="Apex Store Intelligence",
    page_icon="🛍️",
    layout="wide",
)

# ---------------------------------------------------------------------------
# API helpers
# ---------------------------------------------------------------------------

@st.cache_data(ttl=REFRESH_INTERVAL)
def fetch_metrics(store_id: str, window_hours: int = 24) -> dict:
    try:
        r = httpx.get(f"{API_BASE}/stores/{store_id}/metrics",
                      params={"window_hours": window_hours}, timeout=5)
        return r.json() if r.status_code == 200 else {}
    except Exception:
        return {}


@st.cache_data(ttl=REFRESH_INTERVAL)
def fetch_funnel(store_id: str) -> dict:
    try:
        r = httpx.get(f"{API_BASE}/stores/{store_id}/funnel", timeout=5)
        return r.json() if r.status_code == 200 else {}
    except Exception:
        return {}


@st.cache_data(ttl=REFRESH_INTERVAL)
def fetch_heatmap(store_id: str) -> dict:
    try:
        r = httpx.get(f"{API_BASE}/stores/{store_id}/heatmap", timeout=5)
        return r.json() if r.status_code == 200 else {}
    except Exception:
        return {}


@st.cache_data(ttl=REFRESH_INTERVAL)
def fetch_anomalies(store_id: str) -> dict:
    try:
        r = httpx.get(f"{API_BASE}/stores/{store_id}/anomalies", timeout=5)
        return r.json() if r.status_code == 200 else {}
    except Exception:
        return {}


@st.cache_data(ttl=REFRESH_INTERVAL)
def fetch_health() -> dict:
    try:
        r = httpx.get(f"{API_BASE}/health", timeout=5)
        return r.json() if r.status_code == 200 else {}
    except Exception:
        return {}


# ---------------------------------------------------------------------------
# Sidebar controls (evaluated before header so STORE_ID is up to date)
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("Controls")
    window_hours = st.selectbox("Time Window", [1, 4, 8, 24, 48, 168], index=3,
                                format_func=lambda x: f"Last {x}h")
    store_id_input = st.text_input("Store ID", value=STORE_ID)
    if store_id_input != STORE_ID:
        STORE_ID = store_id_input

    st.divider()
    st.subheader("Event Replay")
    replay_file = st.text_input("Events JSONL path", value="output_events/STORE_BLR_002_events.jsonl")
    replay_speed = st.slider("Replay speed", 1.0, 100.0, 10.0, step=1.0)
    if st.button("▶ Start Replay (background)"):
        import subprocess
        subprocess.Popen(
            [sys.executable, "pipeline/replay_events.py",
             "--file", replay_file,
             "--api-url", API_BASE,
             "--realtime",
             "--speed", str(replay_speed),
             "--store-id", STORE_ID],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        st.success("Replay started in background")

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------

st.title("🛍️ Apex Retail — Store Intelligence")
st.caption(f"Store: **{STORE_ID}** | API: `{API_BASE}` | Auto-refreshes every {REFRESH_INTERVAL}s")

# ---------------------------------------------------------------------------
# Health indicator
# ---------------------------------------------------------------------------

health = fetch_health()
if health:
    db_ok = health.get("database") == "connected"
    feed_statuses = health.get("store_feeds", [])
    store_feed = next((f for f in feed_statuses if f["store_id"] == STORE_ID), None)

    cols = st.columns(4)
    cols[0].metric("API Status", health.get("status", "unknown").upper())
    cols[1].metric("Database", "✅ Connected" if db_ok else "❌ Down")
    if store_feed:
        lag = store_feed.get("lag_seconds")
        lag_str = f"{lag:.0f}s" if lag is not None else "N/A"
        cols[2].metric("Feed Lag", lag_str,
                       delta="STALE" if store_feed.get("status") == "STALE" else None,
                       delta_color="inverse")
        cols[3].metric("Feed Status", store_feed.get("status", "UNKNOWN"))
else:
    st.warning("⚠️ Cannot reach API at " + API_BASE)

st.divider()

# ---------------------------------------------------------------------------
# Key Metrics Row
# ---------------------------------------------------------------------------

metrics = fetch_metrics(STORE_ID, window_hours)

if metrics:
    m1, m2, m3, m4, m5 = st.columns(5)

    m1.metric(
        "👥 Unique Visitors",
        metrics.get("unique_visitors", 0),
        help="Distinct customers (staff excluded)"
    )
    conv_rate = metrics.get("conversion_rate", 0)
    m2.metric(
        "🛒 Conversion Rate",
        f"{conv_rate:.1%}",
        help="Visitors who purchased / total visitors"
    )
    avg_dwell = metrics.get("avg_dwell_ms", 0) / 1000 / 60  # ms → minutes
    m3.metric(
        "⏱ Avg Dwell",
        f"{avg_dwell:.1f} min",
        help="Average time spent in store"
    )
    m4.metric(
        "🧾 Queue Depth",
        metrics.get("current_queue_depth", 0),
        help="Current estimated billing queue"
    )
    abandon_rate = metrics.get("abandonment_rate", 0)
    m5.metric(
        "🚶 Abandon Rate",
        f"{abandon_rate:.1%}",
        help="Billing zone visitors who left without purchase"
    )
else:
    st.info("No metrics data yet. Run the detection pipeline or replay events.")

st.divider()

# ---------------------------------------------------------------------------
# Funnel + Heatmap (side by side)
# ---------------------------------------------------------------------------

col_funnel, col_heatmap = st.columns(2)

with col_funnel:
    st.subheader("📊 Conversion Funnel")
    funnel_data = fetch_funnel(STORE_ID)
    stages = funnel_data.get("stages", [])
    if stages:
        df_funnel = pd.DataFrame(stages)
        fig = go.Figure(go.Funnel(
            y=df_funnel["stage"],
            x=df_funnel["count"],
            textinfo="value+percent previous",
            marker=dict(color=["#7C3AED", "#9D5CF5", "#B983FF", "#D4ADFF"]),
        ))
        fig.update_layout(
            margin=dict(l=0, r=0, t=10, b=0),
            height=320,
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(size=13),
        )
        st.plotly_chart(fig, use_container_width=True)
        if funnel_data.get("note"):
            st.caption(funnel_data["note"])
    else:
        st.caption("No funnel data yet.")

with col_heatmap:
    st.subheader("🗺️ Zone Heatmap")
    heatmap_data = fetch_heatmap(STORE_ID)
    zones = heatmap_data.get("zones", [])
    if zones:
        confidence = heatmap_data.get("data_confidence", "LOW")
        if confidence == "LOW":
            st.caption("⚠️ Low data confidence (< 20 sessions)")

        df_heat = pd.DataFrame(zones)
        fig = px.bar(
            df_heat.sort_values("normalized_score", ascending=True),
            x="normalized_score",
            y="zone_id",
            orientation="h",
            color="normalized_score",
            color_continuous_scale="Purples",
            labels={"normalized_score": "Score (0-100)", "zone_id": "Zone"},
            hover_data=["visit_count", "avg_dwell_ms"],
        )
        fig.update_layout(
            margin=dict(l=0, r=0, t=10, b=0),
            height=320,
            coloraxis_showscale=False,
            paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.caption("No heatmap data yet.")

st.divider()

# ---------------------------------------------------------------------------
# Anomalies
# ---------------------------------------------------------------------------

st.subheader("🚨 Active Anomalies")
anomaly_data = fetch_anomalies(STORE_ID)
anomalies = anomaly_data.get("active_anomalies", [])

if anomalies:
    severity_icon = {"CRITICAL": "🔴", "WARN": "🟡", "INFO": "🔵"}
    for a in anomalies:
        icon = severity_icon.get(a.get("severity", "INFO"), "⚪")
        with st.expander(
            f"{icon} [{a.get('severity')}] {a.get('anomaly_type')} — "
            f"{a.get('detected_at', '')[:19]}",
            expanded=a.get("severity") == "CRITICAL",
        ):
            st.write(a.get("description"))
            st.info(f"💡 **Suggested Action:** {a.get('suggested_action')}")
else:
    st.success("✅ No active anomalies")

st.divider()

# ---------------------------------------------------------------------------
# Zone Dwell Table
# ---------------------------------------------------------------------------

if metrics and metrics.get("zone_dwell"):
    st.subheader("📍 Zone Dwell Breakdown")
    df_zone = pd.DataFrame(metrics["zone_dwell"])
    df_zone["avg_dwell_min"] = (df_zone["avg_dwell_ms"] / 60000).round(2)
    df_zone = df_zone.rename(columns={
        "zone_id": "Zone",
        "visit_count": "Visits",
        "avg_dwell_min": "Avg Dwell (min)",
    })[["Zone", "Visits", "Avg Dwell (min)"]]
    st.dataframe(df_zone, use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------------
# Auto-refresh
# ---------------------------------------------------------------------------

st.caption(f"Last updated: {datetime.now().strftime('%H:%M:%S')}")

# Streamlit auto-rerun via fragment or sleep
time.sleep(REFRESH_INTERVAL)
st.rerun()
