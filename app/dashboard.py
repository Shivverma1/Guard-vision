"""Guard Vision AI — Streamlit dashboard.

Run:  streamlit run app/dashboard.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import config                      # noqa: E402
from app.insights import generate_report    # noqa: E402
from app.zones import load_zones, save_zones  # noqa: E402

st.set_page_config(page_title="Guard Vision", page_icon="🛡️", layout="wide")

st.title("🛡️ Guard Vision — AI Intrusion Detection")
st.caption(
    "Turns conventional CCTV footage into real-time intrusion alerts: "
    "person tracking (YOLOv8 + ByteTrack), restricted-zone monitoring, "
    "and AI-generated incident reports."
)

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Run analysis")
    uploaded = st.file_uploader("Upload CCTV footage", type=["mp4", "avi", "mov", "mkv"])
    max_frames = st.number_input(
        "Max frames (0 = all)", min_value=0, value=0, step=100,
        help="Limit frames for a faster demo run on CPU",
    )

    st.subheader("Restricted zone")
    zones_raw = (
        json.loads(config.ZONES_FILE.read_text())
        if config.ZONES_FILE.exists()
        else config.DEFAULT_ZONES
    )
    z0 = zones_raw[0]
    name = st.text_input("Zone name", z0["name"])
    c1, c2 = st.columns(2)
    left = c1.slider("Left", 0.0, 1.0, float(z0["points"][0][0]), 0.05)
    top = c2.slider("Top", 0.0, 1.0, float(z0["points"][0][1]), 0.05)
    right = c1.slider("Right", 0.0, 1.0, float(z0["points"][1][0]), 0.05)
    bottom = c2.slider("Bottom", 0.0, 1.0, float(z0["points"][2][1]), 0.05)
    if st.button("Save zone"):
        save_zones([{
            "name": name,
            "color": [0, 0, 255],
            "points": [[left, top], [right, top], [right, bottom], [left, bottom]],
        }])
        st.success("Zone saved — rerun analysis to apply.")

    run = st.button("▶ Run detection", type="primary", disabled=uploaded is None)

if run and uploaded is not None:
    video_file = config.DATA_DIR / uploaded.name
    video_file.parent.mkdir(parents=True, exist_ok=True)
    video_file.write_bytes(uploaded.getbuffer())

    from app.pipeline import process_video

    bar = st.progress(0.0, "Analyzing footage…")
    process_video(
        video_file,
        zones=load_zones(),
        progress_cb=lambda p: bar.progress(p, f"Analyzing footage… {int(p * 100)}%"),
        max_frames=max_frames or None,
    )
    bar.progress(1.0, "Done")
    st.rerun()

# ---------------------------------------------------------------- results
if not config.STATS_FILE.exists():
    st.info("Upload a video in the sidebar and press **Run detection** to start.")
    st.stop()

stats = json.loads(config.STATS_FILE.read_text())
events = json.loads(config.EVENTS_FILE.read_text()) if config.EVENTS_FILE.exists() else []

m1, m2, m3, m4 = st.columns(4)
m1.metric("Footage analyzed", f"{stats['duration_s']} s")
m2.metric("Unique people tracked", stats["unique_people"])
m3.metric("Intrusion alerts", stats["total_alerts"])
m4.metric("Processing time", f"{stats['processing_seconds']} s")

left_col, right_col = st.columns([3, 2])

with left_col:
    st.subheader("Annotated footage")
    if config.ANNOTATED_VIDEO.exists():
        st.video(str(config.ANNOTATED_VIDEO))

    st.subheader("Occupancy over time")
    df = pd.DataFrame(stats["per_frame"])
    if not df.empty:
        fig = px.area(
            df, x="time_s", y=["people", "intruders"],
            labels={"time_s": "time (s)", "value": "count"},
            color_discrete_map={"people": "#4caf7d", "intruders": "#e5484d"},
        )
        fig.update_layout(height=280, margin=dict(l=0, r=0, t=10, b=0),
                          legend_title_text="")
        st.plotly_chart(fig, use_container_width=True)

with right_col:
    st.subheader("🚨 Alert feed")
    if not events:
        st.success("No intrusions detected.")
    for e in reversed(events[-12:]):
        with st.container(border=True):
            cols = st.columns([1, 2])
            snap = config.SNAPSHOT_DIR / e["snapshot"]
            if snap.exists():
                cols[0].image(str(snap), use_container_width=True)
            cols[1].markdown(
                f"**{e['zone']}**  \n"
                f"t = {e['time_s']}s · track #{e['track_id']}"
            )

st.divider()
st.subheader("📋 AI incident report")
if st.button("Generate report"):
    with st.spinner("Writing report…"):
        st.session_state["report"] = generate_report()
if "report" in st.session_state:
    st.markdown(st.session_state["report"])
