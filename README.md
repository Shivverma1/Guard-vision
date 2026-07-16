# 🛡️ Guard Vision — AI Intrusion Detection for CCTV

Turns conventional CCTV footage into an AI-powered security system: real-time
person tracking, restricted-zone monitoring, instant intrusion alerts with
snapshot evidence, and AI-generated incident reports.

> Traditional CCTV shows you what happened. Guard Vision helps stop it
> before it escalates.

## What it does

| Capability | How |
|---|---|
| Person detection | YOLOv8 (COCO person class), CPU-friendly nano model |
| Multi-person tracking | ByteTrack — stable IDs across frames |
| Restricted zones | Configurable polygon zones (relative coords, any resolution) |
| Intrusion alerts | Debounced zone-entry detection + per-track cooldown, snapshot saved per alert |
| Analytics | Occupancy timeline, unique-visitor count, alert feed |
| AI incident report | Claude-written security report (rule-based fallback works offline) |

## Quickstart (local)

```bash
python -m venv .venv
.venv\Scripts\activate           # Windows
pip install -r requirements.txt

# get demo footage
python scripts/download_sample.py

# run the pipeline on a video
python -m app.pipeline data/people-walking.mp4

# launch the dashboard
streamlit run app/dashboard.py
```

Upload footage in the sidebar, adjust the restricted zone sliders, press
**Run detection**. Alerts appear with snapshots; the annotated video shows
zones, tracks, and intruder highlights.

To enable LLM incident reports, set `ANTHROPIC_API_KEY` in your environment.

## Deploy to Google Cloud Run

```bash
gcloud run deploy guard-vision \
  --source . \
  --region asia-south1 \
  --memory 2Gi --cpu 2 \
  --allow-unauthenticated
```

## Architecture

```
video ──▶ YOLOv8 detect ──▶ ByteTrack IDs ──▶ zone test (foot point)
                                                  │
                            debounce + cooldown ──┤
                                                  ▼
        annotated.mp4  ◀──  overlay render   alert events + snapshots
        stats.json     ◀──  per-frame counts       │
                                                   ▼
                Streamlit dashboard  ◀──  Claude incident report
```

Key design choices:

- **Foot-point zone test** — a person's bottom-center, not bbox overlap, so
  someone walking *behind* a zone doesn't false-alert.
- **Debounce + cooldown** — a track must be inside a zone for N consecutive
  frames to alert (kills detector flicker), and re-alerts only after leaving
  for a cooldown period (no alert spam).
- **Relative zone coords** — zones defined in 0..1 space work on any camera
  resolution unchanged.
- **Graceful LLM degradation** — the incident report falls back to a
  rule-based summary when no API key is present, so the demo always works.
