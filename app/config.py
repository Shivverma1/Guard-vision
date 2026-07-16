"""Central configuration for Guard Vision."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "output"
SNAPSHOT_DIR = OUTPUT_DIR / "snapshots"

# Detection
MODEL_NAME = "yolov8n.pt"          # nano model: fast enough for CPU
PERSON_CLASS_ID = 0                # COCO class id for "person"
CONF_THRESHOLD = 0.35
TRACKER_CONFIG = "bytetrack.yaml"  # ships with ultralytics

# Alerting
# A track must stay inside a restricted zone this many consecutive frames
# before an alert fires (debounce against detector flicker).
INTRUSION_MIN_FRAMES = 5
# Re-alert for the same track only after this many frames outside the zone.
ALERT_COOLDOWN_FRAMES = 90

# Zones are defined as polygons in *relative* coordinates (0..1) so they
# work at any video resolution. Edited from the dashboard or zones.json.
DEFAULT_ZONES = [
    {
        "name": "Restricted Area",
        "color": [0, 0, 255],
        "points": [[0.55, 0.25], [0.95, 0.25], [0.95, 0.95], [0.55, 0.95]],
    }
]

ZONES_FILE = OUTPUT_DIR / "zones.json"
EVENTS_FILE = OUTPUT_DIR / "events.json"
STATS_FILE = OUTPUT_DIR / "stats.json"
ANNOTATED_VIDEO = OUTPUT_DIR / "annotated.mp4"
