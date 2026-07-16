"""Download a small public pedestrian clip for the demo."""
import urllib.request
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
DATA.mkdir(exist_ok=True)

# Small walking-people clips hosted publicly; first one that works wins.
CANDIDATES = [
    ("people-walking.mp4",
     "https://github.com/intel-iot-devkit/sample-videos/raw/master/people-detection.mp4"),
    ("pedestrians.mp4",
     "https://github.com/intel-iot-devkit/sample-videos/raw/master/one-by-one-person-detection.mp4"),
]

for name, url in CANDIDATES:
    dest = DATA / name
    if dest.exists():
        print(f"already have {dest}")
        continue
    try:
        print(f"downloading {url} …")
        urllib.request.urlretrieve(url, dest)
        print(f"saved {dest} ({dest.stat().st_size // 1024} KB)")
    except Exception as exc:
        print(f"failed: {exc}")
