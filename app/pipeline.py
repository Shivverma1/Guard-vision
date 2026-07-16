"""Guard Vision core pipeline: person detection + tracking + intrusion alerts.

Processes a video file, tracks every person with YOLOv8 + ByteTrack, tests
each track's foot point against restricted zones, and emits alert events
with snapshot frames. Writes an annotated video plus JSON event/stat files
consumed by the dashboard.
"""
from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from . import config
from .zones import Zone, load_zones


def _foot_point(box: np.ndarray) -> tuple[float, float]:
    """Bottom-center of a bbox — where the person stands."""
    x1, y1, x2, y2 = box
    return (float(x1 + x2) / 2, float(y2))


def process_video(
    video_path: str | Path,
    zones: list[Zone] | None = None,
    progress_cb=None,
    max_frames: int | None = None,
) -> dict:
    video_path = Path(video_path)
    zones = zones or load_zones()
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    config.SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)

    model = YOLO(config.MODEL_NAME)

    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if max_frames:
        total = min(total, max_frames)

    writer = cv2.VideoWriter(
        str(config.ANNOTATED_VIDEO),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    events: list[dict] = []
    # per-track state for debounce/cooldown
    inside_streak: dict[tuple[int, str], int] = defaultdict(int)
    outside_streak: dict[tuple[int, str], int] = defaultdict(int)
    alerted: set[tuple[int, str]] = set()
    seen_ids: set[int] = set()
    per_frame_counts: list[dict] = []

    t0 = time.time()
    frame_idx = 0

    results = model.track(
        source=str(video_path),
        stream=True,
        persist=True,
        tracker=config.TRACKER_CONFIG,
        classes=[config.PERSON_CLASS_ID],
        conf=config.CONF_THRESHOLD,
        verbose=False,
    )

    for result in results:
        if max_frames and frame_idx >= max_frames:
            break
        frame = result.orig_img.copy()

        # draw zones
        overlay = frame.copy()
        for z in zones:
            poly = z.polygon_px(width, height)
            cv2.fillPoly(overlay, [poly], z.color)
            cv2.polylines(frame, [poly], True, z.color, 2)
            cv2.putText(
                frame, z.name, tuple(poly[0]),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, z.color, 2,
            )
        frame = cv2.addWeighted(overlay, 0.15, frame, 0.85, 0)

        n_people = 0
        n_intruders = 0

        boxes = result.boxes
        if boxes is not None and boxes.id is not None:
            ids = boxes.id.int().tolist()
            xyxy = boxes.xyxy.cpu().numpy()
            for tid, box in zip(ids, xyxy):
                n_people += 1
                seen_ids.add(tid)
                fx, fy = _foot_point(box)
                x1, y1, x2, y2 = box.astype(int)

                intruding_zone = None
                for z in zones:
                    key = (tid, z.name)
                    if z.contains(fx, fy, width, height):
                        inside_streak[key] += 1
                        outside_streak[key] = 0
                        if inside_streak[key] >= config.INTRUSION_MIN_FRAMES:
                            intruding_zone = z
                            if key not in alerted:
                                alerted.add(key)
                                snap = config.SNAPSHOT_DIR / f"alert_f{frame_idx}_id{tid}.jpg"
                                cv2.imwrite(str(snap), frame)
                                events.append({
                                    "frame": frame_idx,
                                    "time_s": round(frame_idx / fps, 2),
                                    "track_id": tid,
                                    "zone": z.name,
                                    "snapshot": snap.name,
                                })
                    else:
                        outside_streak[key] += 1
                        if outside_streak[key] >= config.ALERT_COOLDOWN_FRAMES:
                            alerted.discard(key)
                            inside_streak[key] = 0

                if intruding_zone is not None:
                    n_intruders += 1
                    color = (0, 0, 255)
                    label = f"INTRUDER #{tid}"
                else:
                    color = (80, 200, 80)
                    label = f"person #{tid}"

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, label, (x1, max(20, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
                cv2.circle(frame, (int(fx), int(fy)), 4, color, -1)

        if n_intruders:
            cv2.putText(frame, f"ALERT: {n_intruders} in restricted zone",
                        (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 3)

        per_frame_counts.append(
            {"frame": frame_idx, "time_s": round(frame_idx / fps, 2),
             "people": n_people, "intruders": n_intruders}
        )
        writer.write(frame)
        frame_idx += 1
        if progress_cb and total:
            progress_cb(min(frame_idx / total, 1.0))

    writer.release()

    stats = {
        "video": video_path.name,
        "fps": fps,
        "resolution": [width, height],
        "frames_processed": frame_idx,
        "duration_s": round(frame_idx / fps, 2),
        "unique_people": len(seen_ids),
        "total_alerts": len(events),
        "processing_seconds": round(time.time() - t0, 1),
        "per_frame": per_frame_counts,
    }
    config.EVENTS_FILE.write_text(json.dumps(events, indent=2))
    config.STATS_FILE.write_text(json.dumps(stats, indent=2))
    return {"events": events, "stats": stats}


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Run Guard Vision on a video file")
    ap.add_argument("video", help="path to input video")
    ap.add_argument("--max-frames", type=int, default=None)
    args = ap.parse_args()

    out = process_video(args.video, max_frames=args.max_frames)
    s = out["stats"]
    print(f"Processed {s['frames_processed']} frames in {s['processing_seconds']}s")
    print(f"Unique people: {s['unique_people']}  Alerts: {s['total_alerts']}")
