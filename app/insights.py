"""Security report generation: LLM-written summary with offline fallback."""
from __future__ import annotations

import json
import os

from . import config


def _load() -> tuple[dict, list[dict]]:
    stats = json.loads(config.STATS_FILE.read_text()) if config.STATS_FILE.exists() else {}
    events = json.loads(config.EVENTS_FILE.read_text()) if config.EVENTS_FILE.exists() else []
    return stats, events


def _rule_based_report(stats: dict, events: list[dict]) -> str:
    """Deterministic fallback so the demo works without an API key."""
    if not stats:
        return "No analysis has been run yet."

    lines = [
        f"**Security summary for `{stats.get('video', 'video')}`** "
        f"({stats.get('duration_s', 0)}s, {stats.get('unique_people', 0)} unique people tracked)",
        "",
    ]
    if not events:
        lines.append(
            "No restricted-zone intrusions were detected. Perimeter integrity "
            "was maintained for the full duration of the footage."
        )
        return "\n".join(lines)

    zones = {}
    for e in events:
        zones.setdefault(e["zone"], []).append(e)

    lines.append(f"**{len(events)} intrusion alert(s)** were raised:")
    for zone, evs in zones.items():
        times = ", ".join(f"{e['time_s']}s" for e in evs[:8])
        lines.append(f"- **{zone}**: {len(evs)} alert(s) at {times}")

    first = events[0]
    lines += [
        "",
        f"The earliest breach occurred at **{first['time_s']}s** (track #{first['track_id']}).",
        "Recommended actions: review the alert snapshots, verify whether the "
        "individuals were authorized, and consider physical signage or "
        "barriers if repeated unauthorized entries occur at this location.",
    ]
    return "\n".join(lines)


def generate_report(api_key: str | None = None) -> str:
    stats, events = _load()
    api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        return _rule_based_report(stats, events)

    try:
        import anthropic

        client = anthropic.Anthropic(api_key=api_key)
        compact_stats = {k: v for k, v in stats.items() if k != "per_frame"}
        msg = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=600,
            messages=[{
                "role": "user",
                "content": (
                    "You are a security analyst. Write a concise incident report "
                    "(markdown, under 250 words) from this CCTV AI analysis. "
                    "Include: overall assessment, incident timeline, and 2-3 "
                    "actionable recommendations.\n\n"
                    f"Stats: {json.dumps(compact_stats)}\n\n"
                    f"Intrusion events: {json.dumps(events[:50])}"
                ),
            }],
        )
        return msg.content[0].text
    except Exception as exc:  # noqa: BLE001 - degrade gracefully in the demo
        return _rule_based_report(stats, events) + f"\n\n_(LLM unavailable: {exc})_"
