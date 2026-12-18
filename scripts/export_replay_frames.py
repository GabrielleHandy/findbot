"""Export real 3D MuJoCo camera frames for every step in docs/runs/*.json.

Run from `findbot/`:
    uv run python scripts/export_replay_frames.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from findbot.sim.rover import SimulatedRover

DOCS_DIR = Path(__file__).resolve().parents[1] / "docs"
RUNS_DIR = DOCS_DIR / "runs"
FRAMES_DIR = DOCS_DIR / "frames"


def _apply_recorded_action(rover: SimulatedRover, item: dict) -> None:
    """Replay the rover movement described by a trace event."""
    action = (item.get("action") or "").strip()
    text = item.get("text") or ""

    # Check if a guardrail overrode the action (e.g. "Guardrail: too far -> turn_left(25.00)")
    m_guard = re.search(r"(drive_forward|drive_backward|turn_left|turn_right)\(([\d.]+)\)", text)
    if m_guard:
        action = m_guard.group(1)
        val = float(m_guard.group(2))
        if action == "drive_forward":
            rover.drive(val)
        elif action == "drive_backward":
            rover.drive(-val)
        elif action == "turn_left":
            rover.turn(val)
        elif action == "turn_right":
            rover.turn(-val)
        return

    if "turning to explore new ground" in text:
        rover.turn(45.0)
        return

    if action == "drive_forward":
        rover.drive(0.75)
    elif action == "drive_backward":
        rover.drive(-0.45)
    elif action == "turn_left":
        rover.turn(35.0)
    elif action == "turn_right":
        rover.turn(-35.0)
    elif action == "pan_tilt":
        rover.pan_tilt(0.0, -15.0)


def main() -> None:
    FRAMES_DIR.mkdir(parents=True, exist_ok=True)
    rover = SimulatedRover(width=480, height=360)

    total_frames = 0
    for run_path in sorted(RUNS_DIR.glob("*.json")):
        data = json.loads(run_path.read_text(encoding="utf-8"))
        tag = data.get("tag") or run_path.stem

        for case in data.get("results", []):
            case_name = case["case"]
            rover.reset()

            for idx, item in enumerate(case.get("trace", [])):
                # Capture the rover's current 3D MuJoCo view BEFORE applying the action
                frame_bytes = rover.capture_frame_jpeg()
                rel_name = f"frames/{tag}_{case_name}_{idx:02d}.jpg"
                (DOCS_DIR / rel_name).write_bytes(frame_bytes)
                item["frame"] = rel_name
                total_frames += 1

                _apply_recorded_action(rover, item)

        run_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        print(f"Updated {run_path.name}")

    rover.close()
    print(f"Exported {total_frames} real MuJoCo 3D frames to {FRAMES_DIR}!")


if __name__ == "__main__":
    main()
