# FindBot — Build Tracker

## Completed
- [x] MuJoCo cluttered-room rover simulation (`SimulatedRover` with dedicated OpenGL thread)
- [x] Local VLM structured JSON output + live Model Selector dropdown
- [x] Mobile-friendly local web app (PWA) with double-buffered camera feed, Beacon Mode chime, manual rescue joystick, and **Resume Search** ("Return to Auto")
- [x] Visual grounding (`target_bbox` in native `640x480` pixel coordinates) + bounding box overlay
- [x] Approach guardrail (`_bbox_guardrail`), Visited-Cell Memory, and Longer-Stride Movement
- [x] Query Rewriting / State Condensation (`rewrite_target_description` + `active_target`)
- [x] Reactive Obstacle Maneuvering (`_avoid_obstacles`) + Confidence Guardrail
- [x] Initialized GitHub repo (`https://github.com/GabrielleHandy/findbot`) with clean Conventional Commits

## Next Session Tasks
1. **Force Required Schema Fields** (`src/findbot/agent/schemas.py`, `src/findbot/agent/vlm_client.py`)
   - Remove defaults on `confidence` and `target_bbox` so Ollama's structured-output grammar forces `qwen2.5vl:7b` to populate them every turn (fixes the `0%` confidence / missing bbox issue).
   - Update `parse_decision` fallback in `vlm_client.py` to pass `confidence=0.0, target_bbox=[]`.
2. **Candidate Waypoint / Sighting Memory** (`src/findbot/agent/session.py`, `src/findbot/agent/vlm_client.py`)
   - Add `self.sightings: list[dict]` storing `(x, y, yaw, horiz, description, confidence)` whenever a candidate is spotted (`confidence >= 0.5` or non-empty `target_bbox`).
   - Also keep a rolling **ReAct observation + action** log in `recent_actions` so if an object leaves the frame while approaching or dodging an obstacle, the robot remembers its first plotted course and turns back toward it.
3. **Portfolio Eval Harness** (`evals/`)
   - Automated simulation benchmark across multiple targets (e.g., `small red mug`, `large red bottle`, `blue ball`, `blue headphones`, `yellow notebook`, `green backpack`) comparing models from `models.json`.
   - Measure & log: **Success Rate**, **Average Steps**, **False-Positive Rate**, and **p50/p95 Latency** — ready to showcase in `README.md`.
