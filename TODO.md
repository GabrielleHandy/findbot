# FindBot — Next Build Tasks

## Completed So Far
- [x] MuJoCo cluttered-room rover simulation (`SimulatedRover` with dedicated OpenGL thread)
- [x] Local VLM structured JSON output + Model Selector dropdown
- [x] Mobile-friendly local web app (PWA) with double-buffered camera feed, Beacon Mode chime, and manual rescue joystick
- [x] Visual grounding (`target_bbox` in native `640x480` pixel coordinates) + bounding box overlay
- [x] Approach guardrail (`_bbox_guardrail`) + Visited-Cell Memory + **Resume Search** ("Return to Auto")

## Tomorrow's Tasks
1. **Query Rewriting / State Condensation** (`src/findbot/agent/session.py`, `src/findbot/agent/vlm_client.py`)
   - Prevent recency bias when refining (e.g., `"red cup"` + rejected `"tall red bottle"` + `"no, it's smaller"` → rewritten `active_target`: `"small red cup, smaller than the tall red bottle"`).
2. **Longer-Stride Movement (Faster Across-Room Travel)** (`src/findbot/sim/rover.py`, `src/findbot/agent/session.py`, `src/findbot/agent/schemas.py`)
   - Increase max single-step `drive_forward` from `0.85m`/`1.2m` up to `2.0m` when open space is ahead.
   - Dynamically scale approach stride by ultrasonic clearance (e.g., `min(1.8, max(0.35, tel.obstacles.front - 0.4))`) so the rover covers long open distances in 1 step instead of crawling incrementally.
3. **Reactive Obstacle Maneuvering + Confidence Guardrail** (`src/findbot/agent/session.py`)
   - Add `_avoid_obstacle(tel)`: if `front < 0.30m` → `backup(0.35)`, else turn toward whichever side (`front_left` vs `front_right`) has more clearance.
   - Reject `ask_user` if `decision.confidence < 0.6`.
4. **Portfolio Eval Harness** (`evals/`)
   - Run automated tests across multiple target items & models from the Model Selector, logging success rate, average steps, false-positive rate, and latency.
