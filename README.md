# FindBot — Local Visual Search Robot

A privacy-first, 100% local mobile search robot that explores cluttered rooms to find everyday items, asks you to confirm candidates with photos over your home Wi-Fi, refines its search from your natural-language feedback (*"No, it's bigger than that"*), and enters **Beacon Mode** (chime + blinking LED) once confirmed.

## Architecture

- **`src/findbot/rover/base.py`** — Clean `RoverInterface` abstraction (`drive`, `turn`, `pan_tilt`, `capture_frame`, `get_obstacle_distances`, `set_beacon`). Swap `SimulatedRover` for `PiRover` when your hardware arrives.
- **`src/findbot/sim/`** — MuJoCo cluttered-room simulation with a 4WD pan-tilt camera rover, furniture, floor clutter, and target/decoy objects.
- **`src/findbot/agent/`** — Local Vision-Language Model (VLM) search agent powered by Ollama (e.g. `qwen2.5vl:7b`) with structured JSON actions, negative rejection memory, and human-in-the-loop refinement.
- **`src/findbot/server/`** — FastAPI + WebSocket backend serving the mobile-friendly local web app (PWA) on your home Wi-Fi.
- **`src/findbot/web/`** — Mobile-first PWA with chat, candidate confirmation cards (`Yes` / `No` + feedback), live camera view, beacon alert, and manual joystick rescue override.
- **`evals/`** — Automated simulation evaluation harness to benchmark local VLMs (success rate, false-positive rate, latency).

## Quickstart

1. Install dependencies with `uv`:
   ```powershell
   uv sync
   ```
2. Pull a local vision model in Ollama:
   ```powershell
   ollama pull qwen2.5vl:7b
   ```
3. Run FindBot (simulated rover + local web app):
   ```powershell
   uv run uvicorn findbot.server.app:app --host 0.0.0.0 --port 8000
   ```
4. Open `http://localhost:8000` on your PC, or `http://<YOUR-PC-LAN-IP>:8000` on your phone browser (same Wi-Fi).
