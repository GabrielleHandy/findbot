# FindBot — 100% Local Visual Search Robot

**Interactive Run Replayer & Eval Dashboard:** https://gabriellehandy.github.io/findbot/  
**Portfolio:** https://gabriellehandy.github.io/portfolio/

A privacy-first, **100% local** mobile search robot (<$200 target hardware) that explores cluttered rooms using local Vision-Language Models (VLMs), sends candidate photos with bounding boxes to a phone-friendly PWA over home Wi-Fi, refines its search from human-in-the-loop feedback (*"No, it's smaller"*), and enters **Beacon Mode** (chime + blinking LED) once confirmed.

---

## System Architecture

```mermaid
flowchart LR
    USER["Phone / Browser PWA\n(Home Wi-Fi, Zero Cloud)"] <--> WS["FastAPI + WebSockets\n(findbot.server)"]
    WS <--> AGENT["ReAct VLM Search Agent\n(session.py + Deterministic Guardrails)"]
    AGENT <--> VLM["Local VLM Backend\n(Ollama qwen2.5vl:7b / llama.cpp qwen3.6-35b)"]
    AGENT <--> IFACE["RoverInterface\n(rover/base.py)"]
    IFACE --> SIM["SimulatedRover\n(MuJoCo 3D Cluttered Room)"]
    IFACE -. "V2 Hardware" .-> HW["ElegooRover\n(ELEGOO V4.0 ESP32 + Ultrasonic + IMU)"]
    EVAL["Headless Eval Harness\n(evals/run_eval.py)"] --> AGENT
```

---

## Headless MuJoCo Eval Benchmarks (4 Logged Experiments)

Every change was measured across 6 cluttered-room search tasks (`small_red_mug`, `large_red_bottle`, `blue_ball`, `blue_headphones`, `yellow_notebook`, `green_backpack`) with strict distance-to-target grading (`evals/EXPERIMENT_LOG.md`):

| Experiment | Model | Key Engineering Change | Strict Success | False Positives | Avg Steps | Avg Latency / Step |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| **Exp 1** | `qwen2.5vl:7b` | Baseline VLM agent | `33.3%` | `0.0%` | `8.83` | `4.67s` |
| **Exp 2** | `qwen2.5vl:7b` | Conditional 360° scan + odometry stall detection + loop breakers | `33.3%` | `16.7%` | `7.33` | `3.58s` |
| **Exp 3** | `qwen3.6-35b` | Upgraded local VLM (`llama-server`), same agent & guardrails | **`66.7%`** *(100% visual find)* | `33.3%` | **`3.67`** | `21.08s` |
| **Exp 4** | `qwen2.5vl:7b` | Upgraded 3D MuJoCo geometry (mug handle, notebook spine/pages, backpack straps) | **`50.0%`** | `16.7%` | `5.83` | **`3.35s`** |

> **Key Takeaway:** Exp 2 → Exp 3 isolated **perception vs. control** (`qwen3.6-35b` achieved **0 timeouts** and found all 6 targets visually in 3.67 avg steps), while Exp 4 proved richer visual cues lifted the fast 7B model from `33.3%` → **`50.0%`** at `3.35s`/step!

---

## Engineering Highlights
- **Deterministic Navigation & Safety Guardrails (`tests/test_guardrails.py`):**
  - Standardized `0..1000` normalized bounding-box coordinates enforced via required Pydantic schema fields.
  - **Odometry Stall Detection** & **Conditional 360° "Scan-Until-Spotted"** to escape overhang stalls and locate objects behind the rover.
  - **Off-Center Approach Nudge**, `pan_tilt` loop breaker, and `stuck_turns` oscillation breaker.
- **OpenGL Thread-Affinity Fix (`sim/rover.py`):** Pinned MuJoCo offscreen rendering to a dedicated single-worker `ThreadPoolExecutor(max_workers=1)` to eliminate multithreaded OpenGL RGB stripe corruption, paired with double-buffered frame preloading in the PWA.
- **Hardware-Ready Abstraction (`rover/base.py`):** `SimulatedRover` implements `RoverInterface` (`drive`, `turn`, `pan_tilt`, `capture_frame`, `get_obstacle_distances`, `set_beacon`) so physical hardware (ELEGOO V4.0 ESP32 + ultrasonic + MPU-6050 IMU) swaps in with zero agent changes.

---

## V2 Roadmap & Engineering Rationale

Every planned V2 upgrade directly targets a bottleneck uncovered in the V1 MuJoCo eval traces and live replays:

1. **FIFO Goal-Lock / Candidate Verification Queue (`_recover_oldest_sighting`)**
   - *Why:* Watching the live replays revealed that when a guardrail turns the rover and pushes the first candidate out of view, a stateless VLM gets distracted by new objects and abandons the unverified sighting. Locking onto the oldest unverified sighting (`self.sightings[0]`) and steering back via shortest-angle wrap until verified or rejected prevents wasted steps.
2. **Hybrid 7B / 35B Local VLM Router**
   - *Why:* Exp 3 vs. Exp 4 quantified a sharp accuracy-vs-latency tradeoff on 8 GB VRAM (`qwen2.5vl:7b` runs at `3.35s/step`, while `qwen3.6-35b` achieves `100%` visual find rate with 0 timeouts). Exploring with fast 7B and escalating to 35B only on ambiguous or low-confidence frames gives both speed and accuracy.
3. **Sim-to-Real Hardware Transfer (`ElegooRover(RoverInterface)`)**
   - *Why:* Because the search agent only talks to `RoverInterface`, swapping `SimulatedRover` for an **ELEGOO Smart Robot Car V4.0** (Arduino UNO R3 + ESP32-CAM flashed to home Wi-Fi STA mode + HC-SR04 ultrasonic + MPU-6050 gyro, ~\$50) tests the exact same local VLM & guardrail stack on real cluttered living-room floors with zero cloud dependencies.
4. **Overhang-Aware Distance Guardrails & Visual-Find vs. Approach Metrics**
   - *Why:* Live replays showed that `blue_headphones` (physically blocked at `1.38m` by the coffee table) and `yellow_notebook` (recognized at `2.12m` by 35B) were visually spotted correctly but triggered premature `ask_user` calls outside the `1.10m` Beacon threshold. Tracking Visual Find Rate separately from Strict Approach Success and tightening early-ask distance checks closes this gap.

---

## Quickstart (Local)

```powershell
# 1. Install dependencies
uv sync

# 2. Pull a local vision model in Ollama
ollama pull qwen2.5vl:7b

# 3. Launch FindBot (MuJoCo sim + PWA)
uv run uvicorn findbot.server.app:app --host 0.0.0.0 --port 8000

# 4. Run unit tests & headless eval harness
uv run pytest -v
uv run python evals/run_eval.py --model-id qwen2.5vl-7b --max-steps 12 --tag my-run
```
