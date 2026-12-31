# FindBot — 100% Local Visual Search Robot

**Interactive Run Replayer & Eval Dashboard:** https://gabriellehandy.github.io/findbot/  
**Portfolio:** https://gabriellehandy.github.io/portfolio/

![FindBot Live MuJoCo Replay — Qwen 2.5-VL 7B finding the Yellow Notebook in 3 steps (0.54m)](./docs/findbot-demo.gif)

I built **FindBot** to see how far I could push a **100% local, privacy-first** vision-language robot without sending a single camera frame to the cloud. You ask it to find something (*"find my small red mug"*), it explores the room using a local VLM, sends candidate photos with bounding boxes to a web UI over home Wi-Fi, lets you correct it (*"no, it's smaller"*), and turns on **Beacon Mode** once you confirm it found the right thing.

I started in **MuJoCo 3D simulation** so I could benchmark prompts, guardrails, and models safely before wiring up real hardware — an **ELEGOO Smart Robot Car Kit V4.0** (~$50).

---

## How It Works

```mermaid
flowchart LR
    USER["Phone / Browser PWA\n(Home Wi-Fi, Zero Cloud)"] <--> WS["FastAPI + WebSockets\n(findbot.server)"]
    WS <--> AGENT["ReAct VLM Search Agent\n(session.py + Guardrails)"]
    AGENT <--> ROUTER["Two-Phase Hybrid Router\n(7B Scan → 1× 35B Batch Verify)"]
    AGENT <--> IFACE["RoverInterface\n(rover/base.py)"]
    IFACE --> SIM["SimulatedRover\n(MuJoCo 3D Cluttered Room)"]
    IFACE --> HW["ElegooRover\n(ELEGOO V4.0 · ESP32-S3 + UNO R3)"]
    EVAL["Headless Eval Harness\n(evals/run_eval.py)"] --> AGENT
```

---

## Headless MuJoCo Eval Benchmarks

Before touching hardware, I tested every change across the same 6 search tasks (`small_red_mug`, `large_red_bottle`, `blue_ball`, `blue_headphones`, `yellow_notebook`, `green_backpack`) with strict distance-to-target grading (`evals/EXPERIMENT_LOG.md`):

| Experiment | Model | What I Changed | Strict Success | Spotted (`>1.1m`) | Avg Steps | Avg Latency / Step |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| **Exp 1** | `qwen2.5vl:7b` | Baseline VLM agent | `33.3%` | `0.0%` | `8.83` | `4.67s` |
| **Exp 2** | `qwen2.5vl:7b` | 360° scan + odometry stall guard + loop breakers | `33.3%` | `16.7%` | `7.33` | `3.58s` |
| **Exp 3** | `qwen3.6-35b` | Bigger local VLM (`llama-server`), exact same robot code | **`66.7%`**\* | `33.3%` | **`3.67`** | `21.08s` |
| **Exp 4** | `qwen2.5vl:7b` | Detailed MuJoCo shapes (mug handle, notebook spine/pages, backpack straps) | **`50.0%`** | `16.7%` | `5.83` | `3.35s` |
| **Exp 5** | `qwen2.5vl:7b` | Forced 360° scan (`< 0.85`) + dry-spell re-scan *(regression caught!)* | `16.7%` | `33.3%` | `7.17` | `2.44s` |
| **Exp 6** | `qwen2.5vl:7b` | Conditional scan (`< 0.45`) + turn-loop breaker + dry-spell re-scan | **`50.0%`** *(83.3% visual)* | `33.3%` | **`4.83`** | **`1.95s`** |
| **Exp 7** | `qwen2.5vl:7b` | Grader checks the object too + 7B box-scale fix (4 runs) | **`33.3%`** | `12.5%` | `5.71` | `4.55s` |
| **Exp 7** | `qwen3.6-35b` | Same code (3 runs) | **`16.7%`** | `11.1%` | `6.94` | `15.77s` |
| **Exp 9** | `qwen2.5vl:7b` | Detailed room, old driving code (4 runs) | **`0.0%`** | `0.0%` | `5.00` | `2.4s` |
| **Exp 9** | `qwen3.6-35b` | Same (4 runs) | **`16.7%`** | `8.3%` | `7.80` | `7.7s` |
| **Exp 10** | `qwen2.5vl:7b` | Driving fix, original room (3 runs) | **`66.7%`** | `22.2%` | `4.10` | `2.1s` |
| **Exp 10** | `qwen3.6-35b` | Same (3 runs) | **`61.1%`** | `22.2%` | `6.30` | `6.5s` |
| **Exp 10** | `qwen2.5vl:7b` | Driving fix, detailed room (4 runs) | **`41.7%`** | `4.2%` | `4.60` | `2.1s` |
| **Exp 10** | `qwen3.6-35b` | Same (3 runs) | **`55.6%`** | `27.8%` | `5.80` | `6.6s` |

\* The grader used for Exp 1 to 6 only checked how close the rover stopped, not what it pointed at. It now checks both (Exp 7), so compare Exp 7 with earlier rows with care. In the Exp 3 trace, the `small_red_mug` "success" was actually a purple ottoman, so I count that run as 3 of 6. The Exp 4 `blue_ball` "success" was the notebook. Exp 1 to 6 are a single run of 6 searches each, so those scores move between runs. Exp 8 (a shorter guardrail step) made the 7B worse and was reverted.

**What I learned:** Exp 1 showed me most misses weren't vision failures — the robot was getting stuck in loops. Exp 3 proved swapping to a bigger model raised strict success and hit **0 timeouts**, but at `~21s/step` on my 8 GB GPU. Exp 4 surprised me: without changing a single line of AI code, making the 3D objects look more realistic jumped `7B` from `33.3%` to **`50.0%`**. And **Exp 5 → Exp 6** is my favorite eval catch: forcing a full 360° scan below `0.85` sounded smart on paper, but the traces showed it spun away from a visible red mug at `0.50` into a blank wall — dropping success to `16.7%`. Restoring `< 0.45` and adding a 3-turn loop-breaker immediately flipped both `small_red_mug` and `large_red_bottle` to **success**, bringing `7B` down to **`4.83` avg steps** and **`1.95s/step`**!

**Exp 9 and 10:** the traces showed the 35B boxing the right object on its first look and my control code then losing it, mostly by driving past. After I changed only the driving code, success rose for both models in both rooms. It's still one simulated room layout, six objects and one start position, so treat the exact rates as rough.

---

## What I Built in V2

Every V2 piece fixes a real bottleneck I watched in the V1 replays:

- **Best-Sighting Goal-Lock (`_recover_best_sighting`):** Originally I considered locking onto the *oldest* sighting (FIFO), then realized a noisy `46%` glimpse early on would waste steps. Now the rover remembers any view with a box or at least `45%` confidence. When the current view drops below `60%`, it turns back toward the **highest-confidence** sighting, as long as that one reached `60%` (ties go to the earliest step). The room scan (up to three 90° turns) only runs while confidence is below `45%`.
- **Two-Phase Batch Escalation Router (`_batch_verify_candidates`):** My 8 GB GPU can only hold one model at a time, so ping-ponging `7B ↔ 35B` per frame would lose all speed gains to reload time. Instead, the fast `7B` searches and saves candidate JPEGs. Once all three scan turns are used and a view is still under `60%`, it swaps to the `35B` **at most once** and re-checks every saved frame. This runs in the web app only. The eval script does not turn it on, so none of the results here measure it.
- **Sim-to-Real Hardware Adapter (`ElegooRover`):** Implements the same `RoverInterface` contract as MuJoCo over local Wi-Fi HTTP (`GET /capture`, `POST /cmd`), with:
  - Capped PWM speed/duration, ultrasonic stop guard (`<= 0.25m`), and guaranteed motor-stop inside `try / finally` (keeping pose updates and `return` *outside* `finally:` so exceptions aren't swallowed).
  - Noisy ultrasonic parsing with last-good fallback and range clamping (`[0.02, 4.0]m`).
  - Zero-dependency `.env` loading in `config.py` (`FINDBOT_ROVER_MODE=elegoo`).
- **Offline Unit Test Suite (25/25 passing):** Covers bbox normalization/guardrails, obstacle avoidance, best-sighting tie-breaking, `ElegooRover` safety invariants, and 1-swap batch escalation (`tests/test_guardrails.py`, `tests/test_elegoo_rover.py`, `tests/test_hybrid_router.py`), plus the eval grader and box-scale conversion (`tests/test_grading.py`).

---

## Hardware Bring-Up Notes (ELEGOO V4.0)

I flashed custom local-Wi-Fi firmware (`ESP32S3-Camera-V1.3`, zero cloud / zero ElegooKit app) and dug directly into ELEGOO's official source repos when things didn't talk at first — which caught **four real bugs**:
1. The `ESP32S3-Camera-V1.3` talks to the Arduino UNO R3 over **`Serial2` (`RX=3, TX=40 @ 9600`)**, not `Serial0`.
2. The newer `V4.0-New` UNO firmware expects `"H": "1"` and replies `{1_42}` (a naive `\d+` regex grabs the `1` instead of `42`!).
3. Turn directions are `D1: 1 = Left`, `D1: 2 = Right`.
4. The servo command `N: 5` divides `D2` by `10`, so `90°` has to be sent as `900`.

**Current status:** Wi-Fi, 8 MB PSRAM, live ultrasonic readings (`{1_4}`), and servo control (`{1_ok}`) are all working over local Wi-Fi. While debugging `Camera: 0x105`, I found a physical rip in the `BXF5001-5640-V3.0` 24-pin camera ribbon cable — once the replacement arrives, FindBot is ready for its first real living-room run!

---

## Quickstart (Local)

```powershell
# 1. Install dependencies (including pytest)
uv sync --extra dev

# 2. Pull a local vision model in Ollama
ollama pull qwen2.5vl:7b

# 3. Copy .env.example to .env (use FINDBOT_ROVER_MODE=sim or elegoo)
copy .env.example .env

# 4. Run unit tests (25/25 offline, no GPU or car required)
uv run --extra dev pytest -v

# 5. Launch FindBot (MuJoCo sim or real ELEGOO car)
uv run uvicorn findbot.server.app:app --host 0.0.0.0 --port 8000

# 6. Run the headless MuJoCo eval harness
uv run python evals/run_eval.py --model-id qwen2.5vl-7b --max-steps 12 --tag my-run
```

Add `--scene detailed` to let the model look into a room with better shapes, textures and lighting. The layout, physics and distance sensors stay the same, so only the pictures change. Rebuild that room with `scripts/compare/build_detailed_room.py`.
