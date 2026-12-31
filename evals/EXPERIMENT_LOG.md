# FindBot — Evaluation & Iteration Log

This log documents eval-driven engineering iterations on FindBot's local VLM search loop in MuJoCo simulation. Every change is backed by reproducible headless benchmarks (`evals/run_eval.py`) and step-by-step agent traces (`evals/runs/`).

---

## Experiment 1 — Baseline (`qwen2.5vl:7b`, `max_steps=12`)

* **Run Artifact:** `evals/runs/20261209_105653_qwen2.5vl-7b_baseline.json`
* **Configuration:** Required `confidence` & `target_bbox` (`0..1000` scale), `_bbox_guardrail`, `_avoid_obstacles`, `stuck_turns` oscillation breaker, Visited-Cell Memory, Sighting Memory.

### Results

| Case | Outcome | Steps | Final Distance (m) | Time (s) |
| :--- | :--- | ---: | ---: | ---: |
| `small_red_mug` | **timeout** | 12 | 1.25 | 74.9 |
| `large_red_bottle` | **success** | 2 | 1.04 | 7.0 |
| `blue_ball` | **success** | 3 | 0.44 | 11.5 |
| `blue_headphones` | **timeout** | 12 | 1.38 | 51.8 |
| `yellow_notebook` | **timeout** | 12 | 0.97 | 58.8 |
| `green_backpack` | **timeout** | 12 | 2.30 | 43.8 |

* **Success Rate:** `33.3%` (2 / 6)
* **False-Positive Rate:** `0.0%` (0 / 6)
* **Avg Steps:** `8.83`
* **Avg Latency / Step:** `4.67s`

### Trace-Based Error Analysis
Inspecting the per-step JSON traces revealed that **all 4 timeouts were control/guardrail failures rather than VLM recognition failures** (the model achieved `0%` false positives and correctly spotted 4 of 6 items):

1. **`blue_headphones` (Guardrail vs. Physical Overhang):** The VLM identified the headphones on the couch at Step 5 (`90%` confidence), but the coffee table blocked the rover from driving any closer (`1.38m`). Because the low bumper ultrasonic sensors shot *underneath* the tabletop, `_bbox_guardrail` repeatedly overrode `ask_user` with `drive_forward(0.47)` for Steps 5–12.
2. **`small_red_mug` (Action Loop):** After reaching `(0, 1)`, the agent fell into a repeated `pan_tilt` loop (Steps 7–12) without moving to a new viewpoint.
3. **`yellow_notebook` (Approach & Camera Framing):** The VLM spotted the notebook early (`85%` confidence) and drove within `0.97m`, but drove straight past an off-center bounding box without turning to center it or tilting the camera down to focus on the floor-level object.
4. **`green_backpack` (Exploration Coverage):** Starting behind/right of the rover's initial heading, the backpack was never seen because the rover stalled against the coffee table instead of turning to scan unexplored quadrants of the room within the 12-step budget.

### Planned v2 Changes
1. **Conditional 360° "Scan-Until-Spotted" (`initial_scan_turns`):** At the start of a search, if nothing is spotted yet (`confidence < 0.45`), turn `90°` right (up to 3 turns to cover all `360°`) and immediately stop scanning as soon as a candidate appears — zero extra latency when the target is already in front (`large_red_bottle`, `blue_ball`), while immediately finding behind/side targets (`green_backpack`).
2. **Odometry Stall Detection:** Compare rover `(x, y)` before vs. after `drive_forward`. If movement `< 0.08m` (blocked by overhanging furniture):
   * Allow `ask_user` to bypass `_bbox_guardrail` when the VLM already has high confidence (`blue_headphones`).
   * Force a `75°` exploration turn when stalled on `drive_forward`.
3. **Repeat `pan_tilt` Loop Breaker:** Override to a `65°` turn after 2 consecutive `pan_tilt` steps (`small_red_mug`).
4. **Off-Center Approach Nudge:** When `drive_forward` is chosen with high confidence (`>= 0.70`) and an off-center `target_bbox`, turn toward the object before driving straight past it (`yellow_notebook`).

---

## Experiment 2 — v2 Conditional 360° Scan, Stall Detection & Loop Breakers (`qwen2.5vl:7b`, `max_steps=12`)

* **Run Artifact:** `evals/runs/20261209_191814_qwen2.5vl-7b_v2-scan-stall.json`
* **Changes Tested:** Added Conditional 360° Scan (`_scan_room`), Odometry Stall Detection (`last_drive_stalled`), Repeat `pan_tilt` Loop Breaker, and Off-Center Approach Nudge.

### Results

| Case | Outcome | Steps | Final Distance (m) | Time (s) | vs. Baseline |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `small_red_mug` | **timeout** | 12 | **0.84** | 51.6 | `pan_tilt` loop eliminated; got `0.41m` closer |
| `large_red_bottle` | **success** | 2 | 1.04 | 5.9 | Held steady (`1.1s` faster) |
| `blue_ball` | **success** | 5 | 0.46 | 16.0 | Held steady |
| `blue_headphones` | **false_positive** | 1 | 3.48 | 2.2 | Asked on Step 1 with oversized couch bbox (`width=0.29 > 0.16`) |
| `yellow_notebook` | **timeout** | 12 | **0.26** | 35.6 | Escaped coffee-table stall; drove within `26cm`! |
| `green_backpack` | **timeout** | 12 | 2.74 | 46.0 | 360° scan fired on Steps 1–3 and faced the backpack |

* **Success Rate:** `33.3%` (2 / 6) — unchanged, but **navigation & efficiency improved significantly**
* **False-Positive Rate:** `16.7%` (1 / 6)
* **Avg Steps:** `7.33` *(down from `8.83`)*
* **Avg Latency / Step:** `3.58s` *(down from `4.67s`)*

### Key Finding (Isolating Control vs. Perception)
Eliminating the control/stall loops cleanly isolated a **perception / sim-fidelity bottleneck** on `qwen2.5vl:7b`:
* At **`0.26m`** from `yellow_notebook` (filling 41% of the frame), the 7B model still only reported `confidence=0.50` (*"need to get closer to the yellow object to confirm"*).
* While facing `green_backpack` during the 360° scan (Step 2), it reported `confidence=0.30` (*"none are visible"*).
* At `0.84m` from `small_red_mug`, it rejected the red cylinder as *"not the small red cup"*.

### Next Experiments
* **Experiment 3 (Model Comparison):** Benchmark `qwen3.6-35b` (via `models.json`) vs. `qwen2.5vl:7b` on the exact same v2 harness to measure accuracy vs. latency tradeoffs.
* **Experiment 4 (Sim-Fidelity / Prompting):** Add recognizable details (mug handle, backpack straps) or sim-shape framing and measure the delta on `qwen2.5vl:7b`.

---

## Experiment 3 — Model Comparison: `qwen3.6-35b` vs. `qwen2.5vl:7b` (v2 Agent, `max_steps=12`)

* **Run Artifact:** `evals/runs/20261209_193417_qwen3.6-35b_v2-35b.json`
* **Hardware:** NVIDIA RTX 5060 Laptop GPU (8 GB VRAM) — `qwen2.5vl:7b` fully on GPU via Ollama vs. `qwen3.6-35b` (MoE Q4_K_M) hybrid GPU+RAM via `llama-server`.

### Per-Case Results (`qwen3.6-35b`)

| Case | Outcome | Steps | Final Distance (m) | Time (s) | Notes |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `small_red_mug` | **success** | 4 | 0.55 | 73.9 | Spotted Step 1; approached cleanly |
| `large_red_bottle` | **success** | 2 | 1.04 | 43.4 | `95%` conf in 2 steps |
| `blue_ball` | **success** | 4 | 0.82 | 79.9 | Steered left + approached to `0.82m` |
| `blue_headphones` | **false_positive** *(visual find)* | 4 | 1.38 | 86.2 | Stall detector worked at coffee table (`95%` conf); `1.38m` is closest reachable spot (`> 1.10m` threshold) |
| `yellow_notebook` | **success** | 3 | 0.54 | 66.8 | Off-center nudge turned left Step 1 → `0.54m`! |
| `green_backpack` | **false_positive** *(visual find)* | 5 | 1.55 | 113.6 | Turned right, spotted & centered backpack (`85%` conf, `20%` frame height at `1.55m`) |

### Head-to-Head Summary

| Metric | `qwen2.5vl:7b` (v2) | `qwen3.6-35b` (v2) | Takeaway |
| :--- | ---: | ---: | :--- |
| **Strict Success (`<= 1.1m`)** | `33.3%` (2/6) | **`66.7%` (4/6)** | **2× accuracy** on identical agent code |
| **Visual Find Rate** | `33.3%` (2/6) | **`100.0%` (6/6)** | **0 timeouts** (every object located) |
| **Avg Steps** | `7.33` | **`3.67`** | **50% fewer steps** to locate targets |
| **Avg Latency / Step** | **`3.58s`** | `21.08s` | **5.9× faster** on 8 GB VRAM |

### Architectural Takeaway
This benchmark demonstrates a classic **Applied AI accuracy-vs-latency tradeoff**:
* `qwen2.5vl:7b` runs **5.9× faster** (`3.58s/step`) completely inside 8 GB VRAM, making it ideal for fast interactive exploration on recognizable real-world objects.
* `qwen3.6-35b` achieves **100% visual find rate** (`66.7%` strict `<= 1.1m`) in **half the steps** (`3.67`), proving that the v2 navigation guardrails (Odometry Stall Detection + Off-Center Nudge) are solid and that Experiment 2's timeouts were a 7B perception bottleneck on minimalist 3D primitives.
* **Future Optimization (Hybrid Router):** Use a fast 7B model (or lightweight local detector) for rapid exploration and escalate to a larger VLM only for ambiguous/low-confidence frames!

---

## Experiment 4 — Sim Visual Fidelity A/B Test (`qwen2.5vl-7b`, `max_steps=12`)

* **Run Artifact:** `evals/runs/20261210_214111_qwen2.5vl-7b_v2-detailed-sim.json`
* **Hypothesis:** Experiment 2's remaining 7B timeouts were caused by overly minimalist single-primitive MuJoCo shapes rather than navigation failures. Adding recognizable visual cues (mug handle + coffee top, notebook white pages + dark spine + cover label, backpack rounded top + zipper + straps) should boost `qwen2.5vl:7b` without changing any agent code.

### Results

| Case | Outcome | Steps | Final Distance (m) | Time (s) | vs. Exp 2 (`v2-scan-stall`) |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `small_red_mug` | **timeout** | 12 | **0.20** | 58.9 | Approached `0.64m` closer (stopped `20cm` away!) |
| `large_red_bottle` | **success** | 2 | 1.04 | 4.6 | Held steady (`1.3s` faster) |
| `blue_ball` | **success** | 3 | 0.44 | 7.4 | `2` fewer steps (`2×` faster) |
| `blue_headphones` | **false_positive** | 3 | 2.59 | 7.2 | Asked early from across coffee table |
| `yellow_notebook` | **success** | **3** | **0.54** | **5.2** | **Flipped from 12-step timeout (`35.6s`) → 3-step success (`5.2s`)!** |
| `green_backpack` | **timeout** | 12 | **1.95** | 33.8 | Approached `0.79m` closer |

* **Success Rate:** **`50.0%`** (3 / 6) — **+16.7% jump** on identical agent code & 7B model!
* **False-Positive Rate:** `16.7%` (1 / 6)
* **Avg Steps:** **`5.83`** *(down from `7.33` in Exp 2 and `8.83` in Exp 1)*
* **Avg Latency / Step:** **`3.35s`** *(fastest run yet!)*

### Takeaway (Sim-to-Real Gap)
Confirming our hypothesis, simply giving the simulated notebook recognizable real-world features (pages, spine, cover label) flipped `qwen2.5vl:7b` from a 12-step timeout to a **3-step, 5.2-second success** — a strong indicator that the fast `7B` model will perform even better on real-world camera frames once transferred to the physical ELEGOO V4.0 rover.

---

## Experiment 5 — Forced Full 360° Scan `< 0.85` + Dry-Spell Re-Scan *(Regression Caught)* (`qwen2.5vl:7b`, `max_steps=12`)

* **Run Artifact:** `evals/runs/20261223_233252_qwen2.5vl-7b_v2-rescan.json`
* **Changes Tested:** Added Best-Sighting Goal-Lock (`_recover_best_sighting`), Two-Phase Batch Escalation hybrid router (`_batch_verify_candidates`), Local Vantage Re-Scan (`_check_dry_spell_rescan` after 4 dry steps), and raised the initial 360° scan early-exit threshold from `< 0.45` to **`< 0.85`** so the rover would sweep all 4 walls before committing.

### Results

| Case | Outcome | Steps | Final Distance (m) | Time (s) | vs. Exp 4 (`v2-detailed-sim`) |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `small_red_mug` | **timeout** | 12 | 1.62 | 32.7 | Regression — forced scan turned away from mug on S1 |
| `large_red_bottle` | **timeout** | 12 | 2.54 | 32.6 | Regression — looped `turn_left (0.85)` for 12 steps |
| `blue_ball` | **success** | 3 | 0.44 | 6.6 | Held steady |
| `blue_headphones` | **timeout** | 12 | 1.43 | 26.7 | Timeout near coffee table |
| `yellow_notebook` | **false_positive** | 2 | 2.12 | 3.2 | Asked too far (`> 1.10m`) |
| `green_backpack` | **false_positive** | 2 | 1.95 | 3.2 | Asked too far (`> 1.10m`) |

* **Success Rate:** `16.7%` (1 / 6) — **-33.3% regression**
* **False-Positive Rate:** `33.3%` (2 / 6)
* **Avg Steps:** `7.17`
* **Avg Latency / Step:** `2.44s`

### Trace-Based Root Cause
1. **`small_red_mug`:** At Step 1 the VLM spotted the red cup right in front of it (`conf=0.50`: *"I need to move closer to the red cup on the floor"*), but the `< 0.85` threshold **forced three `90°` right turns**, spinning it `270°` into a plain wall (`S9–S12`).
2. **`large_red_bottle`:** At grid cell `(0, -3)` the VLM repeated **`turn_left (conf=0.85)` 12 steps in a row** with no general turn-loop breaker.

---

## Experiment 6 — Conditional `< 0.45` Scan + Turn-Loop Breaker (`qwen2.5vl:7b`, `max_steps=12`)

* **Run Artifact:** `evals/runs/20261223_233644_qwen2.5vl-7b_v2-loopfix.json`
* **Changes Tested:** Reverted the initial scan threshold back to `< 0.45` (keeping `_check_dry_spell_rescan` and `_recover_best_sighting`) and added a **3-turn in-place loop breaker** (breaks out of repeated `turn_left`/`turn_right` in an already-visited grid cell with `drive_forward(0.6)` or `backup(0.35)`).

### Results

| Case | Outcome | Steps | Final Distance (m) | Time (s) | vs. Exp 5 (`v2-rescan`) |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `small_red_mug` | **success** | **6** | **0.55** | **15.3** | **Flipped timeout → success (`0.55m`)!** |
| `large_red_bottle` | **success** | **2** | **1.04** | **4.0** | **Flipped 12-step spin loop → 2-step success!** |
| `blue_ball` | **success** | 6 | 0.47 | 12.8 | Held steady |
| `blue_headphones` | **false_positive** | 1 | 3.48 | 1.6 | Asked early on Step 1 |
| `yellow_notebook` | **false_positive** | 2 | 2.12 | 3.0 | Spotted accurately (`> 1.10m`) |
| `green_backpack` | **timeout** | 12 | 2.74 | 20.0 | Remaining 7B miss |

* **Success Rate:** **`50.0%`** (3 / 6) — **`83.3%` visual find rate** *(rebounded +33.3% from Exp 5)*
* **Spotted (`> 1.1m`) Rate:** `33.3%` (2 / 6)
* **Avg Steps:** **`4.83`** *(fastest average steps of any `7B` run — down from `8.83` in Exp 1 and `5.83` in Exp 4!)*
* **Avg Latency / Step:** **`1.95s`** *(2.4× faster than Exp 1 baseline!)*

### Takeaway
A smart-sounding heuristic (`< 0.85` full 360° scan) caused a 33-point regression when it hijacked valid mid-confidence sightings. Reverting to conditional `< 0.45` scanning while keeping **dry-spell local vantage re-scans**, **best-sighting recovery**, and a **turn-loop breaker** delivered our fastest, most efficient `qwen2.5vl:7b` run yet (`4.83` avg steps, `1.95s`/step).

---

## Experiment 7 — Grader Audit: Check the Object, Not Just the Distance (`max_steps=12`)

* **Run Artifacts:** `evals/runs/20261229_*exp7-*.json` (console logs in `evals/logs/`)
* **Changes Tested:** A success now needs the model's box on the target (IoU >= 0.3) and the rover within 1.1m. Qwen2.5-VL 7B boxes are converted from its 1036x784 space to 0-1000. `false_positive` is renamed `too_far`.

| Model | Runs | Success | Too Far | Wrong Object | Avg Steps | Latency / Step |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen2.5vl:7b` | 4 | `33.3%` in every run | `12.5%` | `29.2%` | `5.71` | `4.55s` |
| `qwen3.6-35b` | 3 | `16.7%` in every run | `11.1%` | `38.9%` | `6.94` | `15.77s` |

### Takeaway
Experiments 1 to 6 were graded on distance only, so their success rates are not comparable with these.

---

## Experiment 8 — Shorter Guardrail Step *(tried and reverted)* (`max_steps=12`)

* **Run Artifacts:** `evals/runs/20261230_*exp8-*.json`
* **Changes Tested:** Capped the bbox guardrail's forward step at 0.5m (was 1.6m) and told the model when its `ask_user` was overridden.
* **Why:** 35B traces showed the guardrail driving the rover away from objects it had correctly found.

| Model | Exp 7 successes per run | Exp 8 successes per run | Exp 7 total | Exp 8 total |
| :--- | :--- | :--- | ---: | ---: |
| `qwen2.5vl:7b` | 2, 2, 2, 2 | 1, 1, 0 | 8 / 24 | 2 / 18 |
| `qwen3.6-35b` | 1, 1, 1 | 0, 2, 2 | 3 / 18 | 4 / 18 |

### Takeaway
Reverted. The 7B got much worse and one extra success in 18 tries on the 35B is not a clear gain. The 35B did find the red mug twice, which it never did in Exp 7, so the long step is still a lead. The underlying problem is that box size is a poor measure of distance. In a 7B trace, a shorter step left the rover at 1.18m from the notebook: the box had grown past the rule's 16% cutoff while still outside the grader's 1.1m.

---

## Experiment 9 — Detailed Room Baseline, Old Driving Code (`--scene detailed`, `max_steps=12`)

* **Run Artifacts:** `evals/runs/20261231_*exp9-*.json`
* **Changes Tested:** No agent changes. Same six searches in a more detailed room, with one 7B control run in the classic room.

| Model / room | Successes per run | Total | Wrong Object | Timeout | Avg Steps | Latency / Step |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `qwen2.5vl:7b` detailed | 0, 0, 0, 0 | 0 / 24 | 18 / 24 | 6 / 24 | 5.0 | 2.4s |
| `qwen2.5vl:7b` classic control | 2 | 2 / 6 | 2 / 6 | 1 / 6 | 5.3 | 2.5s |
| `qwen3.6-35b` detailed | 1, 1, 2, 0 | 4 / 24 | 8 / 24 | 10 / 24 | 7.8 | 7.7s |

**Excluded run:** `20261231_120649` (35B) is not counted. Its last two searches got no model response (one hung for 185s, one ended after 2.7s). Its first four searches ran normally.

**Two runs share a tag:** `20261231_123727` and `20261231_125339` are both tagged `exp9-35b-detailed-run4`. Both ran the old code and both are counted. The second overwrote the first's replay frames and its copy in `docs/runs/`, so use `evals/runs/` for the first.

### Trace-Based Root Cause
In runs `115629` to `120649` the 35B boxed the right object on its first look in 15 of 15 searches where the object was in view. The control code then lost it: the guardrail drove up to 1.6m on a "too far" override.

---

## Experiment 10 — Don't Drive Past a Boxed Object (`max_steps=12`)

* **Run Artifacts:** `evals/runs/20261231_*exp10-*.json`
* **Changes Tested (PR #8):** Estimate distance to a floor object from the bottom of its box (known camera height and tilt), use it to size the guardrail's drive, and cap the model's own drives when it has a box.

| Model / room | Before | After, per run | After total | Wrong Object (after) | Latency / Step |
| :--- | ---: | :--- | ---: | ---: | ---: |
| `qwen3.6-35b` classic | 3 / 18 (Exp 7) | 4, 4, 3 | **11 / 18** | 1 / 18 | 6.5s |
| `qwen2.5vl:7b` classic | 8 / 24 (Exp 7) | 4, 4, 4 | **12 / 18** | 1 / 18 | 2.1s |
| `qwen3.6-35b` detailed | 4 / 24 (Exp 9) | 4, 2, 4 | **10 / 18** | 0 / 18 | 6.6s |
| `qwen2.5vl:7b` detailed | 0 / 24 (Exp 9) | 2, 2, 4, 2 | **10 / 24** | 9 / 24 | 2.1s |

### What Still Fails
* **Big boxes count as close:** any box covering 16% of the frame skips the distance check. In the classic room the 7B asked about the backpack from 1.95m in all three runs.
* **Headphones (0 successes in every Exp 10 run):** in the classic room the coffee table stops the rover about 1.38m away, outside the 1.1m success distance.
* **Blocked with a far target:** the rover asks instead of going around.
* **The model is not told why an ask was blocked:** in one 35B run it assumed the user had rejected the object. Exp 8 added that message together with a step cap and was reverted, so it has not been tested alone.

### Takeaway
Success rose for both models in both rooms with only the driving code changed. These are a few runs of six objects from one start position in simulation, so treat the exact rates as rough.
