# FindBot — Build Tracker

## Completed
- [x] MuJoCo cluttered-room rover simulation (`SimulatedRover` with dedicated OpenGL thread + `get_object_distance`)
- [x] Local VLM structured JSON output (`OllamaVLMClient`, `OpenAICompatVLMClient`) + live `ModelManager` dropdown
- [x] Mobile-friendly local PWA with double-buffered camera feed, Beacon Mode chime, manual rescue joystick, and **Resume Search**
- [x] Visual grounding (`target_bbox` in `0..1000` scale) + bounding box overlay
- [x] Required schema fields, Sighting Memory, ReAct observation log, and Query Rewriting (`rewrite_target_description`)
- [x] v2 Guardrails: Conditional 360° "Scan-Until-Spotted", Odometry Stall Detection, `pan_tilt` Loop Breaker, Off-Center Nudge
- [x] `pytest` unit tests (`tests/test_guardrails.py`)
- [x] Headless MuJoCo Eval Harness (`evals/run_eval.py`) with timestamped trace runs + `7B` vs `35B` benchmark in `evals/EXPERIMENT_LOG.md`

## Next Up (Week 3 — Observability & Sim Fidelity)
1. **Eval Trace Viewer Tab in PWA** (`src/findbot/server/app.py`, `src/findbot/web/index.html`)
   - Add `GET /api/evals` (list `evals/runs/*.json`) and `GET /api/evals/{filename}` (return full trace JSON).
   - Add a **Traces** view in the web app to pick any eval run, see the summary KPI cards, and expand step-by-step `[action]`, `confidence`, `bbox`, and guardrail overrides side-by-side (`7B` vs `35B`).
2. **Higher-Detail MuJoCo Objects — Experiment 4** (`src/findbot/sim/room.xml`)
   - Add recognizable geometric details so smaller models (`qwen2.5vl:7b`) can distinguish objects cleanly: handle + rim on `small_red_mug`, shoulder straps + top loop on `green_backpack`, white pages + dark spine on `yellow_notebook`.
   - Re-run `evals/run_eval.py --model-id qwen2.5vl-7b --tag v2-detailed-sim` and log the before/after delta in `evals/EXPERIMENT_LOG.md`.

## After That (Weeks 4–6)
3. **Core AI Engineer Breadth (Week 4):** Small RAG + Multi-Tool Calling companion project (embeddings, chunking, retrieval evals, tool error recovery) so your portfolio covers every major Applied AI interview topic.
4. **Sim-to-Real Hardware Transfer (Week 5 — Optional):** Implement `PiRover(RoverInterface)` on a <$200 Raspberry Pi rover kit + 3D-printed elevated mast & cable bumper.
5. **Portfolio Polish & Mock Interviews (Week 6):** Upgrade `README.md` into an engineering case study (architecture diagram, 7B vs. 35B benchmark table, 60s demo video) + 2 mock Applied AI Engineer interviews.
