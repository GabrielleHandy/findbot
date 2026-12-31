"""Automated headless MuJoCo evaluation harness for FindBot local VLMs.

Run with:
    uv run python evals/run_eval.py --model qwen2.5vl:7b --max-steps 12
"""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime
import json
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from findbot.agent.model_manager import ModelManager, load_registry
from findbot.agent.session import SearchSession
from findbot.agent.vlm_client import OllamaVLMClient, VLMClient
from findbot.config import settings
from findbot.sim.rover import SimulatedRover

RUNS_DIR = Path(__file__).parent / "runs"
DOCS_DIR = Path(__file__).resolve().parents[1] / "docs"


@dataclass(frozen=True)
class EvalCase:
    name: str
    query: str
    target_body: str


EVAL_CASES: list[EvalCase] = [
    EvalCase(name="small_red_mug", query="small red cup on the floor", target_body="small_red_mug"),
    EvalCase(name="large_red_bottle", query="large red water bottle on the table", target_body="large_red_bottle"),
    EvalCase(name="blue_ball", query="blue ball", target_body="small_blue_ball"),
    EvalCase(name="blue_headphones", query="blue headphones on the couch", target_body="blue_headphones"),
    EvalCase(name="yellow_notebook", query="yellow notebook", target_body="yellow_notebook"),
    EvalCase(name="green_backpack", query="green backpack", target_body="green_backpack"),
]


# A box counts as "on the target" only if it overlaps the target's true box at least this much.
MIN_TARGET_IOU = 0.3


def box_iou(a: list[float], b: list[float]) -> float:
    """Intersection over union of two [x1, y1, x2, y2] boxes: 0 = no overlap, 1 = identical."""
    overlap_w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    overlap_h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    overlap = overlap_w * overlap_h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - overlap
    return overlap / union if union > 0 else 0.0


def match_box(bbox: list[float] | None, true_boxes: dict[str, list[float]]) -> tuple[str | None, float]:
    """Return (name, iou) of the visible object the model's box overlaps most."""
    if bbox is None or not true_boxes:
        return None, 0.0
    name = max(true_boxes, key=lambda n: box_iou(bbox, true_boxes[n]))
    iou = box_iou(bbox, true_boxes[name])
    return (name, iou) if iou > 0 else (None, 0.0)


def grade_trial(
    state: str,
    distance_m: float,
    matched_object: str | None,
    iou: float,
    target_body: str,
    threshold_m: float = 1.1,
) -> str:
    """Return 'success', 'wrong_object', 'too_far', or 'timeout'.

    - Never asked the user                               -> 'timeout'
    - Asked, but the box is not on the target            -> 'wrong_object'
    - Box is on the target, but the rover is too far     -> 'too_far'
    - Box is on the target and the rover is close enough -> 'success'
    """
    if state != "awaiting_confirmation":
        return "timeout"
    if matched_object != target_body or iou < MIN_TARGET_IOU:
        return "wrong_object"
    if distance_m > threshold_m:
        return "too_far"
    return "success"


# =============================================================================
# TODO 2 (Your turn!): Aggregate metrics across all eval trials
# =============================================================================
def summarize_results(results: list[dict[str, Any]]) -> dict[str, float]:
    """Compute portfolio metrics from the list of trial result dicts.

    Each item in `results` has keys:
        'case', 'outcome' ('success'|'wrong_object'|'too_far'|'timeout'),
        'steps' (int), 'distance_m' (float), 'elapsed_s' (float)

    Return a dict with:
        - 'success_rate': percentage (0.0 to 100.0) of trials with outcome == 'success'
        - 'too_far_rate': percentage (0.0 to 100.0) with outcome == 'too_far'
        - 'wrong_object_rate': percentage with outcome == 'wrong_object'
        - 'avg_steps': average steps across all trials
        - 'avg_step_latency_s': total elapsed_s divided by total steps (avoid divide-by-zero!)
    """
    summary={
        'success_rate':0,
        'too_far_rate':0,
        'wrong_object_rate':0,
        'avg_steps':0,
        'avg_step_latency_s':0
    }
    total = len(results)
    if total == 0:
        return summary
    
    success_total = 0
    too_far = 0
    wrong_object = 0
    total_steps = 0
    total_step_latency_s = 0
    for result in results:
        total_steps+= result['steps']
        total_step_latency_s += result['elapsed_s']

        match result['outcome']:
            case 'success':
                success_total+= 1
            case 'too_far':
                too_far+=1
            case 'wrong_object':
                wrong_object+=1

    if total_steps == 0:
        total_steps = 1
    summary["success_rate"] = success_total/total * 100
    summary['too_far_rate'] = too_far/total * 100
    summary['wrong_object_rate'] = wrong_object/total * 100
    summary["avg_steps"] = total_steps/total
    summary["avg_step_latency_s"] = total_step_latency_s/total_steps

    return summary
        

async def run_single_case(
    rover: SimulatedRover,
    vlm: VLMClient,
    case: EvalCase,
    max_steps: int,
    frames_dir: Path | None = None,
    frame_prefix: str = "",
) -> dict[str, Any]:
    """Run one headless search trial and return raw measurements, grade, and step trace."""
    rover.reset()
    session = SearchSession(rover=rover, vlm=vlm)
    trace: list[dict[str, Any]] = []

    async def record_event(event: dict[str, Any]) -> None:
        if event.get("type") == "log":
            if frames_dir is not None:
                fname = f"{frame_prefix}_{case.name}_{len(trace):02d}.jpg"
                (frames_dir / fname).write_bytes(rover.capture_frame_jpeg())
                event = {**event, "frame": f"frames/{fname}"}
            trace.append(event)

    session.add_listener(record_event)

    # Temporarily cap max_search_steps for eval speed
    orig_max = settings.max_search_steps
    object.__setattr__(settings, "max_search_steps", max_steps)

    t0 = time.perf_counter()
    try:
        await session.start_search(case.query)
        if session._task is not None:
            await session._task
    finally:
        session.remove_listener(record_event)
        object.__setattr__(settings, "max_search_steps", orig_max)

    elapsed_s = round(time.perf_counter() - t0, 2)
    distance_m = rover.get_object_distance(case.target_body)
    pending = session.pending_candidate
    # The rover does not move after asking, so its current view is the one the model boxed.
    bbox = session._normalize_bbox(pending.target_bbox) if pending is not None else None
    matched_object, iou = match_box(bbox, rover.get_visible_boxes())
    outcome = grade_trial(session.state, distance_m, matched_object, iou, case.target_body)
    return {
        "case": case.name,
        "query": case.query,
        "outcome": outcome,
        "state": session.state,
        "steps": session.step_num,
        "distance_m": distance_m,
        "elapsed_s": elapsed_s,
        "matched_object": matched_object,
        "match_iou": round(iou, 2),
        "final_pose": asdict(rover.get_telemetry().pose),
        "final_candidate": (
            {
                "description": pending.candidate_description,
                "confidence": pending.confidence,
                "target_bbox": pending.target_bbox,
            }
            if pending is not None
            else None
        ),
        "trace": trace,
    }


def print_markdown_report(model: str, results: list[dict[str, Any]], summary: dict[str, float]) -> None:
    print(f"\n## FindBot Eval Report — `{model}`\n")
    print("| Case | Outcome | Boxed (IoU) | Steps | Distance (m) | Time (s) |")
    print("| :--- | :--- | :--- | ---: | ---: | ---: |")
    for r in results:
        print(f"| `{r['case']}` | **{r['outcome']}** | {r['matched_object'] or '-'} ({r['match_iou']:.2f}) | {r['steps']} | {r['distance_m']:.2f} | {r['elapsed_s']:.1f} |")
    print("\n### Summary")
    print(f"- **Success Rate:** {summary['success_rate']:.1f}%")
    print(f"- **Too-Far Rate:** {summary['too_far_rate']:.1f}%")
    print(f"- **Wrong-Object Rate:** {summary['wrong_object_rate']:.1f}%")
    print(f"- **Avg Steps:** {summary['avg_steps']:.2f}")
    print(f"- **Avg Latency / Step:** {summary['avg_step_latency_s']:.2f}s\n")


async def main() -> None:
    parser = argparse.ArgumentParser(description="Run headless FindBot VLM evals in MuJoCo.")
    parser.add_argument("--model-id", default="", help="Model id from models.json (e.g. qwen2.5vl-7b, qwen3.6-35b)")
    parser.add_argument("--model", default=settings.vlm_model, help="Direct Ollama model name if --model-id is not set")
    parser.add_argument("--max-steps", type=int, default=12, help="Max search steps per eval case")
    parser.add_argument("--tag", default="", help="Optional experiment tag (e.g. baseline, v2)")
    parser.add_argument(
        "--save-frames",
        action="store_true",
        help="Capture real MuJoCo camera JPEGs into docs/frames/ for pixel-accurate web replay.",
    )
    parser.add_argument(
        "--scene",
        choices=["classic", "detailed"],
        default="classic",
        help="Which room the camera sees. Layout, physics and sensors are the same in both.",
    )
    args = parser.parse_args()

    mgr: ModelManager | None = None
    if args.model_id:
        mgr = ModelManager()
        print(f"Loading model '{args.model_id}' via ModelManager (35B can take ~1 min)...")
        await mgr.switch(args.model_id)
        if mgr.status != "ready" or mgr.client is None:
            raise RuntimeError(f"Failed to load '{args.model_id}': {mgr.message}")
        vlm: VLMClient = mgr.client
        model_label = args.model_id
    else:
        # Still take the box scale from models.json, so --model and --model-id grade alike.
        spec = next((s for s in load_registry()[0] if s.model == args.model), None)
        vlm = OllamaVLMClient(model=args.model, bbox_space=spec.bbox_space if spec else (1000, 1000))
        model_label = args.model

    rover = SimulatedRover(width=settings.camera_width, height=settings.camera_height, scene=args.scene)
    results: list[dict[str, Any]] = []
    frames_dir: Path | None = None
    frame_prefix = re.sub(r"[^a-zA-Z0-9._-]+", "-", args.tag or model_label)
    if args.scene != "classic" and not args.tag:
        frame_prefix += f"-{args.scene}"  # never overwrite frames from the classic room
    if args.save_frames:
        frames_dir = DOCS_DIR / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)

    try:
        for case in EVAL_CASES:
            print(f"Running [{case.name}] query='{case.query}'...")
            res = await run_single_case(
                rover,
                vlm,
                case,
                max_steps=args.max_steps,
                frames_dir=frames_dir,
                frame_prefix=frame_prefix,
            )
            print(f"  -> {res['outcome']} in {res['steps']} steps (dist={res['distance_m']}m, {res['elapsed_s']}s)")
            results.append(res)
    finally:
        rover.close()
        if mgr is not None:
            await mgr.shutdown()

    summary = summarize_results(results)
    print_markdown_report(model_label, results, summary)

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_model = re.sub(r"[^a-zA-Z0-9._-]+", "-", model_label)
    tag_suffix = f"_{re.sub(r'[^a-zA-Z0-9._-]+', '-', args.tag)}" if args.tag else ""
    out_path = RUNS_DIR / f"{stamp}_{safe_model}{tag_suffix}.json"

    payload = json.dumps(
        {
            "timestamp": stamp,
            "model": model_label,
            "tag": args.tag,
            "scene": args.scene,
            "max_steps": args.max_steps,
            "bbox_scale": 1000,  # boxes in this file are already converted to 0-1000
            "summary": summary,
            "results": results,
        },
        indent=2,
    )
    out_path.write_text(payload, encoding="utf-8")
    print(f"Saved full traced results to {out_path}")

    if args.save_frames:
        docs_runs_dir = DOCS_DIR / "runs"
        docs_runs_dir.mkdir(parents=True, exist_ok=True)
        # Update matching tagged run in docs/runs if present, else write a new live-captured JSON
        existing = list(docs_runs_dir.glob(f"*_{frame_prefix}.json"))
        docs_out = existing[0] if existing else docs_runs_dir / f"{stamp}_{safe_model}{tag_suffix}.json"
        docs_out.write_text(payload, encoding="utf-8")
        print(f"Synced live-framed replay JSON to {docs_out}")


if __name__ == "__main__":
    asyncio.run(main())
