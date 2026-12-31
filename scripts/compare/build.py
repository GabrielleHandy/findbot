"""Render the two comparison views shown on the demo page. Does not touch the sim or the evals.

The graded runs saved pictures but not camera positions, so the positions in poses.json were
recovered by replaying each run in the sim until the pictures matched.

    cd scripts/compare && npm install && cd ../..
    uv run python scripts/compare/build.py
"""
import hashlib
import json
import subprocess
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
OUT = ROOT / "docs" / "compare"
FIRST_SIM_COMMIT = "39e0be7"  # the first version of room.xml
RUNS = {
    "7b": "20261229_215923_qwen2.5vl-7b_exp7-graded-run3.json",
    "35b": "20261229_223717_qwen3.6-35b_exp7-35b-graded-run3.json",
}


def main() -> None:
    xml = subprocess.check_output(
        ["git", "show", f"{FIRST_SIM_COMMIT}:src/findbot/sim/room.xml"], cwd=ROOT, text=True
    )
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, 480, 640)
    option = mujoco.MjvOption()
    option.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = False
    camera = model.camera("rover_cam").id

    poses = json.loads((HERE / "poses.json").read_text())
    for folder in ("first", "fresh"):
        (OUT / folder).mkdir(parents=True, exist_ok=True)

    views: dict[str, str] = {}  # recorded frame path -> rendered view id
    jobs = []  # camera positions for the three.js renderer
    done = set()
    for key, filename in RUNS.items():
        results = json.loads((ROOT / "docs" / "runs" / filename).read_text())["results"]
        for result in results:
            for event, qpos in zip(result["trace"], poses[f"{key}:{result['case']}"], strict=True):
                view = hashlib.sha1(np.round(qpos, 2).tobytes()).hexdigest()[:10]
                views[event["frame"]] = view
                if view in done:
                    continue
                done.add(view)
                data.qpos[:] = qpos
                mujoco.mj_forward(model, data)
                renderer.update_scene(data, camera="rover_cam", scene_option=option)
                Image.fromarray(renderer.render()).save(OUT / "first" / f"{view}.jpg", quality=82)
                jobs.append(
                    {
                        "pos": data.cam_xpos[camera].tolist(),
                        "mat": data.cam_xmat[camera].tolist(),
                        "out": str(OUT / "fresh" / f"{view}.jpg"),
                    }
                )
    renderer.close()

    (OUT / "views.json").write_text(json.dumps(views, separators=(",", ":")))
    (HERE / "jobs.json").write_text(json.dumps(jobs))
    subprocess.run(["node", "shoot.js", "jobs.json"], cwd=HERE, check=True)


if __name__ == "__main__":
    main()
