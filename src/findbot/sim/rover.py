"""MuJoCo SimulatedRover implementing RoverInterface."""

from __future__ import annotations

import io
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, TypeVar

import mujoco
import numpy as np
from PIL import Image

from findbot.rover.base import ObstacleDistances, RoverInterface, RoverPose, RoverTelemetry

SCENE_XML = Path(__file__).parent / "room.xml"
# Rooms the camera can look into. Physics and distance sensors always use room.xml.
SCENES = {"classic": SCENE_XML, "detailed": Path(__file__).parent / "room_detailed.xml"}
T = TypeVar("T")


class SimulatedRover(RoverInterface):
    """Thread-safe MuJoCo mobile rover with pan-tilt camera, rangefinders, and beacon LED.

    All MuJoCo + OpenGL rendering calls are pinned to a single dedicated OS thread
    because Windows OpenGL (WGL/GLFW) contexts are strictly thread-affine.
    """

    def __init__(self, width: int = 640, height: int = 480, scene: str = "classic") -> None:
        self._scene_xml = SCENES[scene]
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mujoco-gl")
        self._width = width
        self._height = height
        self._beacon_active = False
        self._status_note = "ready (sim)"

        # Target pose state (world coordinates)
        self._target_x = 0.0
        self._target_y = 0.0
        self._target_yaw = 0.0
        self._target_pan = 0.0
        self._target_tilt = 0.0

        self._run(self._init_on_gl_thread)
        self.reset()

    def _run(self, fn: Callable[[], T]) -> T:
        return self._executor.submit(fn).result()

    def _init_on_gl_thread(self) -> None:
        self._model = mujoco.MjModel.from_xml_path(str(SCENE_XML))
        self._data = mujoco.MjData(self._model)
        # The camera renders from a second model when a different room is chosen, so a new
        # look can never change how the rover drives or what its distance sensors read.
        if self._scene_xml == SCENE_XML:
            self._view_model, self._view_data = self._model, self._data
        else:
            self._view_model = mujoco.MjModel.from_xml_path(str(self._scene_xml))
            self._view_data = mujoco.MjData(self._view_model)
        self._renderer = mujoco.Renderer(self._view_model, height=self._height, width=self._width)
        self._scene_option = mujoco.MjvOption()
        self._scene_option.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = False

    def _sync_view(self) -> None:
        """Put the camera's model in the same pose as the physics model."""
        mujoco.mj_forward(self._model, self._data)
        if self._view_data is not self._data:
            self._view_data.qpos[:] = self._data.qpos
            mujoco.mj_forward(self._view_model, self._view_data)

    def _sync_targets_from_data(self) -> None:
        self._target_x = float(self._data.joint("rover_x").qpos[0])
        self._target_y = float(self._data.joint("rover_y").qpos[0])
        self._target_yaw = float(self._data.joint("rover_yaw").qpos[0])
        self._target_pan = float(self._data.joint("cam_pan").qpos[0])
        self._target_tilt = float(self._data.joint("cam_tilt").qpos[0])

    def _apply_controls_and_step(self, n_steps: int = 35) -> None:
        self._data.actuator("act_x").ctrl = self._target_x
        self._data.actuator("act_y").ctrl = self._target_y
        self._data.actuator("act_yaw").ctrl = self._target_yaw
        self._data.actuator("act_pan").ctrl = self._target_pan
        self._data.actuator("act_tilt").ctrl = self._target_tilt
        for _ in range(n_steps):
            mujoco.mj_step(self._model, self._data)

    def _read_obstacles_unlocked(self) -> ObstacleDistances:
        def _val(name: str) -> float:
            raw = float(self._data.sensor(name).data[0])
            return 3.5 if raw < 0 else round(raw, 2)

        return ObstacleDistances(
            front=_val("rf_front"),
            front_left=_val("rf_left"),
            front_right=_val("rf_right"),
        )

    def _build_telemetry_unlocked(self) -> RoverTelemetry:
        # World rover pos = initial body pos (-0.2, -1.65) + slide joint offsets
        body_pos = self._data.body("rover").xpos.copy()
        yaw_deg = math.degrees(float(self._data.joint("rover_yaw").qpos[0])) % 360.0
        pan_deg = math.degrees(float(self._data.joint("cam_pan").qpos[0]))
        tilt_deg = math.degrees(float(self._data.joint("cam_tilt").qpos[0]))
        return RoverTelemetry(
            pose=RoverPose(
                x=round(float(body_pos[0]), 2),
                y=round(float(body_pos[1]), 2),
                yaw_deg=round(yaw_deg, 1),
                pan_deg=round(pan_deg, 1),
                tilt_deg=round(tilt_deg, 1),
            ),
            obstacles=self._read_obstacles_unlocked(),
            beacon_active=self._beacon_active,
            mode="sim",
            status_note=self._status_note,
        )

    def reset(self) -> RoverTelemetry:
        def _op() -> RoverTelemetry:
            mujoco.mj_resetData(self._model, self._data)
            # Face into the room (+Y direction, yaw = +90 deg)
            self._data.joint("rover_yaw").qpos = math.radians(90.0)
            self._data.joint("cam_pan").qpos = 0.0
            # Slight downward tilt so floor + coffee table are both visible
            self._data.joint("cam_tilt").qpos = math.radians(6.0)
            mujoco.mj_forward(self._model, self._data)
            self._sync_targets_from_data()
            self._apply_controls_and_step(10)
            self._beacon_active = False
            self._model.geom("beacon_led").rgba[:] = [0.35, 0.35, 0.38, 1.0]
            self._status_note = "ready (sim)"
            return self._build_telemetry_unlocked()

        return self._run(_op)

    def drive(self, distance_m: float) -> RoverTelemetry:
        distance_m = max(-2, min(2, float(distance_m)))

        def _op() -> RoverTelemetry:
            yaw = float(self._data.joint("rover_yaw").qpos[0])
            step_size = 0.08
            n_chunks = max(1, int(math.ceil(abs(distance_m) / step_size)))
            sign = 1.0 if distance_m >= 0 else -1.0
            chunk_d = distance_m / n_chunks
            stopped_early = False

            for _ in range(n_chunks):
                if sign > 0:
                    obs = self._read_obstacles_unlocked()
                    if obs.front < 0.28:
                        stopped_early = True
                        break
                self._target_x = max(-2.1, min(2.1, self._target_x + chunk_d * math.cos(yaw)))
                self._target_y = max(-2.1, min(2.1, self._target_y + chunk_d * math.sin(yaw)))
                self._apply_controls_and_step(20)

            self._sync_targets_from_data()
            self._status_note = "obstacle ahead — stopped early" if stopped_early else f"drove {distance_m:+.2f}m"
            return self._build_telemetry_unlocked()

        return self._run(_op)

    def turn(self, angle_deg: float) -> RoverTelemetry:
        angle_deg = max(-180.0, min(180.0, float(angle_deg)))

        def _op() -> RoverTelemetry:
            self._target_yaw += math.radians(angle_deg)
            self._apply_controls_and_step(45)
            self._sync_targets_from_data()
            self._status_note = f"turned {angle_deg:+.0f} deg"
            return self._build_telemetry_unlocked()

        return self._run(_op)

    def pan_tilt(self, pan_deg: float, tilt_deg: float) -> RoverTelemetry:
        pan_deg = max(-70.0, min(70.0, float(pan_deg)))
        tilt_deg = max(-35.0, min(35.0, float(tilt_deg)))

        def _op() -> RoverTelemetry:
            self._target_pan = math.radians(pan_deg)
            self._target_tilt = math.radians(tilt_deg)
            self._apply_controls_and_step(30)
            self._sync_targets_from_data()
            self._status_note = f"camera pan {pan_deg:+.0f}°, tilt {tilt_deg:+.0f}°"
            return self._build_telemetry_unlocked()

        return self._run(_op)

    def capture_frame_jpeg(self, camera: str = "rover_cam", quality: int = 85) -> bytes:
        cam_name = camera if camera in ("rover_cam", "overhead_cam") else "rover_cam"

        def _op() -> bytes:
            self._sync_view()
            self._renderer.update_scene(
                self._view_data, camera=cam_name, scene_option=self._scene_option
            )
            rgb: np.ndarray = self._renderer.render().copy()
            img = Image.fromarray(rgb)
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=quality)
            return buf.getvalue()

        return self._run(_op)

    def get_telemetry(self) -> RoverTelemetry:
        return self._run(self._build_telemetry_unlocked)

    def get_object_distance(self, body_name: str) -> float:
        """Return exact 2D ground-truth distance (meters) from rover to a named room body."""
        def _op() -> float:
            mujoco.mj_forward(self._model, self._data)
            rover_xy = self._data.body("rover").xpos[:2].copy()
            target_xy = self._data.body(body_name).xpos[:2].copy()
            return round(float(np.linalg.norm(rover_xy - target_xy)), 3)

        return self._run(_op)

    def get_visible_boxes(self) -> dict[str, list[float]]:
        """Return the true box of every object in view, as {body_name: [x1, y1, x2, y2]} from 0 to 1.

        Eval-only answer key: MuJoCo renders an image where each pixel holds the id of the
        shape it belongs to, so hidden parts of an object are correctly left out.
        """
        def _op() -> dict[str, list[float]]:
            self._sync_view()
            self._renderer.enable_segmentation_rendering()
            try:
                self._renderer.update_scene(
                    self._view_data, camera="rover_cam", scene_option=self._scene_option
                )
                seg = self._renderer.render().copy()
            finally:
                self._renderer.disable_segmentation_rendering()

            # Each pixel is (object id, object type). Keep shapes ("geoms"), then map shape -> body.
            ids, types = seg[..., 0], seg[..., 1]
            is_geom = types == int(mujoco.mjtObj.mjOBJ_GEOM)
            pixel_body = np.where(is_geom, self._view_model.geom_bodyid[np.where(is_geom, ids, 0)], 0)

            rover_id = self._view_model.body("rover").id
            boxes: dict[str, list[float]] = {}
            for body_id in np.unique(pixel_body):
                # Body 0 is the room itself (floor, walls). Skip it and the rover's own parts.
                if body_id == 0 or self._view_model.body_rootid[body_id] == rover_id:
                    continue
                ys, xs = np.where(pixel_body == body_id)
                boxes[self._view_model.body(int(body_id)).name] = [
                    float(xs.min()) / self._width,
                    float(ys.min()) / self._height,
                    float(xs.max() + 1) / self._width,
                    float(ys.max() + 1) / self._height,
                ]
            return boxes

        return self._run(_op)

    def set_beacon(self, active: bool) -> RoverTelemetry:
        def _op() -> RoverTelemetry:
            self._beacon_active = bool(active)
            if self._beacon_active:
                self._model.geom("beacon_led").rgba[:] = [0.1, 1.0, 0.45, 1.0]
                self._status_note = "BEACON ACTIVE — item found!"
            else:
                self._model.geom("beacon_led").rgba[:] = [0.35, 0.35, 0.38, 1.0]
                self._status_note = "beacon off"
            mujoco.mj_forward(self._model, self._data)
            return self._build_telemetry_unlocked()

        return self._run(_op)

    def close(self) -> None:
        try:
            self._run(self._renderer.close)
        finally:
            self._executor.shutdown(wait=True)
