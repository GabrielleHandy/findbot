"""Hardware adapter for the ELEGOO Smart Robot Car V4.0 (ESP32-S3 + Arduino UNO R3).

Talks directly to the local `walle_esp32.ino` Wi-Fi bridge (100% local, zero cloud):
  - GET  http://<host>/capture  -> 640x480 JPEG bytes
  - POST http://<host>/cmd      -> forwards ELEGOO JSON command to Arduino UNO R3

Common ELEGOO stock serial JSON commands:
  - Move:       {"N": 3, "D1": dir, "D2": speed}
                dir: 1=right, 2=left, 3=forward, 4=backward | speed: 0..255 PWM
  - Stop:       {"N": 100}
  - Ultrasonic: {"N": 21, "D1": 2}   -> replies "{<cm>}"
  - Pan servo:  {"N": 5, "D1": 1, "D2": angle_0_to_180}  (90 = center)
"""

from __future__ import annotations

import json
import math
import re
import time

import httpx

from findbot.agent.schemas import BaseModel  # noqa: F401
from findbot.rover.base import ObstacleDistances, RoverInterface, RoverPose, RoverTelemetry

# Conservative defaults for uncalibrated indoor hardware
DEFAULT_PWM_SPEED = 110  # out of 255 — safe living-room speed
MAX_PWM_SPEED = 140
MIN_STOP_DISTANCE_M = 0.25
SECONDS_PER_METER = 2.2  # calibrate on your floor!
SECONDS_PER_DEGREE = 0.0085  # calibrate on your floor!


class ElegooRover(RoverInterface):
    """Sim-to-real drop-in replacement for MuJoCo SimulatedRover."""

    def __init__(self, base_url: str, timeout_s: float = 2.0) -> None:
        self.base_url = base_url.rstrip("/")
        self._client = httpx.Client(timeout=timeout_s)
        self._pose = RoverPose(x=0.0, y=0.0, yaw_deg=90.0, pan_deg=0.0, tilt_deg=0.0)
        self._beacon_active = False
        self._last_front_m = 2.0

    # ------------------------------------------------------------------
    # TODO 1: Send a JSON command to POST {self.base_url}/cmd
    #   - Convert `payload` with `json.dumps(payload)`
    #   - POST it as plain text body (`content=body`) to f"{self.base_url}/cmd"
    #   - Wrap in try / except httpx.HTTPError so a dropped Wi-Fi packet
    #     returns "" instead of crashing the whole search agent!
    # ------------------------------------------------------------------
    def _send_cmd(self, payload: dict[str, int | str]) -> str:
        body= json.dumps(payload)
        try:
            resp = self._client.post(f"{self.base_url}/cmd", content=body)
            resp.raise_for_status()
            return resp.text.strip()
        except httpx.HTTPError:
            return ""

    def _stop_motors(self) -> None:
        """Emergency/guaranteed stop helper."""
        self._send_cmd({"N": 100})

    # ------------------------------------------------------------------
    # TODO 2: Parse noisy ultrasonic reply into meters (float)
    #   - Send `{"N": 21, "D1": 2}` using `self._send_cmd(...)`
    #   - Extract the integer cm value with regex: `re.search(r"(\d+)", raw)`
    #   - If no match OR cm == 0, return `self._last_front_m` (fallback!)
    #   - Otherwise convert cm -> meters, clamp to [0.02, 4.0], save to
    #     `self._last_front_m`, and return it!
    # ------------------------------------------------------------------
    def _read_ultrasonic_m(self) -> float:
        raw = self._send_cmd({"H": "1", "N": 21, "D1": 2})
        # Matches both "{42}" (legacy) and "{1_42}" (2025/2026 V4.0-New firmware)
        parsed = re.search(r"(?:_|\{)(\d+)\}", raw)
        if parsed:
            cm = int(parsed.group(1))
            if cm != 0:
                self._last_front_m = max(0.02, min(4.0, cm / 100.0))

        return self._last_front_m

    # ------------------------------------------------------------------
    # TODO 3: Safe bounded `drive(distance_m)` with `try / finally` stop!
    #   1. If `distance_m > 0`, check `self._read_ultrasonic_m()`.
    #      If front distance <= MIN_STOP_DISTANCE_M, return `self.get_telemetry()`
    #      without moving! (Physical collision safety guard.)
    #   2. Choose direction: `d1 = 3` (forward) if `distance_m >= 0` else `4` (backward).
    #   3. Cap PWM speed: `speed = min(DEFAULT_PWM_SPEED, MAX_PWM_SPEED)`.
    #   4. Compute duration: `duration = min(1.5, abs(distance_m) * SECONDS_PER_METER)`.
    #   5. Inside `try:`: send `{"N": 3, "D1": d1, "D2": speed}` and `time.sleep(duration)`.
    #      Inside `finally:`: ALWAYS call `self._stop_motors()`!
    #   6. Update dead-reckoning pose `self._pose.x` and `self._pose.y` using
    #      `math.cos(math.radians(self._pose.yaw_deg))` and `math.sin(...)`.
    #   7. Return `self.get_telemetry()`.
    # ------------------------------------------------------------------
    def drive(self, distance_m: float) -> RoverTelemetry:
        if distance_m > 0 and self._read_ultrasonic_m() <= MIN_STOP_DISTANCE_M:
            return self.get_telemetry()
        d1 = 3 if distance_m >= 0 else 4
        speed = min(DEFAULT_PWM_SPEED, MAX_PWM_SPEED)
        duration = min(1.5, abs(distance_m) * SECONDS_PER_METER)
        try:
            self._send_cmd({"H": "1", "N": 3, "D1": d1, "D2": speed})
            time.sleep(duration)
        finally:
            self._stop_motors()
        rad = math.radians(self._pose.yaw_deg)
        self._pose.x += distance_m * math.cos(rad)
        self._pose.y += distance_m * math.sin(rad)
        return self.get_telemetry()
        
    def turn(self, angle_deg: float) -> RoverTelemetry:
        """Turn in place (+left / CCW, -right / CW) with guaranteed stop."""
        if abs(angle_deg) < 1.0:
            return self.get_telemetry()
        d1 = 1 if angle_deg > 0 else 2  # V4.0-New: 1=Left, 2=Right
        duration = min(1.2, abs(angle_deg) * SECONDS_PER_DEGREE)
        try:
            self._send_cmd({"H": "1", "N": 3, "D1": d1, "D2": min(DEFAULT_PWM_SPEED, MAX_PWM_SPEED)})
            time.sleep(duration)
        finally:
            self._stop_motors()
        self._pose.yaw_deg = (self._pose.yaw_deg + angle_deg) % 360.0
        return self.get_telemetry()

    def pan_tilt(self, pan_deg: float, tilt_deg: float) -> RoverTelemetry:
        """Aim the single-axis front servo (V4.0-New expects angle * 10, so 90° = 900)."""
        clamped_pan = max(-70.0, min(70.0, pan_deg))
        servo_angle = max(20, min(160, int(round(90.0 + clamped_pan))))
        self._send_cmd({"H": "1", "N": 5, "D1": 1, "D2": servo_angle * 10})
        self._pose.pan_deg = clamped_pan
        self._pose.tilt_deg = max(-35.0, min(35.0, tilt_deg))
        return self.get_telemetry()

    def capture_frame_jpeg(self, camera: str = "rover_cam", quality: int = 85) -> bytes:
        """Fetch a fresh JPEG frame from the ESP32-S3 /capture endpoint."""
        resp = self._client.get(f"{self.base_url}/capture")
        resp.raise_for_status()
        return resp.content

    def get_telemetry(self) -> RoverTelemetry:
        front = self._read_ultrasonic_m()
        return RoverTelemetry(
            pose=RoverPose(
                x=self._pose.x,
                y=self._pose.y,
                yaw_deg=self._pose.yaw_deg,
                pan_deg=self._pose.pan_deg,
                tilt_deg=self._pose.tilt_deg,
            ),
            obstacles=ObstacleDistances(front=front, front_left=front, front_right=front),
            beacon_active=self._beacon_active,
            mode="elegoo",
            status_note="beacon" if self._beacon_active else "live",
        )

    def set_beacon(self, active: bool) -> RoverTelemetry:
        self._beacon_active = active
        return self.get_telemetry()

    def reset(self) -> RoverTelemetry:
        self._stop_motors()
        self._pose = RoverPose(x=0.0, y=0.0, yaw_deg=90.0, pan_deg=0.0, tilt_deg=0.0)
        self._beacon_active = False
        return self.get_telemetry()

    def close(self) -> None:
        try:
            self._stop_motors()
        finally:
            self._client.close()
