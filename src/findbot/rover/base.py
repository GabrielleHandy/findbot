"""Hardware-agnostic rover interface so SimRover and PiRover are drop-in swaps."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass
class ObstacleDistances:
    """Ultrasonic / Time-of-Flight distance readings in meters."""

    front: float
    front_left: float
    front_right: float


@dataclass
class RoverPose:
    """Rover world/odometry pose and pan-tilt camera angles."""

    x: float
    y: float
    yaw_deg: float
    pan_deg: float
    tilt_deg: float


@dataclass
class RoverTelemetry:
    """Snapshot of rover state sent to the web UI and search agent."""

    pose: RoverPose
    obstacles: ObstacleDistances
    beacon_active: bool = False
    mode: str = "sim"
    status_note: str = "idle"
    extra: dict[str, object] = field(default_factory=dict)


class RoverInterface(ABC):
    """Abstract interface shared by MuJoCo SimulatedRover and real PiRover."""

    @abstractmethod
    def drive(self, distance_m: float) -> RoverTelemetry:
        """Drive forward (>0) or backward (<0) in meters, stopping early if blocked."""

    @abstractmethod
    def turn(self, angle_deg: float) -> RoverTelemetry:
        """Turn in place in degrees (+left / CCW, -right / CW)."""

    @abstractmethod
    def pan_tilt(self, pan_deg: float, tilt_deg: float) -> RoverTelemetry:
        """Aim the elevated pan-tilt camera (pan: -70..70, tilt: -35..35 deg)."""

    @abstractmethod
    def capture_frame_jpeg(self, camera: str = "rover_cam", quality: int = 85) -> bytes:
        """Capture an RGB frame as JPEG bytes."""

    @abstractmethod
    def get_telemetry(self) -> RoverTelemetry:
        """Return current pose, obstacle distances, and beacon status."""

    @abstractmethod
    def set_beacon(self, active: bool) -> RoverTelemetry:
        """Toggle beacon mode (chime + blinking LED) when the item is confirmed."""

    @abstractmethod
    def reset(self) -> RoverTelemetry:
        """Reset rover state (re-randomizes or resets room in sim; stops motors on Pi)."""

    @abstractmethod
    def close(self) -> None:
        """Release resources cleanly."""
