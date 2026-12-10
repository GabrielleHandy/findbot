"""Structured output schemas for the FindBot VLM search agent."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class AgentDecision(BaseModel):
    """Structured action returned by the local VLM on every search step."""

    thought: str = Field(
        description="Brief visual observation of what is in the camera frame and why you chose the action."
    )
    action: Literal[
        "ask_user",
        "drive_forward",
        "turn_left",
        "turn_right",
        "backup",
        "pan_tilt",
    ] = Field(description="Next action for the rover.")
    value: float = Field(
        default=0.45,
        description="Distance in meters (0.3 to 1.8) for drive_forward/backup, or angle in degrees (25 to 90) for turn_left/turn_right.",
    )
    pan_deg: float = Field(
        default=0.0,
        description="Camera pan angle in degrees (-70 to 70) when action is pan_tilt.",
    )
    tilt_deg: float = Field(
        default=6.0,
        description="Camera tilt angle in degrees (-30 to 30; positive tilts down, negative tilts up) when action is pan_tilt.",
    )
    candidate_description: str = Field(
        default="",
        description="Short description of the candidate object when action is ask_user.",
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Confidence (0.0 to 1.0) that the visible object matches the user's request. Use 0.0 if not visible.",
    )
    question: str = Field(
        default="",
        description="Friendly confirmation question to send with the photo when action is ask_user.",
    )
    target_bbox: list[float] = Field(
        description="0 to 1000 normalized coordinates ([x1, y1, x2, y2] where 0,0 is top-left and 1000,1000 is bottom-right)"
    )

class RejectedCandidate(BaseModel):
    """Memory of a candidate the user rejected, plus their corrective feedback."""

    description: str
    user_feedback: str
    rover_x: float
    rover_y: float
    rover_yaw_deg: float

class Sighting(BaseModel):
    step:int
    description: str
    confidence: float
    rover_x: float
    rover_y: float
    rover_yaw_deg: float
    horiz: Literal["left", "center", "right"] = Field(description="Horizontal position of the sighting.")