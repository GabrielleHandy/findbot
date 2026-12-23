"""Offline unit tests for Two-Phase Batch Escalation (no GPU/Ollama needed)."""

from __future__ import annotations

import asyncio

from findbot.agent.schemas import AgentDecision, Sighting
from findbot.agent.session import SearchSession
from findbot.rover.base import ObstacleDistances, RoverPose, RoverTelemetry


def _make_tel() -> RoverTelemetry:
    return RoverTelemetry(
        pose=RoverPose(x=0.0, y=0.0, yaw_deg=90.0, pan_deg=0.0, tilt_deg=0.0),
        obstacles=ObstacleDistances(front=2.0, front_left=2.0, front_right=2.0),
    )


class _FakeStrongVLM:
    """Re-scores saved frames so the 2nd candidate clearly wins."""

    def __init__(self, scores: dict[bytes, float]) -> None:
        self.scores = scores
        self.calls = 0

    async def decide(self, *, image_jpeg: bytes, **_kwargs) -> AgentDecision:
        self.calls += 1
        conf = self.scores[image_jpeg]
        return AgentDecision(
            thought="verified",
            action="ask_user" if conf >= 0.8 else "drive_forward",
            confidence=conf,
            candidate_description=f"verified_{image_jpeg.decode()}",
            target_bbox=[100, 100, 300, 300],
        )


def test_batch_verify_swaps_once_and_reranks() -> None:
    swap_count = 0
    fake_strong = _FakeStrongVLM({b"frameA": 0.40, b"frameB": 0.94})

    async def escalate() -> _FakeStrongVLM:
        nonlocal swap_count
        swap_count += 1
        return fake_strong

    session = SearchSession(rover=None, vlm=None, escalate_vlm=escalate)  # type: ignore[arg-type]
    session.active_target = "red mug"

    s1 = Sighting(step=1, description="blurA", confidence=0.72, rover_x=0, rover_y=0, rover_yaw_deg=90, horiz="center")
    s2 = Sighting(step=2, description="blurB", confidence=0.55, rover_x=0, rover_y=0, rover_yaw_deg=180, horiz="left")
    session.sightings = [s1, s2]
    session.candidate_frames = [(s1, b"frameA"), (s2, b"frameB")]

    winner = asyncio.run(session._batch_verify_candidates(_make_tel()))

    # Exactly ONE expensive model swap, both saved frames verified!
    assert swap_count == 1
    assert fake_strong.calls == 2
    assert winner is s2
    assert s2.confidence == 0.94
    assert s2.description == "verified_frameB"

    # Calling again must NOT trigger a second model swap!
    assert asyncio.run(session._batch_verify_candidates(_make_tel())) is None
    assert swap_count == 1
