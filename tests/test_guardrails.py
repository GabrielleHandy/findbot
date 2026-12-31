"""Unit tests for FindBot's deterministic guardrails (pytest)."""

import pytest

from findbot.agent.session import SearchSession
from findbot.rover.base import ObstacleDistances, RoverPose, RoverTelemetry
from findbot.agent.schemas import Sighting


@pytest.fixture
def session() -> SearchSession:
    """Like Jest's beforeEach: gives every test a fresh SearchSession (no MuJoCo/Ollama needed)."""
    return SearchSession(rover=None, vlm=None)  # type: ignore[arg-type]


def make_telemetry(
    front: float = 2.0,
    front_left: float = 2.0,
    front_right: float = 2.0,
) -> RoverTelemetry:
    """Helper to build a RoverTelemetry snapshot with custom obstacle distances."""
    return RoverTelemetry(
        pose=RoverPose(x=0.0, y=0.0, yaw_deg=90.0, pan_deg=0.0, tilt_deg=6.0),
        obstacles=ObstacleDistances(
            front=front,
            front_left=front_left,
            front_right=front_right,
        ),
    )


# --- Test 1 (Done together!) ---
def test_normalize_bbox_1000_scale(session: SearchSession) -> None:
    result = session._normalize_bbox([200, 820, 330, 990])

    assert result == pytest.approx([0.2, 0.82, 0.33, 0.99])

# --- Test 2 (Your turn!) ---
# Check that [] and an inverted box like [800, 500, 200, 900] both return None.
def test_normalize_bbox_invalid(session: SearchSession) -> None:
    emptyResult = session._normalize_bbox([])
    invertedResult = session._normalize_bbox([800, 500, 200, 900])

    assert emptyResult is None
    assert invertedResult is None

# --- Test 3 (Your turn!) ---
# Small centered box [450, 450, 550, 550] with clear front=2.0 ->
# override == "true" and action == "drive_forward"
def test_bbox_guardrail_drives_when_centered_and_far(session: SearchSession) -> None:
    test_tel = make_telemetry()    
    result = session._bbox_guardrail([450, 450, 550, 550], test_tel)

    assert result
    assert result["override"] == "true"
    assert result["action"] == "drive_forward"

# --- Test 4 (Your turn!) ---
# Small left-side box [50, 450, 150, 550] with clear front=2.0 ->
# override == "true" and action == "turn_left"
def test_bbox_guardrail_turns_left_when_off_center(session: SearchSession) -> None:
    test_tel = make_telemetry()    
    result = session._bbox_guardrail([50, 450, 150, 550], test_tel)
    assert result 
    assert result["override"] == "true"
    assert result["action"] == "turn_left"

# --- Test 5 (Your turn!) ---
# Check both cases of session._avoid_obstacles(tel):
#   1) front=0.2 -> ("backup", 0.35)
#   2) front=0.5, front_left=0.3, front_right=1.2 -> ("turn_right", 45.0)
def test_avoid_obstacles(session: SearchSession) -> None:
    test_tel = make_telemetry(front = .2)    
   
    assert session._avoid_obstacles(test_tel) == ("backup", .35)

    test_tel = make_telemetry(.5, .3,1.2)
    assert session._avoid_obstacles(test_tel) == ("turn_right", 45)

def test_recover_best_sighting(session):
    tel = make_telemetry()
    weakest = Sighting(step=1, description="blur", confidence=0.50, rover_x=0, rover_y=0, rover_yaw_deg=180, horiz="center")
    closest = Sighting(step=2, description="mug", confidence=0.90, rover_x=0, rover_y=0, rover_yaw_deg=20, horiz="center")
    runner_up = Sighting(step=3, description="mug?", confidence=0.90, rover_x=0, rover_y=0, rover_yaw_deg=200, horiz="center")
    
    session.sightings= [weakest]
        
    assert session._recover_best_sighting(tel) is None
    
    session.sightings= [weakest, closest, runner_up]

    assert session._recover_best_sighting(tel) == ("turn_right", 70.0)


def test_dry_spell_triggers_local_vantage_rescan(session: SearchSession) -> None:
    session.initial_scan_turns = 3  # initial scan already finished
    assert session._check_dry_spell_rescan(False) is False  # 1
    assert session._check_dry_spell_rescan(False) is False  # 2
    assert session._check_dry_spell_rescan(True) is False   # sighting resets streak!
    assert session.dry_steps == 0
    for _ in range(3):
        assert session._check_dry_spell_rescan(False) is False
    # 4th dry step triggers an in-place 360° vantage re-scan
    assert session._check_dry_spell_rescan(False) is True
    assert session.initial_scan_turns == 0
    assert session.dry_steps == 0


# --- Exp 10: distance from the box, and not driving past things ---
def test_floor_distance_from_bottom_of_box(session: SearchSession) -> None:
    # Red mug as seen from the start spot: its bottom edge is at row 293 of 480, about 1.25m ahead.
    assert session._floor_distance([0.87, 0.55, 0.93, 293 / 480], make_telemetry()) == pytest.approx(1.25, abs=0.05)


def test_floor_distance_unknown_for_raised_objects(session: SearchSession) -> None:
    assert session._floor_distance([0.45, 0.38, 0.49, 0.41], make_telemetry()) is None


def test_guardrail_stops_short_of_floor_object(session: SearchSession) -> None:
    result = session._bbox_guardrail([450, 570, 550, 610], make_telemetry(front=3.0))
    assert result["action"] == "drive_forward"
    assert result["value"] == pytest.approx(0.65, abs=0.05)  # about 1.25m away, stop 0.6m short


def test_guardrail_takes_small_steps_at_raised_objects(session: SearchSession) -> None:
    result = session._bbox_guardrail([450, 380, 490, 415], make_telemetry(front=3.0))
    assert (result["action"], result["value"]) == ("drive_forward", 0.6)


def test_guardrail_lets_it_ask_when_blocked(session: SearchSession) -> None:
    result = session._bbox_guardrail([450, 310, 490, 380], make_telemetry(front=0.04))
    assert result["override"] == "false"
