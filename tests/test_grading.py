"""Offline tests for the eval grader and the box-scale conversion (no MuJoCo or GPU needed)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from findbot.agent.vlm_client import to_thousand_scale

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))
from run_eval import grade_trial, match_box  # noqa: E402

TRUE_BOXES = {"yellow_notebook": [0.1, 0.7, 0.6, 1.0], "small_blue_ball": [0.8, 0.6, 0.9, 0.7]}


def _grade(bbox: list[float] | None, target: str, distance_m: float = 0.5) -> str:
    matched, iou = match_box(bbox, TRUE_BOXES)
    return grade_trial("awaiting_confirmation", distance_m, matched, iou, target)


def test_box_on_target_and_close_is_success() -> None:
    assert _grade([0.1, 0.7, 0.6, 1.0], "yellow_notebook") == "success"


def test_box_on_another_object_is_wrong_even_when_close() -> None:
    # The real bug: asked for the ball, boxed the notebook, stopped near both.
    assert _grade([0.1, 0.7, 0.6, 1.0], "small_blue_ball") == "wrong_object"


def test_sloppy_box_that_barely_touches_target_is_wrong() -> None:
    assert _grade([0.0, 0.0, 1.0, 1.0], "yellow_notebook") == "wrong_object"


def test_missing_box_is_wrong() -> None:
    assert _grade(None, "yellow_notebook") == "wrong_object"


def test_right_object_too_far_is_false_positive() -> None:
    assert _grade([0.1, 0.7, 0.6, 1.0], "yellow_notebook", distance_m=2.0) == "false_positive"


def test_never_asking_is_timeout() -> None:
    assert grade_trial("idle", 0.5, "yellow_notebook", 0.9, "yellow_notebook") == "timeout"


def test_pixel_boxes_convert_to_thousand_scale() -> None:
    assert to_thousand_scale([518, 392, 1036, 784], (1036, 784)) == pytest.approx([500, 500, 1000, 1000])
    assert to_thousand_scale([], (1036, 784)) == []
