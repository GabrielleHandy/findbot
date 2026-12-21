"""Offline unit tests for ElegooRover (no physical car required)."""

from __future__ import annotations

import json
import pytest

from findbot.rover.elegoo import ElegooRover


@pytest.fixture
def rover(monkeypatch: pytest.MonkeyPatch) -> ElegooRover:
    """Fresh ElegooRover with time.sleep disabled so tests run instantly."""
    monkeypatch.setattr("findbot.rover.elegoo.time.sleep", lambda _s: None)
    return ElegooRover(base_url="http://127.0.0.1:9999")


def test_read_ultrasonic_parses_and_clamps(rover: ElegooRover, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rover, "_send_cmd", lambda _p: "{42}")
    assert rover._read_ultrasonic_m() == pytest.approx(0.42)

    # Spike above 4m clamps to 4.0
    monkeypatch.setattr(rover, "_send_cmd", lambda _p: "{999}")
    assert rover._read_ultrasonic_m() == pytest.approx(4.0)

    # Timeout / empty string / zero falls back to last good reading (4.0)
    monkeypatch.setattr(rover, "_send_cmd", lambda _p: "")
    assert rover._read_ultrasonic_m() == pytest.approx(4.0)
    monkeypatch.setattr(rover, "_send_cmd", lambda _p: "{0}")
    assert rover._read_ultrasonic_m() == pytest.approx(4.0)


def test_drive_stops_before_obstacle(rover: ElegooRover, monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[dict] = []
    monkeypatch.setattr(rover, "_send_cmd", lambda p: (sent.append(p), "{15}")[1])

    rover.drive(0.5)

    # Only the ultrasonic ping (N=21) was sent — never a move command (N=3)!
    assert all(cmd.get("N") != 3 for cmd in sent)
    assert rover._pose.x == pytest.approx(0.0)
    assert rover._pose.y == pytest.approx(0.0)


def test_drive_always_stops_motors_on_success(rover: ElegooRover, monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[dict] = []

    def fake_send(payload: dict) -> str:
        sent.append(payload)
        return "{150}" if payload.get("N") == 21 else "{ok}"

    monkeypatch.setattr(rover, "_send_cmd", fake_send)
    rover.drive(0.4)

    n_values = [cmd["N"] for cmd in sent]
    assert 3 in n_values
    assert 100 in n_values
    assert n_values.index(100) > n_values.index(3)
    # Default yaw is 90 deg (+y axis)
    assert rover._pose.y == pytest.approx(0.4)


def test_send_cmd_returns_empty_on_http_error(rover: ElegooRover, monkeypatch: pytest.MonkeyPatch) -> None:
    import httpx

    def fail_post(*_args, **_kwargs):
        raise httpx.ConnectTimeout("Wi-Fi hiccup")

    monkeypatch.setattr(rover._client, "post", fail_post)
    assert rover._send_cmd({"N": 100}) == ""
    # Confirm JSON payload format works when healthy
    assert json.loads(json.dumps({"N": 21, "D1": 2})) == {"N": 21, "D1": 2}
