"""The detailed room may change what the camera sees, and nothing else."""

from findbot.sim.rover import SimulatedRover


def drive_a_little(rover: SimulatedRover):
    rover.reset()
    rover.turn(30)
    rover.drive(1.2)
    return rover.get_telemetry()


def test_detailed_room_keeps_physics_sensors_and_objects():
    classic, detailed = SimulatedRover(), SimulatedRover(scene="detailed")
    try:
        a, b = drive_a_little(classic), drive_a_little(detailed)
        assert a.pose == b.pose
        assert a.obstacles == b.obstacles
        assert set(classic.get_visible_boxes()) == set(detailed.get_visible_boxes())
        assert classic.capture_frame_jpeg() != detailed.capture_frame_jpeg()
    finally:
        classic.close()
        detailed.close()
