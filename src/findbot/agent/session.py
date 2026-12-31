"""Stateful search session orchestrating RoverInterface + OllamaVLMClient + human feedback."""

from __future__ import annotations

import asyncio
import base64
from dataclasses import asdict
from typing import Any, Awaitable, Callable
import math
from findbot.agent.schemas import AgentDecision, RejectedCandidate, Sighting
from findbot.agent.vlm_client import VLMClient
from findbot.config import settings
from findbot.rover.base import RoverInterface

EventCallback = Callable[[dict[str, Any]], Awaitable[None]]

# Simulator camera. On the real car these have to be measured before the estimate is used.
CAMERA_HEIGHT_M = 0.325
CAMERA_FOV_DEG = 68.0  # vertical field of view

SMALL_BOX = 0.16          # a box smaller than this (both sides) means "probably far away"
CLOSE_ENOUGH_M = 0.9      # floor object this near: stop and ask
STOP_SHORT_M = 0.6        # when driving at a floor object, aim to stop this far from it
RAISED_STEP_M = 0.6       # distance unknown: move a little, then look again


class SearchSession:
    """Manages the explore -> confirm -> refine -> beacon lifecycle."""

    def __init__(
        self,
        rover: RoverInterface,
        vlm: VLMClient,
        escalate_vlm: Callable[[], Awaitable[VLMClient | None]] | None = None,
    ) -> None:
        self.rover = rover
        self.vlm = vlm
        self._escalate_vlm = escalate_vlm
        self._listeners: set[EventCallback] = set()
        self._task: asyncio.Task[None] | None = None

        self.state: str = "idle"  # idle | searching | awaiting_confirmation | found
        self.target_query: str = ""
        self.refinements: list[str] = []
        self.rejections: list[RejectedCandidate] = []
        self.recent_actions: list[str] = []
        self.step_num: int = 0
        self.pending_candidate: AgentDecision | None = None
        self.pending_image_b64: str | None = None
        self.visited_locations: set[tuple[float, float]] = set()  # (x, y) coordinates of visited rover poses
        self.sightings: list[Sighting] = []
        self.candidate_frames: list[tuple[Sighting, bytes]] = []
        self.escalated: bool = False
        self.stuck_turns:int = 0
        self.last_drive_stalled:bool = False
        self.initial_scan_turns:int = 0
        self.dry_steps: int = 0


    def add_listener(self, cb: EventCallback) -> None:
        self._listeners.add(cb)

    def remove_listener(self, cb: EventCallback) -> None:
        self._listeners.discard(cb)

    async def _emit(self, event: dict[str, Any]) -> None:
        dead: list[EventCallback] = []
        for cb in list(self._listeners):
            try:
                await cb(event)
            except Exception:
                dead.append(cb)
        for cb in dead:
            self._listeners.discard(cb)

    def snapshot(self) -> dict[str, Any]:
        tel = self.rover.get_telemetry()
        return {
            "type": "state",
            "state": self.state,
            "target_query": self.target_query,
            "refinements": list(self.refinements),
            "step_num": self.step_num,
            "telemetry": asdict(tel),
            "pending_candidate": (
                {
                    "description": self.pending_candidate.candidate_description,
                    "question": self.pending_candidate.question
                    or f"Is this your {self.target_query}?",
                    "confidence": self.pending_candidate.confidence,
                    "image_b64": self.pending_image_b64,
                    "target_bbox": self._normalize_bbox(self.pending_candidate.target_bbox),
                }
                if self.pending_candidate and self.state == "awaiting_confirmation"
                else None
            ),
        }

    async def start_search(self, query: str) -> None:
        await self.stop()
        self.rover.set_beacon(False)
        self.target_query = query.strip()
        self.refinements = []
        self.rejections = []
        self.recent_actions = []
        self.step_num = 0
        self.pending_candidate = None
        self.pending_image_b64 = None
        self.state = "searching"
        self.visited_locations = set()
        self.active_target:str = self.target_query
        self.sightings = []
        self.candidate_frames = []
        self.escalated = False
        self.stuck_turns = 0
        self.initial_scan_turns = 0
        self.dry_steps = 0
        self.last_drive_stalled = False


        await self._emit(
            {
                "type": "chat",
                "sender": "bot",
                "text": f"On it! Looking for: {self.target_query}. I'll send you a photo as soon as I spot a candidate.",
            }
        )
        await self._emit(self.snapshot())
        self._task = asyncio.create_task(self._search_loop())

    async def handle_confirmation(self, confirmed: bool, feedback: str = "") -> None:
        if self.state != "awaiting_confirmation":
            return

        if confirmed:
            self.state = "found"
            self.pending_candidate = None
            self.pending_image_b64 = None
            self.rover.set_beacon(True)
            await self._emit(
                {
                    "type": "chat",
                    "sender": "bot",
                    "text": "Awesome — Beacon Mode ON! Follow my chime and blinking LED to grab it.",
                }
            )
            await self._emit(self.snapshot())
            return

        # User said NO (optionally with extra specification like "no, it's bigger than that")
        tel = self.rover.get_telemetry()
        fb_clean = feedback.strip() or "Not the right object."
        if self.pending_candidate:
            self.rejections.append(
                RejectedCandidate(
                    description=self.pending_candidate.candidate_description or "previous object",
                    user_feedback=fb_clean,
                    rover_x=tel.pose.x,
                    rover_y=tel.pose.y,
                    rover_yaw_deg=tel.pose.yaw_deg,
                )
            )
        if feedback.strip():
            self.refinements.append(feedback.strip())
            self.active_target = await self.vlm.rewrite_target_description(
                self.active_target,
                self.rejections,
                self.refinements
            )
            await self._emit(
                {
                    "type": "chat",
                    "sender": "bot",
                    "text": f"Thanks for the feedback! I've updated my search criteria to: {self.active_target}.",
                }
            )

        self.pending_candidate = None
        self.pending_image_b64 = None
        self.state = "searching"

        # Turn away slightly from the rejected object so the next frame explores fresh ground
        await asyncio.to_thread(self.rover.turn, 55.0)
        self.recent_actions.append("turn_left(55° after rejection)")

        await self._emit(
            {
                "type": "chat",
                "sender": "bot",
                "text": f"Got it — noted ({fb_clean}). Turning away and continuing the search!",
            }
        )
        await self._emit(self.snapshot())
        self._task = asyncio.create_task(self._search_loop())

    async def stop(self) -> None:
        if self._task and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        self._task = None
        if self.state == "searching":
            self.state = "idle"
        await self._emit(self.snapshot())

    async def manual_control(self, cmd: str, value: float = 0.0, tilt: float = 6.0) -> None:
        """Pause autonomous search and execute a manual rescue/joystick command."""
        if self.state == "searching":
            await self.stop()

        if cmd == "forward":
            await asyncio.to_thread(self.rover.drive, value or 0.35)
        elif cmd == "backward":
            await asyncio.to_thread(self.rover.drive, -(value or 0.35))
        elif cmd == "left":
            await asyncio.to_thread(self.rover.turn, value or 35.0)
        elif cmd == "right":
            await asyncio.to_thread(self.rover.turn, -(value or 35.0))
        elif cmd == "pan_tilt":
            await asyncio.to_thread(self.rover.pan_tilt, value, tilt)
        elif cmd == "beacon_off":
            await asyncio.to_thread(self.rover.set_beacon, False)
            self.state = "idle"
        elif cmd == "reset":
            await self.stop()
            await asyncio.to_thread(self.rover.reset)
            self.state = "idle"
            self.pending_candidate = None
            self.pending_image_b64 = None

        await self._emit(self.snapshot())
    async def resume_search(self) -> None:
        """Resume the search after a manual control pause."""
        if self.state == "idle" and self.target_query:
            self.state = "searching"
            await self._emit(
                {
                    "type": "chat",
                    "sender": "bot",
                    "text": f"Resuming search for: {self.target_query}.",
                }
            )
            await self._emit(self.snapshot())
            self._task = asyncio.create_task(self._search_loop())
    async def _search_loop(self) -> None:
        try:
            while self.state == "searching" and self.step_num < settings.max_search_steps:
                self.step_num += 1
                tel = await asyncio.to_thread(self.rover.get_telemetry)
                frame_jpg = await asyncio.to_thread(self.rover.capture_frame_jpeg, "rover_cam", 82)
                location_key = (round(tel.pose.x/ settings.rover_grid_size), round(tel.pose.y/ settings.rover_grid_size))
                already_visited = location_key in self.visited_locations

                self.visited_locations.add(location_key)
                await self._emit(
                    {
                        "type": "log",
                        "step": self.step_num,
                        "text": f"Step {self.step_num}: Analyzing view with {self.vlm.model}..." if not already_visited else f"Step {self.step_num}: Already visited this location ({location_key}), turning to explore new ground...",
                    }
                )

                try:
                    decision = await self.vlm.decide(
                        image_jpeg=frame_jpg,
                        target_query=self.active_target,
                        refinements=self.refinements,
                        rejections=self.rejections,
                        telemetry=tel,
                        step_num=self.step_num,
                        recent_actions=self.recent_actions,
                        visited_count=len(self.visited_locations),
                        already_visited=already_visited,
                        sightings = self.sightings
                    )
                    self.recent_actions.append(
                        f"Step {self.step_num} [{decision.action} conf={decision.confidence:.2f}]: {decision.thought}"
                    )
                    bbox = self._normalize_bbox(decision.target_bbox)
                    saw_candidate = decision.confidence >= .45 or bbox is not None
                    if saw_candidate:
                        sighting = Sighting(
                            step=self.step_num,
                            description=decision.candidate_description or "unknown object",
                            confidence=decision.confidence,
                            rover_x=tel.pose.x,
                            rover_y=tel.pose.y,
                            rover_yaw_deg=tel.pose.yaw_deg,
                            horiz="left" if bbox and (bbox[0] + bbox[2]) / 2 < 0.33 else "right" if bbox and (bbox[0] + bbox[2]) / 2 > 0.66 else "center",
                        )
                        self.sightings.append(sighting)
                        self.candidate_frames.append((sighting, frame_jpg))
                    if self._check_dry_spell_rescan(saw_candidate):
                        await self._emit(
                            {
                                "type": "log",
                                "step": self.step_num,
                                "text": "Dry spell (4 steps without a sighting) — starting a local 360° vantage scan...",
                            }
                        )
                    if self.initial_scan_turns < 3 and decision.confidence < 0.45 and decision.action != "ask_user":
                        scan = await self._scan_room()
                        if scan is not None:
                            decision.action, decision.value = scan
                    elif decision.confidence < 0.60 and decision.action != "ask_user":
                        # Phase 2: if the 360° scan finished without a high-confidence hit,
                        # swap to the bigger VLM ONCE to batch-verify every saved frame!
                        if self.initial_scan_turns >= 3 and not self.escalated and self._escalate_vlm:
                            await self._batch_verify_candidates(tel)
                        recovery = self._recover_best_sighting(tel)
                        if recovery is not None:
                            decision.action, decision.value = recovery

                except Exception as exc:
                    await self._emit(
                        {
                            "type": "chat",
                            "sender": "system",
                            "text": (
                                f"Local VLM error ({exc}) from {self.vlm.model}. "
                                "Check the model selector at the top: it should say Ready."
                            ),
                        }
                    )
                    self.state = "idle"
                    await self._emit(self.snapshot())
                    return

                await self._emit(
                    {
                        "type": "log",
                        "step": self.step_num,
                        "action": decision.action,
                        "confidence": f"{decision.confidence:.2f}",
                        "text": f"[{decision.action}] {decision.thought}",
                        "bbox": f"{decision.target_bbox}"
                    }
                )
                if decision.action == "ask_user" and decision.confidence < 0.6:
                    if tel.obstacles.front < 0.6:
                        decision.action, decision.value = self._avoid_obstacles(tel)
                    else:
                        decision.action, decision.value = "drive_forward", 0.7
                    await self._emit({"type": "log", "step": self.step_num, "text": f"Confidence guardrail ({decision.confidence:.0%}): moving closer to inspect..."})

                if decision.action == "ask_user":
                    guardrail = self._bbox_guardrail(decision.target_bbox, tel)
                    if guardrail.get("override") == "true" and not self.last_drive_stalled:
                        decision.action = guardrail.get("action", "drive_forward")
                        decision.value = guardrail.get("value", 0.5)
                        # stuck turn counter to avoid Ping Pong Oscillation
                        if "turn" in decision.action:
                            self.stuck_turns+=1
                        else: 
                            self.stuck_turns = 0
                        if self.stuck_turns >= 2:
                            if tel.obstacles.front >=.45:
                                decision.action, decision.value = "drive_forward", 0.8
                            else:
                                decision.action, decision.value = "backup", .5
                            self.stuck_turns = 0

                        await self._emit({"type": "log", "step": self.step_num, "text": f"Guardrail: too far → {decision.action}({decision.value:.2f})"})
                if decision.action == "ask_user": 
                    self.state = "awaiting_confirmation"
                    self.pending_candidate = decision
                    self.pending_image_b64 = base64.b64encode(frame_jpg).decode("ascii")
                    await self._emit(self.snapshot())
                    return
                
                if decision.action == "drive_forward" and decision.confidence >= 0.70:
                    bbox = self._normalize_bbox(decision.target_bbox)
                    if bbox is not None and (bbox[2] - bbox[0]) < 0.8:
                        cx = (bbox[0] + bbox[2]) / 2
                        if cx < 0.33:
                            decision.action, decision.value = ("turn_left", 25.0)
                        elif cx > 0.66:
                            decision.action, decision.value = ("turn_right", 25.0)

                # General turn-loop breaker: escape repeated in-place turning (e.g., 12x turn_left!)
                if decision.action in ("turn_left", "turn_right") and already_visited:
                    self.stuck_turns += 1
                    if self.stuck_turns >= 3:
                        if tel.obstacles.front >= 0.45:
                            decision.action, decision.value = ("drive_forward", 0.6)
                        else:
                            decision.action, decision.value = ("backup", 0.35)
                        self.stuck_turns = 0
                        await self._emit({"type": "log", "step": self.step_num, "text": f"Turn-loop breaker: escaping spin → {decision.action}({decision.value:.2f})"})
                elif decision.action not in ("turn_left", "turn_right"):
                    self.stuck_turns = 0

                # Execute rover motion
                if decision.action =="drive_forward" and self.last_drive_stalled:
                    decision.action, decision.value = ("turn_right", 75)
                if decision.action == "drive_forward" and tel.obstacles.front < 0.4:
                    decision.action, decision.value = self._avoid_obstacles(tel)
                if decision.action == "drive_forward" and decision.confidence >= 0.70:
                    decision.value = self._cap_drive(decision.value, decision.target_bbox, tel)
                await self._execute_motion(decision)
                await self._emit(self.snapshot())
                await asyncio.sleep(0.15)

            if self.state == "searching":
                self.state = "idle"
                await self._emit(
                    {
                        "type": "chat",
                        "sender": "bot",
                        "text": (
                            f"I searched for {settings.max_search_steps} steps and couldn't find it yet. "
                            "You can give me a more specific hint or drive me to another part of the room!"
                        ),
                    }
                )
                await self._emit(self.snapshot())
        except asyncio.CancelledError:
            raise

    async def _execute_motion(self, d: AgentDecision) -> None:
        before = self.rover.get_telemetry().pose
        self.last_drive_stalled = False
        already_tilted_twice = False
        if len(self.recent_actions) >= 3:
            already_tilted_twice = "pan_tilt" in self.recent_actions[-2] and "pan_tilt" in self.recent_actions[-3]
        if d.action == "drive_forward":
            dist = max(0.15, min(1.8, abs(d.value) or 0.9))
            await asyncio.to_thread(self.rover.drive, dist)
            after = self.rover.get_telemetry().pose
            moved = math.hypot(after.x -before.x, after.y-before.y)
            self.last_drive_stalled = moved <.08
            self.recent_actions.append(f"drive_forward({dist:.2f}m)")
        elif d.action == "backup":
            dist = max(0.15, min(1.8, abs(d.value) or 0.3))
            await asyncio.to_thread(self.rover.drive, -dist)
            self.recent_actions.append(f"backup({dist:.2f}m)")
        elif d.action == "turn_left":
            ang = max(20.0, min(120.0, abs(d.value) or 45.0))
            await asyncio.to_thread(self.rover.turn, ang)
            self.recent_actions.append(f"turn_left({ang:.0f}°)")
        elif d.action == "turn_right":
            ang = max(20.0, min(120.0, abs(d.value) or 45.0))
            await asyncio.to_thread(self.rover.turn, -ang)
            self.recent_actions.append(f"turn_right({ang:.0f}°)")
        elif d.action == "pan_tilt":
            if already_tilted_twice:
                ang = 65
                await asyncio.to_thread(self.rover.turn, ang)
                self.recent_actions.append(f"turn_left({ang:.0f}°)")
            else:
                await asyncio.to_thread(self.rover.pan_tilt, d.pan_deg, d.tilt_deg)
                self.recent_actions.append(f"pan_tilt({d.pan_deg:.0f}°,{d.tilt_deg:.0f}°)")

       
    def _avoid_obstacles(self,tel)-> tuple[str,float]:
        """Check telemetry for nearby obstacles and return a safe action if needed."""
        if tel.obstacles.front < 0.3:
            return ("backup", 0.35)
        elif tel.obstacles.front_right > tel.obstacles.front_left:
            return ("turn_right", 45.0)
        else:
            return ("turn_left", 45.0)
    async def _scan_room(self) -> tuple[str,float] | None:
        if self.initial_scan_turns < 3:
            await self._emit(
                    {
                        "type": "log",
                        "step": self.step_num,
                        "text": "Scanning the room for possible matches",
                    }
                )
            self.initial_scan_turns += 1
            return ("turn_right", 90)
        return None   
            
    def _normalize_bbox(self, bbox: list[float]) -> list[float]| None:
        """Normalize bounding box coordinates to [0.0, 1.0] scale."""
        if len(bbox) != 4:
            return None
        x1, y1, x2, y2 = bbox
        if x1 >= x2 or y1 >= y2:
            return None
        if max(bbox) > 1:  # assume it's in pixel coordinates
            return [
                max(0.0, min(1.0, x1 / 1000)),
                max(0.0, min(1.0, y1 / 1000)),
                max(0.0, min(1.0, x2 / 1000)),
                max(0.0, min(1.0, y2 / 1000)),
            ]
        else:
            return [
                max(0.0, min(1.0, x1)),
                max(0.0, min(1.0, y1)),
                max(0.0, min(1.0, x2)),
                max(0.0, min(1.0, y2)),
            ]
    def _bbox_guardrail(self, bbox: list[float], tel) -> dict[str, str]:
        """Return a human-readable description of where the bounding box is in the frame."""
        if len(bbox) != 4:
            return {"override":"false"}
        normalized_bbox = self._normalize_bbox(bbox)
        if normalized_bbox is None:
            return {"override":"false"}
        x1, y1, x2, y2 = normalized_bbox
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        bbox_width = x2 - x1
        bbox_height = y2 - y1

        if cx < 0.33:
            horiz = "left"
        elif cx > 0.66:
            horiz = "right"
        else:
            horiz = "center"
        if cy < 0.33:
            vert = "top"
        elif cy > 0.66:
            vert = "bottom"
        else:
            vert = "middle"

        if max(bbox_width, bbox_height) >= SMALL_BOX:
            return {"override": "false", "action": "continue"}

        distance = self._floor_distance(normalized_bbox, tel)
        if distance is not None and distance <= CLOSE_ENOUGH_M:
            return {"override": "false", "action": "continue"}
        if horiz != "center":
            return {"override": "true", "action": f"turn_{horiz}", "value": 25}

        front = tel.obstacles.front
        if front <= 0.75:  # facing it and something is in the way: ask from here
            return {"override": "false", "action": "continue"}
        if distance is None:
            step = min(RAISED_STEP_M, front - 0.45)
        else:
            step = max(0.15, min(distance - STOP_SHORT_M, front - 0.3))
        return {"override": "true", "action": "drive_forward", "value": step}

    def _floor_distance(self, bbox: list[float], tel) -> float | None:
        """Estimate how far away a floor object is from the bottom edge of its box.

        The camera height and angle are known, so the row where the object meets the floor
        gives the distance. Returns None when that can't work: the bottom edge is at or near
        the horizon (the object is raised off the floor), or this isn't the simulator.
        """
        if tel.mode != "sim":
            return None
        half_view = math.tan(math.radians(CAMERA_FOV_DEG / 2))
        angle_below_horizon = math.radians(tel.pose.tilt_deg) + math.atan((bbox[3] - 0.5) * 2 * half_view)
        if angle_below_horizon <= 0:
            return None
        distance = CAMERA_HEIGHT_M / math.tan(angle_below_horizon)
        return distance if distance <= 3.5 else None

    def _cap_drive(self, value: float, bbox: list[float], tel) -> float:
        """Shorten a forward move so it doesn't pass a small floor object the model has boxed."""
        box = self._normalize_bbox(bbox)
        if box is None or max(box[2] - box[0], box[3] - box[1]) >= SMALL_BOX:
            return value
        distance = self._floor_distance(box, tel)
        if distance is None:
            return value
        return min(abs(value) or 0.9, max(0.15, distance - STOP_SHORT_M))

    def _check_dry_spell_rescan(self, saw_candidate: bool, threshold: int = 4) -> bool:
        """Reset the in-place 360° scan after `threshold` dry steps with no sighting."""
        if saw_candidate:
            self.dry_steps = 0
            return False
        self.dry_steps += 1
        if self.initial_scan_turns >= 3 and self.dry_steps >= threshold:
            self.initial_scan_turns = 0
            self.dry_steps = 0
            return True
        return False

    def _recover_best_sighting(self, tel)-> tuple[str,float] |None:
        best = None
        diff = None
        if(len(self.sightings)>0):
            best = max(self.sightings, key=lambda s: (s.confidence, -s.step))
            if(best.confidence >= .6 ):
                diff = ((best.rover_yaw_deg - tel.pose.yaw_deg + 180) % 360) - 180
                if(abs(diff) > 15):
                    return ("turn_left", min(90.0, diff)) if (diff > 0) else ("turn_right", min(90.0, abs(diff)))       
        return None

    # ------------------------------------------------------------------
    # TODO (Hybrid Two-Phase Batch Escalation):
    #   1. Guard: if `self.escalated` or `not self._escalate_vlm` or `not self.candidate_frames`:
    #        return None
    #   2. Set `self.escalated = True` (guarantees at most ONE model swap per search!)
    #   3. Load the bigger VLM once: `strong_vlm = await self._escalate_vlm()`
    #      If `strong_vlm is None`, return None.
    #   4. Loop `for sighting, jpg in self.candidate_frames:`:
    #        call `verdict = await strong_vlm.decide(image_jpeg=jpg, target_query=self.active_target,
    #            refinements=self.refinements, rejections=self.rejections, telemetry=tel,
    #            step_num=sighting.step, recent_actions=self.recent_actions,
    #            visited_count=len(self.visited_locations), already_visited=True, sightings=self.sightings)`
    #        update `sighting.confidence = verdict.confidence`
    #        (and `if verdict.candidate_description: sighting.description = verdict.candidate_description`)
    #   5. Return `max(self.sightings, key=lambda s: (s.confidence, -s.step))` if `self.sightings` else `None`.
    # ------------------------------------------------------------------
    async def _batch_verify_candidates(self, tel) -> Sighting | None:
        if(self.escalated or not self._escalate_vlm or not self.candidate_frames):
            return None
        self.escalated = True
        strong_vlm = await self._escalate_vlm()
        if strong_vlm is None:
            return None
        for sighting, image in self.candidate_frames:
            final = await strong_vlm.decide(
                image_jpeg=image,
                target_query=self.active_target,
                refinements=self.refinements,
                rejections=self.rejections,
                telemetry=tel,
                step_num=sighting.step,
                recent_actions=self.recent_actions,
                visited_count=len(self.visited_locations),
                already_visited=True,
                sightings=self.sightings,
            )
            sighting.confidence = final.confidence
            if final.candidate_description:
                sighting.description = final.candidate_description
        return max(self.sightings, key=lambda s: (s.confidence, -s.step))
    