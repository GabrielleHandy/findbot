"""Local Vision-Language Model clients (Ollama and OpenAI-compatible llama.cpp) with structured JSON output."""

from __future__ import annotations

import base64
import json
import re
from typing import Any

import httpx

from findbot.agent.schemas import AgentDecision, RejectedCandidate, Sighting
from findbot.config import settings
from findbot.rover.base import RoverTelemetry

SYSTEM_PROMPT = """You are FindBot, a small indoor wheeled search robot with an elevated pan-tilt camera.
Your job is to explore a cluttered room and find the exact item the user asked for.

Rules:
1. Study the camera image carefully along with your ultrasonic obstacle distances and pose.
2. ONLY choose action="ask_user" if the target is VISIBLE and BOXED in the CURRENT image (never from memory of earlier steps), matches ALL specifications including color and shape (never ask about purple laundry/clutter for a red cup or blue headphones), and has confidence >= 0.75.
3. If the user previously rejected a similar item (e.g., "no, it's bigger than that" or "no, it's on a table"), NEVER ask about that same rejected item again! Drive past it or turn away to search new areas and elevated surfaces (coffee table, couch, nightstand).
4. If the front obstacle distance is < 0.45m, do NOT drive_forward — turn_left, turn_right, or backup instead.
5. Use pan_tilt (tilt_deg from -20 looking up at couches/tables to +20 looking down at the floor) to inspect surfaces when nearby.
6. Keep thoughts concise (1-2 sentences). Always respond with valid JSON matching the schema.
7. Only choose action="ask_user" when object is close up. If you are far away, drive_forward or turn to get closer.
8. When a candidate object is in view, include its bounding box coordinates as 0 to 1000 normalized coordinates ([x1, y1, x2, y2] where 0,0 is top-left and 1000,1000 is bottom-right)
"""


def build_user_prompt(
    target_query: str,
    refinements: list[str],
    rejections: list[RejectedCandidate],
    telemetry: RoverTelemetry,
    step_num: int,
    recent_actions: list[str],
    already_visited: bool = False,
    sightings: list[Sighting] | None = None
) -> str:
    """Build the per-step text prompt shared by every VLM backend."""
    refinement_block = (
        "\n".join(f"- {r}" for r in refinements)
        if refinements
        else "None yet."
    )
    rejection_block = (
        "\n".join(
            f"- Rejected '{rej.description}' seen near ({rej.rover_x:.1f}, {rej.rover_y:.1f}): "
            f"user said \"{rej.user_feedback}\""
            for rej in rejections
        )
        if rejections
        else "None yet."
    )
    history_block = ", ".join(recent_actions[-4:]) if recent_actions else "none"
    sightings_block = (
    "\n".join(
        f"- Step {s.step}: '{s.description}' (conf={s.confidence:.2f}, to your {s.horiz} from ({s.rover_x:.1f}, {s.rover_y:.1f}) yaw={s.rover_yaw_deg:.0f}°)"
        for s in sightings[-3:]
    )
    if sightings
    else "None yet."
)
    user_prompt = (
        f"Recent Candidate Sightings (turn back toward these if you drove past them!):\n {sightings_block} \n"
        f"{'[ALREADY VISITED THIS LOCATION]' if already_visited else ''}\n"
        f"Search Step: {step_num}\n"
        f"ACTIVE TARGET (MUST match ALL traits): {target_query}\n"
        f"Additional User Specifications:\n{refinement_block}\n"
        f"Previously Rejected Candidates (DO NOT ASK ABOUT THESE AGAIN):\n{rejection_block}\n"
        f"Telemetry:\n"
        f"  Pose: x={telemetry.pose.x:.2f}m, y={telemetry.pose.y:.2f}m, "
        f"yaw={telemetry.pose.yaw_deg:.0f}°, pan={telemetry.pose.pan_deg:.0f}°, tilt={telemetry.pose.tilt_deg:.0f}°\n"
        f"  Ultrasonic distances: front={telemetry.obstacles.front:.2f}m, "
        f"front_left={telemetry.obstacles.front_left:.2f}m, front_right={telemetry.obstacles.front_right:.2f}m\n"
        f"Recent actions: {history_block}\n\n"
        "Look at the attached camera image and decide the next action in JSON."
    )
    return user_prompt

class OllamaVLMClient:
    """Async client for local Ollama multimodal models (zero cloud calls)."""

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        timeout_s: float = 90.0,
        bbox_space: tuple[float, float] = (1000.0, 1000.0),
    ) -> None:
        self.base_url = (base_url or settings.ollama_base_url).rstrip("/")
        self.model = model or settings.vlm_model
        self.timeout_s = timeout_s
        self.bbox_space = bbox_space

    async def check_health(self) -> dict[str, Any]:
        """Check whether local Ollama is reachable and which models are installed."""
        try:
            async with httpx.AsyncClient(timeout=3.0) as client:
                resp = await client.get(f"{self.base_url}/api/tags")
                resp.raise_for_status()
                models = [m.get("name", "") for m in resp.json().get("models", [])]
                has_model = any(
                    m == self.model or m.startswith(self.model.split(":")[0])
                    for m in models
                )
                return {
                    "reachable": True,
                    "model": self.model,
                    "model_installed": has_model,
                    "installed_models": models,
                }
        except Exception as exc:
            return {
                "reachable": False,
                "model": self.model,
                "model_installed": False,
                "installed_models": [],
                "error": str(exc),
            }

    async def decide(
        self,
        image_jpeg: bytes,
        target_query: str,
        refinements: list[str],
        rejections: list[RejectedCandidate],
        telemetry: RoverTelemetry,
        step_num: int,
        recent_actions: list[str],
        already_visited: bool = False,
        sightings: list[Sighting] | None = None,
        visited_count: int = 0
    ) -> AgentDecision:
        """Send the current camera frame + search state to local Ollama and return a structured action."""
        img_b64 = base64.b64encode(image_jpeg).decode("ascii")
        user_prompt = build_user_prompt(
            target_query, refinements, rejections, telemetry, step_num, recent_actions, already_visited, sightings=sightings
        )

        payload = {
            "model": self.model,
            "stream": False,
            "format": AgentDecision.model_json_schema(),
            "options": {"temperature": 0.2},
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt, "images": [img_b64]},
            ],
        }

        async with httpx.AsyncClient(timeout=self.timeout_s) as client:
            resp = await client.post(f"{self.base_url}/api/chat", json=payload)
            resp.raise_for_status()
            raw_content = resp.json()["message"]["content"]

        decision = parse_decision(raw_content)
        decision.target_bbox = to_thousand_scale(decision.target_bbox, self.bbox_space)
        return decision

    async def rewrite_target_description(self, current_description:str, rejections:list[RejectedCandidate], refinements:list[str]) -> str:
        """Ask the VLM to rewrite the target description based on user feedback and rejected candidates."""
        user_prompt = (
            f"Current target description: '{current_description}'\n"
            f"Additional User Specifications:\n"
            f"{'None yet.' if not refinements else '\n'.join(f'- {r}' for r in refinements)}\n"
            f"Previously Rejected Candidates (DO NOT ASK ABOUT THESE AGAIN):\n"
            f"{'None yet.' if not rejections else '\n'.join(f'- Rejected \"{rej.description}\" seen near ({rej.rover_x:.1f}, {rej.rover_y:.1f}): user said \"{rej.user_feedback}\"' for rej in rejections)}\n"
            "Please rewrite the target description to be more specific and avoid previously rejected candidates. Make it 30 words or less, and do not include any new requirements that the user has not already specified. Return only the new description as plain text."
        )

        payload = {
            "model": self.model,
            "stream": False,
            "temperature": 0.1,
            "options": {"temperature": 0.2},
            "messages": [
                {"role": "system", "content": "You condense a user's object search criteria into one concise plain-text phrase without dropping the original item."},
                {"role": "user", "content": user_prompt},
            ],
        }
        try:
            async with httpx.AsyncClient(timeout=self.timeout_s) as client:
                resp = await client.post(f"{self.base_url}/api/chat", json=payload)
                resp.raise_for_status()
                new_description = resp.json()["message"]["content"]
                return new_description.strip()

        except Exception as exc:
            print(f"Error rewriting target description: {exc}")
            return f"{current_description} ({', '.join(refinements)})"
    
def to_thousand_scale(bbox: list[float], space: tuple[float, float]) -> list[float]:
    """Convert a box from the model's own coordinate space to the 0-1000 scale we use everywhere.

    We ask for 0-1000, but Qwen2.5-VL 7B replies in pixels of its resized input image
    (1036x784 for our 640x480 frames), so its boxes came out about 22% too short.
    """
    if len(bbox) != 4:
        return bbox
    width, height = space
    x1, y1, x2, y2 = bbox
    return [x1 / width * 1000, y1 / height * 1000, x2 / width * 1000, y2 / height * 1000]


def parse_decision(raw: str) -> AgentDecision:
    try:
        return AgentDecision.model_validate_json(raw)
    except Exception:
        # Fallback: extract first JSON object if wrapped in markdown fences
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            return AgentDecision.model_validate(json.loads(match.group(0)))
        return AgentDecision(
            thought="Could not parse model JSON; turning slightly to get a fresh view.",
            action="turn_left",
            value=35.0,
            confidence=0.0,
            target_bbox=[]
        )


class OpenAICompatVLMClient:
    """Async client for an OpenAI-compatible local server (llama.cpp llama-server)."""

    def __init__(
        self,
        base_url: str,
        model: str,
        timeout_s: float = 120.0,
        extra_body: dict[str, Any] | None = None,
        bbox_space: tuple[float, float] = (1000.0, 1000.0),
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_s = timeout_s
        self.extra_body = extra_body or {}
        self.bbox_space = bbox_space

    async def check_health(self) -> dict[str, Any]:
        try:
            async with httpx.AsyncClient(timeout=3.0) as client:
                resp = await client.get(f"{self.base_url}/health")
                ok = resp.status_code == 200 and resp.json().get("status") == "ok"
                return {"reachable": True, "model": self.model, "model_installed": ok}
        except Exception as exc:
            return {"reachable": False, "model": self.model, "model_installed": False, "error": str(exc)}

    async def decide(
        self,
        image_jpeg: bytes,
        target_query: str,
        refinements: list[str],
        rejections: list[RejectedCandidate],
        telemetry: RoverTelemetry,
        step_num: int,
        recent_actions: list[str],
        already_visited: bool = False,
        sightings: list[Sighting] | None = None, 
        visited_count: int = 0
    ) -> AgentDecision:
        img_b64 = base64.b64encode(image_jpeg).decode("ascii")
        user_prompt = build_user_prompt(
            target_query, refinements, rejections, telemetry, step_num, recent_actions, already_visited, sightings=sightings
        )
        payload: dict[str, Any] = {
            "model": self.model,
            "stream": False,
            "temperature": 0.2,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "AgentDecision", "schema": AgentDecision.model_json_schema()},
            },
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                        {"type": "text", "text": user_prompt},
                    ],
                },
            ],
            **self.extra_body,
        }
        async with httpx.AsyncClient(timeout=self.timeout_s) as client:
            resp = await client.post(f"{self.base_url}/v1/chat/completions", json=payload)
            resp.raise_for_status()
            raw_content = resp.json()["choices"][0]["message"]["content"]
        decision = parse_decision(raw_content)
        decision.target_bbox = to_thousand_scale(decision.target_bbox, self.bbox_space)
        return decision
    async def rewrite_target_description(self, current_description:str, rejections:list[RejectedCandidate], refinements:list[str]) -> str:
            """Ask the VLM to rewrite the target description based on user feedback and rejected candidates."""
            user_prompt = (
                f"Current target description: '{current_description}'\n"
                f"Additional User Specifications:\n"
                f"{'None yet.' if not refinements else '\n'.join(f'- {r}' for r in refinements)}\n"
                f"Previously Rejected Candidates (DO NOT ASK ABOUT THESE AGAIN):\n"
                f"{'None yet.' if not rejections else '\n'.join(f'- Rejected \"{rej.description}\" seen near ({rej.rover_x:.1f}, {rej.rover_y:.1f}): user said \"{rej.user_feedback}\"' for rej in rejections)}\n"
                "Please rewrite the target description to be more specific and avoid previously rejected candidates. Make it 30 words or less, and do not include any new requirements that the user has not already specified. Return only the new description as plain text."
            )

            payload = {
                "model": self.model,
                "stream": False,
                "temperature": 0.1,
                "messages": [
                    {"role": "system", "content": "You condense a user's object search criteria into one concise plain-text phrase without dropping the original item."},
                    {"role": "user", "content": user_prompt},
                ],
            }
            try:
                async with httpx.AsyncClient(timeout=self.timeout_s) as client:
                    resp = await client.post(f"{self.base_url}/v1/chat/completions", json=payload)
                    resp.raise_for_status()
                    new_description = resp.json()["choices"][0]["message"]["content"]
                    return new_description.strip()

            except Exception as exc:
                print(f"Error rewriting target description: {exc}")
                return f"{current_description} ({', '.join(refinements)})"
        

VLMClient = OllamaVLMClient | OpenAICompatVLMClient
