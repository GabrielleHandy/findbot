"""FastAPI + WebSocket server for FindBot (100% local LAN)."""

from __future__ import annotations

import asyncio
import json
import socket
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from findbot.agent.model_manager import ModelManager
from findbot.agent.session import SearchSession
from findbot.agent.vlm_client import OllamaVLMClient
from findbot.config import settings
from findbot.rover.base import RoverInterface
from findbot.rover.elegoo import ElegooRover
from findbot.sim.rover import SimulatedRover

WEB_DIR = Path(__file__).resolve().parent.parent / "web"
EVALS_RUNS_DIR= settings.eval_folder_path

rover: RoverInterface | None = None
vlm_client: OllamaVLMClient | None = None
models: ModelManager | None = None
_bg_tasks: set[asyncio.Task[None]] = set()
session: SearchSession | None = None


def _get_lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            return s.getsockname()[0]
    except Exception:
        return "127.0.0.1"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global rover, vlm_client, session, models
    if settings.rover_mode == "elegoo":
        rover = ElegooRover(base_url=settings.elegoo_rover_url)
    else:
        rover = SimulatedRover(width=settings.camera_width, height=settings.camera_height)
    vlm_client = OllamaVLMClient()
    session = SearchSession(rover=rover, vlm=vlm_client)

    def _use_client(client) -> None:
        assert session is not None
        session.vlm = client

    models = ModelManager(on_change=_use_client)

    async def _escalate_to_strong_vlm():
        assert models is not None
        strong = next((s for s in models.specs if "35b" in s.id.lower()), None)
        if strong is None or (models.current and models.current.id == strong.id):
            return None
        await models.switch(strong.id)
        return models.client if models.status == "ready" else None

    session._escalate_vlm = _escalate_to_strong_vlm
    switch_task = asyncio.create_task(models.switch(models.default_id))
    yield
    switch_task.cancel()
    if session:
        await session.stop()
    if models:
        await models.shutdown()
    if rover:
        rover.close()


app = FastAPI(title="FindBot Local Server", lifespan=lifespan)


class SearchRequest(BaseModel):
    query: str


class ConfirmRequest(BaseModel):
    confirmed: bool
    feedback: str = ""


class ModelSelectRequest(BaseModel):
    id: str


class ControlRequest(BaseModel):
    cmd: str
    value: float = 0.0
    tilt: float = 6.0

class EvalRun(BaseModel):
    filename:str
    timestamp:str
    model:str
    tag:str=""
    summary:str

@app.get("/")
async def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.get("/manifest.json")
async def manifest() -> FileResponse:
    return FileResponse(WEB_DIR / "manifest.json", media_type="application/manifest+json")


@app.get("/api/health")
async def health() -> JSONResponse:
    assert session is not None and models is not None
    vlm = await session.vlm.check_health() if models.status == "ready" else {}
    return JSONResponse(
        {
            "ok": True,
            "mode": settings.rover_mode,
            "lan_ip": _get_lan_ip(),
            "ollama": vlm,
            "models": models.snapshot(),
            "session": session.snapshot(),
        }
    )


@app.get("/api/models")
async def list_models() -> JSONResponse:
    assert models is not None
    return JSONResponse(models.snapshot())


@app.post("/api/models/select")
async def select_model(req: ModelSelectRequest) -> JSONResponse:
    assert models is not None and session is not None
    if models.get(req.id) is None:
        return JSONResponse({"error": f"Unknown model '{req.id}'"}, status_code=400)
    if models.status == "switching":
        return JSONResponse({"error": "Already switching models, please wait."}, status_code=409)
    if session.state == "searching":
        return JSONResponse({"error": "Stop the current search before switching models."}, status_code=409)
    task = asyncio.create_task(models.switch(req.id))
    _bg_tasks.add(task)
    task.add_done_callback(_bg_tasks.discard)
    return JSONResponse({"ok": True, "models": models.snapshot()})


@app.get("/api/frame")
async def frame(camera: str = "rover_cam") -> Response:
    assert rover is not None
    jpg = await asyncio.to_thread(rover.capture_frame_jpeg, camera, 82)
    return Response(
        content=jpg,
        media_type="image/jpeg",
        headers={"Cache-Control": "no-store"},
    )


@app.post("/api/search")
async def start_search(req: SearchRequest) -> JSONResponse:
    assert session is not None
    if not req.query.strip():
        return JSONResponse({"error": "Query cannot be empty"}, status_code=400)
    if models is not None and models.status != "ready":
        return JSONResponse({"error": f"AI model not ready ({models.status}). {models.message}"}, status_code=409)
    await session.start_search(req.query)
    return JSONResponse({"ok": True})

@app.post("/api/resume")
async def resume_search() -> JSONResponse:
    assert session is not None
    if models is not None and models.status != "ready":
        return JSONResponse({"error": f"AI model not ready ({models.status}). {models.message}"}, status_code=409)
    await session.resume_search()
    return JSONResponse({"ok": True})

@app.post("/api/confirm")
async def confirm(req: ConfirmRequest) -> JSONResponse:
    assert session is not None
    await session.handle_confirmation(req.confirmed, req.feedback)
    return JSONResponse({"ok": True})


@app.post("/api/stop")
async def stop_search() -> JSONResponse:
    assert session is not None
    await session.stop()
    return JSONResponse({"ok": True})


@app.post("/api/control")
async def manual_control(req: ControlRequest) -> JSONResponse:
    assert session is not None
    await session.manual_control(req.cmd, req.value, req.tilt)
    return JSONResponse({"ok": True, "state": session.snapshot()})

@app.get("/api/evals")
async def fetch_all_evals()->JSONResponse:
    folder = Path(EVALS_RUNS_DIR)
    if not folder.exists() or not folder.is_dir():
        return JSONResponse({"ok": True, "runs": []})
    runs = []
    for p in sorted(folder.glob("*.json"), reverse=True):
        data = json.loads(p.read_text(encoding="utf-8"))
        runs.append({
            "filename": p.name,
            "timestamp": data.get("timestamp", ""),
            "model": data.get("model", ""),
            "tag": data.get("tag", ""),
            "summary": data.get("summary", {}),
        })
    return JSONResponse({"ok": True, "runs": runs})

@app.get("/api/evals/{filename}")
async def fetch_eval(filename: str) -> JSONResponse:
    if Path(filename).name != filename or not filename.endswith(".json"):
        return JSONResponse({"error": "Invalid filename"}, status_code=400)
    path = Path(EVALS_RUNS_DIR) / filename
    if not path.is_file():
        return JSONResponse({"error": "Eval run not found"}, status_code=404)
    return JSONResponse(json.loads(path.read_text(encoding="utf-8")))  
    
@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket) -> None:
    assert session is not None
    await ws.accept()

    async def send_event(event: dict[str, Any]) -> None:
        await ws.send_json(event)

    session.add_listener(send_event)
    try:
        await ws.send_json(session.snapshot())
        while True:
            # Keep connection alive; client may send ping messages
            await ws.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        session.remove_listener(send_event)
