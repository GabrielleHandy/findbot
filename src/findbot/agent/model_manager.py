"""One-stop local VLM switching driven by models.json.

Each entry in models.json names its backend:
  - "ollama":   model served by the local Ollama daemon (load/unload via its API)
  - "llamacpp": model served by a llama-server process that FindBot starts/stops itself

Only one model is kept loaded at a time (the GPU cannot hold two), so switching
always unloads the current model before loading the next one.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import httpx

from findbot.agent.vlm_client import OllamaVLMClient, OpenAICompatVLMClient, VLMClient

PROJECT_ROOT = Path(__file__).resolve().parents[3]
MODELS_FILE = Path(os.getenv("FINDBOT_MODELS_FILE", PROJECT_ROOT / "models.json"))


@dataclass
class ModelSpec:
    id: str
    label: str
    backend: str  # "ollama" | "llamacpp"
    url: str
    model: str = ""
    exe: str = ""
    args: list[str] = field(default_factory=list)
    log_file: str = ""
    start_timeout_s: float = 240.0
    request_timeout_s: float = 120.0
    extra_body: dict[str, Any] = field(default_factory=dict)
    # Width/height of the coordinate space this model answers in, for 640x480 frames.
    bbox_space: tuple[float, float] = (1000.0, 1000.0)

    @property
    def port(self) -> int | None:
        m = re.search(r":(\d+)", self.url.split("//", 1)[-1])
        return int(m.group(1)) if m else None


def load_registry(path: Path = MODELS_FILE) -> tuple[list[ModelSpec], str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    specs = [ModelSpec(**m) for m in data["models"]]
    ids = [s.id for s in specs]
    for s in specs:
        if s.backend not in ("ollama", "llamacpp"):
            raise ValueError(f"models.json: unknown backend '{s.backend}' for '{s.id}'")
    if len(set(ids)) != len(ids):
        raise ValueError("models.json: duplicate model ids")
    default = data.get("default") or ids[0]
    if default not in ids:
        raise ValueError(f"models.json: default '{default}' is not a listed model")
    return specs, default


class ModelManager:
    """Owns which VLM is active and handles unload/load when switching."""

    def __init__(self, on_change: Callable[[VLMClient], None] | None = None) -> None:
        self.specs, self.default_id = load_registry()
        self.current: ModelSpec | None = None
        self.client: VLMClient | None = None
        self.status: str = "idle"  # idle | switching | ready | error
        self.message: str = ""
        self._proc: subprocess.Popen[bytes] | None = None
        self._log_handle: Any = None
        self._lock = asyncio.Lock()
        self._on_change = on_change

    # ---------- public ----------
    def get(self, model_id: str) -> ModelSpec | None:
        return next((s for s in self.specs if s.id == model_id), None)

    def snapshot(self) -> dict[str, Any]:
        return {
            "models": [{"id": s.id, "label": s.label, "backend": s.backend} for s in self.specs],
            "current": self.current.id if self.current else None,
            "status": self.status,
            "message": self.message,
        }

    async def switch(self, model_id: str) -> None:
        spec = self.get(model_id)
        if spec is None:
            raise ValueError(f"Unknown model '{model_id}'")
        async with self._lock:
            self.status, self.message = "switching", f"Switching to {spec.label}..."
            try:
                if self.current is not None:
                    await self._unload(self.current)
                else:
                    await self._cleanup_leftovers(spec)
                await self._load(spec)
                self.current = spec
                self.client = self._make_client(spec)
                if self._on_change:
                    self._on_change(self.client)
                self.status, self.message = "ready", ""
            except Exception as exc:  # leave a clear message for the UI
                self.current, self.client = spec, self._make_client(spec)
                if self._on_change:
                    self._on_change(self.client)
                self.status, self.message = "error", f"{spec.label}: {exc}"

    async def shutdown(self) -> None:
        if self.current is not None and self.current.backend == "llamacpp":
            await self._unload(self.current)

    # ---------- internals ----------
    @staticmethod
    def _make_client(spec: ModelSpec) -> VLMClient:
        if spec.backend == "ollama":
            return OllamaVLMClient(base_url=spec.url, model=spec.model, timeout_s=spec.request_timeout_s,
                                   bbox_space=spec.bbox_space)
        return OpenAICompatVLMClient(
            base_url=spec.url,
            model=spec.model or spec.id,
            timeout_s=spec.request_timeout_s,
            extra_body=spec.extra_body,
            bbox_space=spec.bbox_space,
        )

    async def _cleanup_leftovers(self, target: ModelSpec) -> None:
        """On first load, stop llama-servers left behind by a crashed/closed FindBot so VRAM is free."""
        for s in self.specs:
            if s.backend == "llamacpp" and s.port and s.url != target.url and await self._llama_healthy(s):
                await asyncio.to_thread(_kill_port_listener, s.port)
                await asyncio.sleep(1.5)

    async def _load(self, spec: ModelSpec) -> None:
        if spec.backend == "ollama":
            async with httpx.AsyncClient(timeout=spec.start_timeout_s) as client:
                tags = (await client.get(f"{spec.url}/api/tags")).json().get("models", [])
                if not any(m.get("name") == spec.model for m in tags):
                    raise RuntimeError(f"Ollama has no model '{spec.model}' (run: ollama pull {spec.model})")
                # Empty prompt = load into memory and return.
                r = await client.post(f"{spec.url}/api/generate", json={"model": spec.model})
                r.raise_for_status()
            return

        # llamacpp: reuse a server that is already up on that address, else start one.
        if await self._llama_healthy(spec):
            return
        if not Path(spec.exe).exists():
            raise RuntimeError(f"llama-server not found: {spec.exe}")
        if spec.log_file:
            self._log_handle = open(spec.log_file, "ab")
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self._proc = subprocess.Popen(
            [spec.exe, *spec.args],
            cwd=str(Path(spec.exe).parent),
            stdout=self._log_handle or subprocess.DEVNULL,
            stderr=subprocess.STDOUT,
            creationflags=flags,
        )
        deadline = time.monotonic() + spec.start_timeout_s
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                code = self._proc.returncode
                self._proc = None
                raise RuntimeError(f"llama-server exited (code {code}); see {spec.log_file or 'its log'}")
            if await self._llama_healthy(spec):
                return
            await asyncio.sleep(2)
        raise RuntimeError(f"llama-server not ready after {spec.start_timeout_s:.0f}s")

    async def _unload(self, spec: ModelSpec) -> None:
        if spec.backend == "ollama":
            try:
                async with httpx.AsyncClient(timeout=30) as client:
                    await client.post(f"{spec.url}/api/generate", json={"model": spec.model, "keep_alive": 0})
            except Exception:
                pass
            return

        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            try:
                await asyncio.to_thread(self._proc.wait, 15)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        self._proc = None
        if self._log_handle:
            self._log_handle.close()
            self._log_handle = None
        # A server started outside FindBot (or left over from a crash) may still hold the port.
        if spec.port and await self._llama_healthy(spec):
            await asyncio.to_thread(_kill_port_listener, spec.port)
        # Give the driver a moment to release VRAM.
        await asyncio.sleep(1.5)

    @staticmethod
    async def _llama_healthy(spec: ModelSpec) -> bool:
        try:
            async with httpx.AsyncClient(timeout=2.0) as client:
                r = await client.get(f"{spec.url}/health")
                return r.status_code == 200 and r.json().get("status") == "ok"
        except Exception:
            return False


def _kill_port_listener(port: int) -> None:
    """Kill llama-server processes started with `--port <port>` (Windows only).

    Matches on the command line rather than netstat, which does not reliably
    list these listening sockets on this machine.
    """
    if not sys.platform.startswith("win"):
        return
    ps = (
        "Get-CimInstance Win32_Process -Filter \"Name='llama-server.exe'\" | "
        f"Where-Object {{ $_.CommandLine -match '--port\\s+{port}(\\s|$)' }} | "
        "ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }"
    )
    subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps],
        capture_output=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
