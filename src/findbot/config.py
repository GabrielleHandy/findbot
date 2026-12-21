"""Configuration for FindBot."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _load_dotenv() -> None:
    """Load key=value pairs from repo-root .env without overriding real env vars."""
    env_path = Path(__file__).resolve().parents[2] / ".env"
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))


_load_dotenv()


@dataclass(frozen=True)
class Settings:
    """Runtime settings for FindBot (100% local)."""

    # Local Ollama server (never leaves localhost)
    ollama_base_url: str = os.getenv("FINDBOT_OLLAMA_URL", "http://127.0.0.1:11434")
    vlm_model: str = os.getenv("FINDBOT_VLM_MODEL", "qwen2.5vl:7b")

    # Rover backend: "sim" (MuJoCo) or "elegoo" (real ELEGOO V4.0 over LAN)
    rover_mode: str = os.getenv("FINDBOT_ROVER_MODE", "sim")
    elegoo_rover_url: str = os.getenv("FINDBOT_ELEGOO_URL", "http://192.168.1.50")

    # Search loop tuning
    max_search_steps: int = int(os.getenv("FINDBOT_MAX_STEPS", "40"))
    camera_width: int = 640
    camera_height: int = 480

    rover_grid_size: float = .6
    eval_folder_path:str =str(Path(__file__).resolve().parents[2] / "evals" / "runs") 
settings = Settings()
