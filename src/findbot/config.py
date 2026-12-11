"""Configuration for FindBot."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    """Runtime settings for FindBot (100% local)."""

    # Local Ollama server (never leaves localhost)
    ollama_base_url: str = os.getenv("FINDBOT_OLLAMA_URL", "http://127.0.0.1:11434")
    vlm_model: str = os.getenv("FINDBOT_VLM_MODEL", "qwen2.5vl:7b")

    # Rover backend: "sim" (MuJoCo) or "pi" (real Raspberry Pi rover over LAN)
    rover_mode: str = os.getenv("FINDBOT_ROVER_MODE", "sim")
    pi_rover_url: str = os.getenv("FINDBOT_PI_URL", "http://192.168.1.50:8080")

    # Search loop tuning
    max_search_steps: int = int(os.getenv("FINDBOT_MAX_STEPS", "40"))
    camera_width: int = 640
    camera_height: int = 480

    rover_grid_size: float = .6
    eval_folder_path:str =str(Path(__file__).resolve().parents[2] / "evals" / "runs") 
settings = Settings()
