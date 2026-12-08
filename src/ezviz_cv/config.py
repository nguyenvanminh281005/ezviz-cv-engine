"""Configuration and credential loader for EZVIZ CS-TY1 streams."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[2]

MAIN_STREAM_PATH = "/Streaming/Channels/101?transportmode=unicast&profile=Profile_1"
SUB_STREAM_PATH = "/Streaming/Channels/102?transportmode=unicast&profile=Profile_2"


@dataclass(frozen=True)
class CameraConfig:
    ip: str
    user: str
    password: str
    rtsp_port: int = 554
    onvif_port: int = 80
    main_path: str = MAIN_STREAM_PATH
    sub_path: str = SUB_STREAM_PATH

    def rtsp_url(self, stream: str = "main") -> str:
        path = self.main_path if stream == "main" else self.sub_path
        u = quote(self.user, safe="")
        p = quote(self.password, safe="")
        return f"rtsp://{u}:{p}@{self.ip}:{self.rtsp_port}{path}"

    def masked_rtsp_url(self, stream: str = "main") -> str:
        path = self.main_path if stream == "main" else self.sub_path
        return f"rtsp://{self.user}:***@{self.ip}:{self.rtsp_port}{path}"


def load_camera_config(env_path: Path | None = None) -> CameraConfig:
    load_dotenv(env_path or (REPO_ROOT / ".env"))
    ip = os.getenv("EZVIZ_IP", "192.168.1.151")
    user = os.getenv("EZVIZ_USER", "admin")
    password = os.getenv("EZVIZ_PASSWORD", "")
    rtsp_port = int(os.getenv("EZVIZ_RTSP_PORT", "554"))
    onvif_port = int(os.getenv("EZVIZ_ONVIF_PORT", "80"))
    return CameraConfig(
        ip=ip,
        user=user,
        password=password,
        rtsp_port=rtsp_port,
        onvif_port=onvif_port,
    )
