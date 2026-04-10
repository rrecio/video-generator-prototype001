from __future__ import annotations

import base64
import os
import time
from pathlib import Path

from src.providers.avatar.base import AvatarClient


class DIDTalkingHeadClient(AvatarClient):
    """Lip-synced talking head via the D-ID REST API.

    Requires a D-ID account and API key:
      https://studio.d-id.com  →  API  →  Create API key

    Set D_ID_API_KEY environment variable or pass api_key= directly.
    Install: no extra pip packages (uses stdlib + requests from elevenlabs extra).

    Usage:
        client = DIDTalkingHeadClient()   # reads D_ID_API_KEY from env
        clip = client.generate_talking_head(
            face_image_path=Path("presenter.jpg"),
            audio_wav_path=Path("narration.wav"),
            output_path=Path("output/avatar_0000.mp4"),
        )
    """

    BASE_URL = "https://api.d-id.com"

    def __init__(
        self,
        api_key: str | None = None,
        poll_interval_s: float = 3.0,
        timeout_s: float = 180.0,
    ):
        key = api_key or os.environ.get("D_ID_API_KEY", "")
        if not key:
            raise ValueError(
                "D-ID API key required. Set D_ID_API_KEY env var or pass api_key=. "
                "Get one at https://studio.d-id.com"
            )
        # D-ID uses HTTP Basic auth with api_key as username, empty password.
        encoded = base64.b64encode(f"{key}:".encode()).decode()
        self._auth_header = f"Basic {encoded}"
        self.poll_interval_s = poll_interval_s
        self.timeout_s = timeout_s

    def generate_talking_head(
        self,
        *,
        face_image_path: Path,
        audio_wav_path: Path,
        output_path: Path,
    ) -> Path:
        try:
            import requests  # type: ignore[import-untyped]
        except ImportError as exc:
            raise RuntimeError(
                "requests not installed. Run: pip install '.[elevenlabs]'"
            ) from exc

        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Encode image and audio as data URIs.
        suffix = face_image_path.suffix.lower()
        img_mime = "image/jpeg" if suffix in (".jpg", ".jpeg") else "image/png"
        image_b64 = base64.b64encode(face_image_path.read_bytes()).decode()
        audio_b64 = base64.b64encode(audio_wav_path.read_bytes()).decode()

        headers = {
            "Authorization": self._auth_header,
            "Content-Type": "application/json",
        }
        payload = {
            "source_url": f"data:{img_mime};base64,{image_b64}",
            "script": {
                "type": "audio",
                "audio_url": f"data:audio/wav;base64,{audio_b64}",
                "reduce_noise": False,
            },
            "config": {"result_format": "mp4"},
        }

        # Submit talk request.
        r = requests.post(
            f"{self.BASE_URL}/talks",
            json=payload,
            headers=headers,
            timeout=30,
        )
        r.raise_for_status()
        talk_id = r.json()["id"]

        # Poll until done, error, or timeout.
        deadline = time.monotonic() + self.timeout_s
        while time.monotonic() < deadline:
            time.sleep(self.poll_interval_s)
            r = requests.get(
                f"{self.BASE_URL}/talks/{talk_id}",
                headers=headers,
                timeout=15,
            )
            r.raise_for_status()
            data = r.json()
            status = data.get("status", "")
            if status == "done":
                result_url = data["result_url"]
                video_bytes = requests.get(result_url, timeout=120).content
                output_path.write_bytes(video_bytes)
                return output_path
            if status in ("error", "rejected"):
                raise RuntimeError(f"D-ID talk failed (status={status}): {data}")

        raise TimeoutError(
            f"D-ID talk {talk_id} did not finish within {self.timeout_s}s"
        )
