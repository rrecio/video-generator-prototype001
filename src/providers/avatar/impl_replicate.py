from __future__ import annotations

import os
from pathlib import Path

from src.providers.avatar.base import AvatarClient

# Pinned SadTalker model on Replicate.
# Browse alternatives at https://replicate.com/explore?query=talking+head
_DEFAULT_MODEL = "cjwbw/sadtalker:3aa3dac9353cc4d6bd62a8f95957bd844003b401d055b27c776b442a8eecd9c7"


class ReplicateTalkingHeadClient(AvatarClient):
    """Lip-synced talking head via Replicate (runs SadTalker on Replicate's cloud).

    No local model download needed — Replicate handles the compute.
    Billed per second of GPU time on your Replicate account.

    Install: pip install '.[replicate]'
    Set REPLICATE_API_TOKEN environment variable or pass api_token= directly.

    Usage:
        client = ReplicateTalkingHeadClient()   # reads REPLICATE_API_TOKEN from env
        clip = client.generate_talking_head(
            face_image_path=Path("presenter.jpg"),
            audio_wav_path=Path("narration.wav"),
            output_path=Path("output/avatar_0000.mp4"),
        )
    """

    def __init__(
        self,
        api_token: str | None = None,
        model: str = _DEFAULT_MODEL,
    ):
        self.api_token = api_token or os.environ.get("REPLICATE_API_TOKEN", "")
        if not self.api_token:
            raise ValueError(
                "Replicate API token required. Set REPLICATE_API_TOKEN env var or pass api_token=. "
                "Get one at https://replicate.com/account/api-tokens"
            )
        self.model = model

    def generate_talking_head(
        self,
        *,
        face_image_path: Path,
        audio_wav_path: Path,
        output_path: Path,
    ) -> Path:
        try:
            import replicate  # type: ignore[import-untyped]
        except ImportError as exc:
            raise RuntimeError(
                "replicate not installed. Run: pip install '.[replicate]'"
            ) from exc
        try:
            import requests  # type: ignore[import-untyped]
        except ImportError as exc:
            raise RuntimeError(
                "requests not installed. Run: pip install '.[elevenlabs]'"
            ) from exc

        output_path.parent.mkdir(parents=True, exist_ok=True)
        client = replicate.Client(api_token=self.api_token)

        with open(face_image_path, "rb") as img_f, open(audio_wav_path, "rb") as aud_f:
            output_url = client.run(
                self.model,
                input={
                    "source_image": img_f,
                    "driven_audio": aud_f,
                    "preprocess": "full",
                    "still_mode": False,
                    "use_enhancer": True,
                },
            )

        # output_url may be a string URL or a FileOutput object.
        url = str(output_url)
        video_bytes = requests.get(url, timeout=120).content
        output_path.write_bytes(video_bytes)
        return output_path
