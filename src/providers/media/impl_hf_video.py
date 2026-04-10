from __future__ import annotations

import os
from pathlib import Path
from subprocess import run as subprocess_run

from src.providers.media.base import MediaAssetClient

# Models available via InferenceClient.text_to_video():
# - "Lightricks/LTX-Video"        fast, real-time capable, good quality
# - "Wan-AI/Wan2.1-T2V-1.3B"     good motion, medium speed
# - "THUDM/CogVideoX-5b"          most cinematic, slowest
_DEFAULT_MODEL = "Lightricks/LTX-Video"


class HFTextToVideoClient(MediaAssetClient):
    """Generates per-scene video clips via HF Inference text_to_video API.

    Requires:
    - ``pip install '.[image]'`` (installs huggingface_hub)
    - ``HF_TOKEN`` environment variable with inference.serverless.write permission

    Usage:
        client = HFTextToVideoClient(api_token="hf_...", model="Lightricks/LTX-Video")
        clip = client.generate_video_clip(
            prompt="a futuristic city at night, cinematic",
            duration_s=5.0,
            output_path=Path("scene_0000.mp4"),
        )
    """

    def __init__(
        self,
        api_token: str | None = None,
        model: str = _DEFAULT_MODEL,
        num_frames: int = 97,        # ≈4s at 24fps for LTX-Video
        guidance_scale: float = 3.0,
        ffmpeg_bin: str = "ffmpeg",
        provider: str = "auto",
    ):
        token = api_token or os.environ.get("HF_TOKEN", "")
        if not token:
            raise ValueError(
                "A HuggingFace token is required. "
                "Set HF_TOKEN env var or pass --hf-token. "
                "Create one at https://hf.co/settings/tokens "
                "with 'Make calls to Inference Providers' permission."
            )
        try:
            from huggingface_hub import InferenceClient  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "huggingface_hub not installed. Run: pip install '.[image]'"
            ) from exc
        self._client = InferenceClient(api_key=token, provider=provider)
        self.model = model
        self.num_frames = num_frames
        self.guidance_scale = guidance_scale
        self.ffmpeg_bin = ffmpeg_bin

    def generate_video_clip(
        self,
        *,
        prompt: str,
        duration_s: float,
        output_path: Path,
        negative_prompt: str | None = None,
    ) -> Path:
        """Generate a video clip via HF Inference text_to_video task."""
        output_path.parent.mkdir(parents=True, exist_ok=True)

        kwargs: dict = dict(
            prompt=prompt,
            model=self.model,
            num_frames=self.num_frames,
            guidance_scale=self.guidance_scale,
        )
        if negative_prompt:
            kwargs["negative_prompt"] = [negative_prompt]

        video_bytes: bytes = self._client.text_to_video(**kwargs)  # type: ignore[attr-defined]
        output_path.write_bytes(video_bytes)
        return output_path

    def generate_image(
        self,
        *,
        prompt: str,
        output_path: Path,
        negative_prompt: str | None = None,
    ) -> Path:
        """Extract the first frame of a generated video clip as a PNG thumbnail."""
        video_path = output_path.with_suffix(".mp4")
        self.generate_video_clip(
            prompt=prompt,
            duration_s=4.0,
            output_path=video_path,
            negative_prompt=negative_prompt,
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            self.ffmpeg_bin, "-y",
            "-i", str(video_path.absolute()),
            "-vframes", "1",
            "-q:v", "2",
            str(output_path),
        ]
        result = subprocess_run(cmd, capture_output=True, check=False)
        if result.returncode != 0:
            stderr = result.stderr.decode("utf-8", errors="ignore")
            raise RuntimeError(f"ffmpeg frame extraction failed: {stderr}")
        return output_path
