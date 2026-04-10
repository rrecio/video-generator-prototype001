from __future__ import annotations

import os
from pathlib import Path
from subprocess import run as subprocess_run

from src.providers.media.base import MediaAssetClient

# FLUX.1-schnell: fast, high quality, available on HF Inference Providers.
# Prerequisites:
#   1. pip install ".[image]"
#   2. Set HF_TOKEN env var (fine-grained token with inference.serverless.write permission)
#   3. Accept the model gate at https://hf.co/black-forest-labs/FLUX.1-schnell
# Non-gated alternative: stabilityai/stable-diffusion-xl-base-1.0
_DEFAULT_MODEL = "black-forest-labs/FLUX.1-schnell"
_DEFAULT_VIDEO_MODEL = "stabilityai/stable-video-diffusion-img2vid-xt"


class HFInferenceImageClient(MediaAssetClient):
    """MediaAssetClient backed by the HuggingFace Inference Providers API.

    Requires:
    - ``pip install '.[image]'`` (installs huggingface_hub)
    - ``HF_TOKEN`` environment variable with inference.serverless.write permission

    enable_video=True: generate_video_clip uses SVD-XT img2vid to animate the keyframe.
    Note: SVD-XT produces ~25 frames at ~7fps (≈3-4s). duration_s is advisory.
    """

    def __init__(
        self,
        api_token: str | None = None,
        model: str = _DEFAULT_MODEL,
        ffmpeg_bin: str = "ffmpeg",
        provider: str = "auto",
        enable_video: bool = False,
        video_model: str = _DEFAULT_VIDEO_MODEL,
    ):
        token = api_token or os.environ.get("HF_TOKEN", "")
        if not token:
            raise ValueError(
                "A HuggingFace token is required for image generation. "
                "Set the HF_TOKEN environment variable or pass --hf-token. "
                "Create a fine-grained token at https://hf.co/settings/tokens "
                "with 'Make calls to Inference Providers' permission."
            )
        try:
            from huggingface_hub import InferenceClient  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "huggingface_hub is not installed. "
                "Install the image extra: pip install '.[image]'"
            ) from exc
        self._client = InferenceClient(api_key=token, provider=provider)
        self.model = model
        self.ffmpeg_bin = ffmpeg_bin
        self.enable_video = enable_video
        self._video_model = video_model

    def generate_image(self, *, prompt: str, output_path: Path, negative_prompt: str | None = None) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        # post() returns raw bytes for image tasks — no Pillow dependency needed.
        image_bytes: bytes = self._client.post(  # type: ignore[assignment]
            json={"inputs": prompt},
            model=self.model,
            task="text-to-image",
        )
        output_path.write_bytes(image_bytes)
        return output_path

    def generate_video_clip(self, *, prompt: str, duration_s: float, output_path: Path, negative_prompt: str | None = None) -> Path:
        """Generate a video clip from a text prompt.

        When enable_video=True: generates keyframe image then animates via SVD-XT (img2vid).
        When enable_video=False (default): falls back to a still-frame loop.
        """
        output_path.parent.mkdir(parents=True, exist_ok=True)
        image_path = output_path.with_suffix(".png")
        self.generate_image(prompt=prompt, output_path=image_path)

        if self.enable_video:
            # img2vid via HF Inference API (SVD-XT or similar model).
            # InferenceClient.image_to_video() accepts a path/PIL image and returns mp4 bytes.
            video_bytes: bytes = self._client.image_to_video(  # type: ignore[attr-defined]
                image_path,
                model=self._video_model,
            )
            output_path.write_bytes(video_bytes)
            return output_path

        # Fallback: still-frame loop via FFmpeg.
        cmd = [
            self.ffmpeg_bin, "-y",
            "-loop", "1",
            "-i", str(image_path.absolute()),
            "-t", str(max(duration_s, 0.1)),
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            str(output_path),
        ]
        result = subprocess_run(cmd, capture_output=True, check=False)
        if result.returncode != 0:
            stderr = result.stderr.decode("utf-8", errors="ignore")
            raise RuntimeError(f"ffmpeg still-clip creation failed: {stderr}")
        return output_path
