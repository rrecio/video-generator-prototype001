from __future__ import annotations

import wave
from pathlib import Path
from subprocess import run as subprocess_run

from src.providers.avatar.base import AvatarClient


def _wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as f:
        frames = f.getnframes()
        rate = f.getframerate()
    return frames / float(rate) if rate > 0 else 1.0


class StaticAvatarClient(AvatarClient):
    """Zero-dependency avatar: loops the face image for the audio duration.

    The face appears as a static picture-in-picture — no lip-sync, no model
    downloads, no API key required. Useful for testing the full avatar pipeline
    immediately.

    Usage:
        client = StaticAvatarClient()
        clip = client.generate_talking_head(
            face_image_path=Path("presenter.jpg"),
            audio_wav_path=Path("narration.wav"),
            output_path=Path("output/avatar_0000.mp4"),
        )
    """

    def __init__(
        self,
        ffmpeg_bin: str = "ffmpeg",
        width: int = 400,
        height: int = 400,
    ):
        self.ffmpeg_bin = ffmpeg_bin
        self.width = width
        self.height = height

    def generate_talking_head(
        self,
        *,
        face_image_path: Path,
        audio_wav_path: Path,
        output_path: Path,
    ) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        duration = _wav_duration(audio_wav_path)

        # Scale and pad to a square crop, loop image for audio duration.
        vf = (
            f"scale={self.width}:{self.height}:force_original_aspect_ratio=increase,"
            f"crop={self.width}:{self.height}"
        )
        cmd = [
            self.ffmpeg_bin, "-y",
            "-loop", "1",
            "-i", str(face_image_path.absolute()),
            "-t", str(max(duration, 0.1)),
            "-vf", vf,
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            str(output_path),
        ]
        result = subprocess_run(cmd, capture_output=True, check=False)
        if result.returncode != 0:
            stderr = result.stderr.decode("utf-8", errors="ignore")
            raise RuntimeError(f"StaticAvatarClient ffmpeg failed: {stderr}")
        return output_path
