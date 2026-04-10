from __future__ import annotations

import os
import shutil
import wave
from pathlib import Path
from subprocess import run as subprocess_run

from src.providers.avatar.base import AvatarClient

# LatentSync HF Space — free, real lip-sync, takes (video, audio) → lip-synced video.
# The workflow: still image → looped silent video → LatentSync animates the lips.
_DEFAULT_SPACE = "fffiloni/latentsync"

# Portrait size best suited for LatentSync (square, power of 2).
_FACE_VIDEO_SIZE = 256


def _wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as f:
        frames = f.getnframes()
        rate = f.getframerate()
    return frames / float(rate) if rate > 0 else 1.0


class LatentSyncHFClient(AvatarClient):
    """Real lip-synced talking head via LatentSync on HF Spaces.

    Workflow per utterance:
      1. Create a silent looped video from the face image (FFmpeg).
      2. Call fffiloni/latentsync with face_video + audio → lip-synced mp4.

    Free to use with no API key. HF token recommended for higher rate limits.
    Each utterance takes ~30-90s of cloud GPU time. Clips are cached on disk.

    Install: pip install '.[hf_space]'
    """

    def __init__(
        self,
        space: str = _DEFAULT_SPACE,
        hf_token: str | None = None,
        ffmpeg_bin: str = "ffmpeg",
        face_size: int = _FACE_VIDEO_SIZE,
    ):
        self.space = space
        # Try: explicit token → env var → cached huggingface_hub token
        token = hf_token or os.environ.get("HF_TOKEN")
        if not token:
            try:
                from huggingface_hub import HfFolder  # type: ignore
                token = HfFolder.get_token()
            except Exception:
                pass
        self.hf_token = token
        self.ffmpeg_bin = ffmpeg_bin
        self.face_size = face_size

    def generate_talking_head(
        self,
        *,
        face_image_path: Path,
        audio_wav_path: Path,
        output_path: Path,
    ) -> Path:
        try:
            from gradio_client import Client, handle_file  # type: ignore[import-untyped]
        except ImportError as exc:
            raise RuntimeError(
                "gradio_client not installed. Run: pip install '.[hf_space]'"
            ) from exc

        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Step 1: Create a silent looped face video from the still image.
        duration = _wav_duration(audio_wav_path)
        face_video = output_path.with_suffix(".face.mp4")
        self._make_face_video(face_image_path, face_video, duration)

        # Step 2: Call LatentSync to animate the lips.
        client = Client(self.space, token=self.hf_token)
        try:
            result = client.predict(
                video_path=handle_file(str(face_video.absolute())),
                audio_path=handle_file(str(audio_wav_path.absolute())),
                api_name="/main",
            )
        except Exception as exc:
            msg = str(exc)
            hint = (
                f"LatentSync HF Space call failed: {msg}\n\n"
                f"  Space: https://hf.co/spaces/{self.space}\n"
            )
            if "GPU duration" in msg or "maximum allowed" in msg:
                hint += (
                    "  ► This space requires an HF token for extended GPU time.\n"
                    "    Login:   huggingface-cli login\n"
                    "    Or pass: --avatar-hf-token $HF_TOKEN\n"
                    "  ► Alternative: use --avatar-backend did (D-ID API key required)\n"
                    "    or --avatar-backend replicate (Replicate token required)\n"
                )
            else:
                hint += (
                    f"  ► Inspect API: python -c \"from gradio_client import Client; "
                    f"Client('{self.space}').view_api()\"\n"
                )
            raise RuntimeError(hint) from exc

        # result is either a filepath string or a dict with a 'video' key.
        if isinstance(result, dict):
            video_path = result.get("video") or result.get("path") or str(result)
        else:
            video_path = str(result)

        shutil.copy2(video_path, output_path)

        # Clean up the temporary face video.
        try:
            face_video.unlink(missing_ok=True)
        except OSError:
            pass

        return output_path

    def _make_face_video(self, image_path: Path, output_path: Path, duration: float) -> None:
        """Create a silent looped video from a still image at the LatentSync resolution."""
        s = self.face_size
        vf = (
            f"scale={s}:{s}:force_original_aspect_ratio=increase,"
            f"crop={s}:{s}"
        )
        cmd = [
            self.ffmpeg_bin, "-y",
            "-loop", "1",
            "-i", str(image_path.absolute()),
            "-t", str(max(duration, 0.5)),
            "-vf", vf,
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-r", "25",
            str(output_path),
        ]
        result = subprocess_run(cmd, capture_output=True, check=False)
        if result.returncode != 0:
            stderr = result.stderr.decode("utf-8", errors="ignore")
            raise RuntimeError(f"Face video creation failed: {stderr}")
