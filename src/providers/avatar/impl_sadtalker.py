from __future__ import annotations

from pathlib import Path
from subprocess import run as subprocess_run

from src.providers.avatar.base import AvatarClient


class SadTalkerAvatarClient(AvatarClient):
    """Talking-head generation using SadTalker via subprocess.

    SadTalker is a research model; it must be cloned and set up separately:
      git clone https://github.com/OpenTalker/SadTalker
      cd SadTalker && pip install -r requirements.txt

    Pass sadtalker_script_path pointing to SadTalker's inference.py.

    Usage:
        client = SadTalkerAvatarClient(sadtalker_script_path="/path/to/SadTalker/inference.py")
        clip = client.generate_talking_head(
            face_image_path=Path("avatar.jpg"),
            audio_wav_path=Path("narration.wav"),
            output_path=Path("output/avatar_clip.mp4"),
        )
    """

    def __init__(
        self,
        sadtalker_script_path: str = "inference.py",
        device: str = "cpu",
        preprocess: str = "full",
        still_mode: bool = False,
        python_bin: str = "python",
    ):
        self.sadtalker_script_path = sadtalker_script_path
        self.device = device
        self.preprocess = preprocess
        self.still_mode = still_mode
        self.python_bin = python_bin

    def generate_talking_head(
        self,
        *,
        face_image_path: Path,
        audio_wav_path: Path,
        output_path: Path,
    ) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            self.python_bin,
            self.sadtalker_script_path,
            "--source_image", str(face_image_path.absolute()),
            "--driven_audio", str(audio_wav_path.absolute()),
            "--result_dir", str(output_path.parent.absolute()),
            "--device", self.device,
            "--preprocess", self.preprocess,
        ]
        if self.still_mode:
            cmd.append("--still")

        result = subprocess_run(cmd, capture_output=True, check=False)
        if result.returncode != 0:
            stderr = result.stderr.decode("utf-8", errors="ignore")
            raise RuntimeError(f"SadTalker failed (exit {result.returncode}): {stderr}")

        # SadTalker writes output with its own naming into result_dir.
        # Find the most-recently-created mp4 and rename it to the desired path.
        candidates = sorted(
            output_path.parent.glob("*.mp4"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if not candidates:
            raise RuntimeError("SadTalker produced no .mp4 output in result_dir")
        if candidates[0] != output_path:
            candidates[0].rename(output_path)
        return output_path
