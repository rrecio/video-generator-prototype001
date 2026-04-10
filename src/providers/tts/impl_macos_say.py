from __future__ import annotations

import wave
from pathlib import Path
from subprocess import run

from src.providers.tts.base import TTSClient

_DEFAULT_VOICE = "Samantha"


class MacOSSayTTSClient(TTSClient):
    """TTS provider using the macOS built-in `say` command (no external downloads)."""

    def __init__(self, default_voice: str = _DEFAULT_VOICE):
        self.default_voice = default_voice

    def synthesize(self, *, text: str, voice_profile: str, output_wav_path: Path) -> float:
        output_wav_path.parent.mkdir(parents=True, exist_ok=True)
        voice = voice_profile if voice_profile and voice_profile != "default" else self.default_voice
        cmd = [
            "say",
            "-v", voice,
            "-o", str(output_wav_path),
            "--file-format=WAVE",
            "--data-format=LEI16@22050",
            text,
        ]
        result = run(cmd, capture_output=True, check=False)
        if result.returncode != 0:
            stderr = result.stderr.decode("utf-8", errors="ignore")
            raise RuntimeError(f"macOS say failed: {stderr}")
        return _wav_duration_s(output_wav_path)


def _wav_duration_s(path: Path) -> float:
    with wave.open(str(path), "rb") as f:
        frames = f.getnframes()
        rate = f.getframerate()
    if rate <= 0:
        return 0.0
    return frames / float(rate)
