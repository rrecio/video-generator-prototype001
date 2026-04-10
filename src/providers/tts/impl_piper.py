from __future__ import annotations

import wave
from pathlib import Path

from src.providers.tts.base import TTSClient

# Default model path — override with --piper-model-path or PIPER_MODEL_PATH env var.
_DEFAULT_MODEL_PATH = "~/.local/share/piper-voices/en_US-lessac-medium.onnx"


class PiperTTSClient(TTSClient):
    """TTS provider using the piper-tts Python library (no external binary needed).

    Install: pip install '.[piper]'
    Download a voice model, e.g.:
      curl -L https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx \
           -o ~/.local/share/piper-voices/en_US-lessac-medium.onnx
      curl -L https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx.json \
           -o ~/.local/share/piper-voices/en_US-lessac-medium.onnx.json

    voice_profile is currently a metadata hook (single model per client instance).
    """

    def __init__(
        self,
        model_path: str | None = None,
        # Legacy parameter kept for backwards compatibility — ignored by this implementation.
        piper_bin: str = "piper",
    ):
        import os
        resolved = Path(model_path or os.environ.get("PIPER_MODEL_PATH", _DEFAULT_MODEL_PATH)).expanduser()
        try:
            from piper.voice import PiperVoice  # type: ignore[import-untyped]
        except ImportError as exc:
            raise RuntimeError(
                "piper-tts not installed. Run: pip install '.[piper]'"
            ) from exc
        if not resolved.exists():
            raise FileNotFoundError(
                f"Piper model not found at {resolved}. "
                "Download it from https://huggingface.co/rhasspy/piper-voices "
                "or pass --piper-model-path."
            )
        self._voice = PiperVoice.load(str(resolved))

    def synthesize(self, *, text: str, voice_profile: str, output_wav_path: Path) -> float:
        output_wav_path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(output_wav_path), "wb") as wav_file:
            self._voice.synthesize_wav(text, wav_file)
        return _wav_duration_s(output_wav_path)


def _wav_duration_s(path: Path) -> float:
    with wave.open(str(path), "rb") as f:
        frames = f.getnframes()
        rate = f.getframerate()
    if rate <= 0:
        return 0.0
    return frames / float(rate)
