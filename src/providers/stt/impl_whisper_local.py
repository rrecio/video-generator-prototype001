from __future__ import annotations

from pathlib import Path

from src.providers.stt.base import STTClient


class WhisperLocalSTTClient(STTClient):
    """
    Local STT adapter for faster-whisper.

    Dependency is optional until M3 runtime setup:
    - pip install faster-whisper
    """

    def __init__(self, model_size: str = "small", compute_type: str = "int8"):
        self.model_size = model_size
        self.compute_type = compute_type
        try:
            from faster_whisper import WhisperModel  # type: ignore
        except Exception as exc:  # pragma: no cover
            raise RuntimeError(
                "faster-whisper is not installed. Install it to use WhisperLocalSTTClient."
            ) from exc
        self._model = WhisperModel(model_size, compute_type=compute_type)

    def transcribe_text(self, *, audio_wav_path: Path, language: str) -> str:
        segments, _info = self._model.transcribe(str(audio_wav_path), language=language)
        parts: list[str] = []
        for segment in segments:
            text = segment.text.strip()
            if text:
                parts.append(text)
        return " ".join(parts).strip()

