from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path


class STTClient(ABC):
    @abstractmethod
    def transcribe_text(self, *, audio_wav_path: Path, language: str) -> str:
        """
        Return best-effort transcript for a local WAV segment.
        """

