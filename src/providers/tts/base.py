from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path


class TTSClient(ABC):
    @abstractmethod
    def synthesize(self, *, text: str, voice_profile: str, output_wav_path: Path) -> float:
        """
        Synthesize text to WAV and return duration in seconds.
        """

