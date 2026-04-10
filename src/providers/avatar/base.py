from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path


class AvatarClient(ABC):
    """Abstract base for talking-head video generation from a face image + audio."""

    @abstractmethod
    def generate_talking_head(
        self,
        *,
        face_image_path: Path,
        audio_wav_path: Path,
        output_path: Path,
    ) -> Path:
        """Generate a talking-head video clip.

        Args:
            face_image_path: Static photo of the speaker's face.
            audio_wav_path: WAV audio file that drives the lip-sync.
            output_path: Destination mp4 path.

        Returns:
            Path to the rendered mp4 clip.
        """
