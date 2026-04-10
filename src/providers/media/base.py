from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path


class MediaAssetClient(ABC):
    @abstractmethod
    def generate_image(
        self,
        *,
        prompt: str,
        output_path: Path,
        negative_prompt: str | None = None,
    ) -> Path:
        """Generate a local image asset from a prompt."""

    @abstractmethod
    def generate_video_clip(
        self,
        *,
        prompt: str,
        duration_s: float,
        output_path: Path,
        negative_prompt: str | None = None,
    ) -> Path:
        """Generate a local video clip from a prompt."""

