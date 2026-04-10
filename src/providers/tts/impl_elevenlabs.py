from __future__ import annotations

import io
import os
import struct
import wave
from pathlib import Path

from src.providers.tts.base import TTSClient

_API_BASE = "https://api.elevenlabs.io/v1"
_SAMPLE_RATE = 24000
_SAMPLE_WIDTH = 2  # 16-bit PCM


def _pcm_to_wav(pcm_bytes: bytes, output_path: Path, sample_rate: int = _SAMPLE_RATE) -> None:
    """Write raw 16-bit PCM bytes to a WAV file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(output_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(_SAMPLE_WIDTH)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)


class ElevenLabsTTSClient(TTSClient):
    """TTS provider using the ElevenLabs REST API (cloud, requires API key).

    Set ELEVENLABS_API_KEY environment variable or pass api_key= directly.

    voice_profile is treated as a voice_id string (from ElevenLabs voice library).
    When voice_profile is "default" or empty, default_voice_id is used.

    Install: pip install '.[elevenlabs]'
    """

    def __init__(
        self,
        api_key: str | None = None,
        default_voice_id: str = "EXAVITQu4vr4xnSDxMaL",  # "Bella"
        model_id: str = "eleven_turbo_v2_5",
    ):
        self.api_key = api_key or os.environ.get("ELEVENLABS_API_KEY", "")
        if not self.api_key:
            raise ValueError(
                "ElevenLabs API key required. Set ELEVENLABS_API_KEY env var or pass api_key=."
            )
        self.default_voice_id = default_voice_id
        self.model_id = model_id

    def synthesize(self, *, text: str, voice_profile: str, output_wav_path: Path) -> float:
        try:
            import requests  # type: ignore[import-untyped]
        except ImportError as exc:
            raise RuntimeError(
                "requests not installed. Run: pip install '.[elevenlabs]'"
            ) from exc

        output_wav_path.parent.mkdir(parents=True, exist_ok=True)
        voice_id = (
            voice_profile
            if voice_profile and voice_profile != "default"
            else self.default_voice_id
        )
        url = f"{_API_BASE}/text-to-speech/{voice_id}/stream"
        headers = {
            "xi-api-key": self.api_key,
            "Content-Type": "application/json",
        }
        payload = {
            "text": text,
            "model_id": self.model_id,
            "output_format": "pcm_24000",
        }
        resp = requests.post(url, headers=headers, json=payload, stream=True, timeout=60)
        resp.raise_for_status()

        pcm_bytes = b"".join(resp.iter_content(chunk_size=4096))
        _pcm_to_wav(pcm_bytes, output_wav_path, sample_rate=_SAMPLE_RATE)

        n_frames = len(pcm_bytes) // _SAMPLE_WIDTH
        return n_frames / float(_SAMPLE_RATE)
