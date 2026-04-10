from __future__ import annotations

import wave
import struct
from pathlib import Path

from src.providers.tts.base import TTSClient

_SAMPLE_RATE = 24000  # Kokoro outputs 24 kHz float32


class KokoroTTSClient(TTSClient):
    """TTS provider using the Kokoro library (local inference, no API key needed).

    Install: pip install '.[kokoro]'

    Available voices (English): af_heart, af_sky, af_bella, af_nicole,
      am_adam, am_michael, bf_emma, bf_isabella, bm_george, bm_lewis
    See https://github.com/hexgrad/kokoro for a full list.
    """

    def __init__(self, default_voice: str = "af_heart", lang_code: str = "a"):
        try:
            from kokoro import KPipeline  # type: ignore[import-untyped]
        except ImportError as exc:
            raise RuntimeError(
                "kokoro not installed. Run: pip install '.[kokoro]'  (requires Python ≤3.13 due to spacy)"
            ) from exc
        self._pipeline = KPipeline(lang_code=lang_code)
        self.default_voice = default_voice

    def synthesize(self, *, text: str, voice_profile: str, output_wav_path: Path) -> float:
        try:
            import numpy as np  # type: ignore[import-untyped]
            import soundfile as sf  # type: ignore[import-untyped]
        except ImportError as exc:
            raise RuntimeError(
                "soundfile not installed. Run: pip install '.[kokoro]'"
            ) from exc

        output_wav_path.parent.mkdir(parents=True, exist_ok=True)
        voice = voice_profile if voice_profile and voice_profile != "default" else self.default_voice

        chunks: list = []
        for _, _, audio in self._pipeline(text, voice=voice, speed=1.0):
            if audio is not None:
                chunks.append(audio)

        if chunks:
            audio_np = np.concatenate(chunks)
        else:
            audio_np = np.zeros(1, dtype=np.float32)

        sf.write(str(output_wav_path), audio_np, _SAMPLE_RATE)
        return len(audio_np) / float(_SAMPLE_RATE)
