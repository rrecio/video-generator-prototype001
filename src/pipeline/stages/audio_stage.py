from __future__ import annotations

from pathlib import Path

from src.domain.schemas import AudioPlanV1, AudioTrackV1, ScriptV1, UtteranceV1
from src.providers.tts.base import TTSClient


class AudioStage:
    def __init__(self, tts: TTSClient, output_dir: Path, default_voice_profile: str = "default"):
        self.tts = tts
        self.output_dir = output_dir
        self.default_voice_profile = default_voice_profile

    def run(self, script: ScriptV1) -> AudioPlanV1:
        utterances = _collect_script_utterances(script)
        grouped: dict[str, list[UtteranceV1]] = {}
        cursor = 0.0

        for utterance in utterances:
            voice = utterance.voice_profile or self.default_voice_profile
            wav_path = self.output_dir / "audio" / f"utt_{utterance.utterance_index:04d}.wav"
            duration = self.tts.synthesize(
                text=utterance.text,
                voice_profile=voice,
                output_wav_path=wav_path,
            )
            timed = utterance.model_copy(
                update={
                    "voice_profile": voice,
                    "start_time_s": round(cursor, 3),
                    "duration_s": round(duration, 3),
                    "audio_file_path": str(wav_path),
                }
            )
            cursor += max(duration, 0.0)
            grouped.setdefault(timed.speaker, []).append(timed)

        tracks = [
            AudioTrackV1(
                speaker=speaker,
                voice_profile=_majority_voice(utterances_for_speaker),
                utterances=utterances_for_speaker,
            )
            for speaker, utterances_for_speaker in grouped.items()
        ]
        return AudioPlanV1(
            audio_plan_version="v1",
            project_id=script.project_id,
            tracks=tracks,
        )


def _collect_script_utterances(script: ScriptV1) -> list[UtteranceV1]:
    """Collect TTS-able utterances from a script.

    If a scene has explicit dialogue utterances, use those.
    If a scene has only a narration string (common when the LLM prefers narration over dialogue),
    synthesise a single UtteranceV1 using scene_index as the utterance_index so it aligns
    with the scene_plan's narration_utterances references.
    """
    utterances: list[UtteranceV1] = []
    for scene in script.scenes:
        if scene.dialogue:
            utterances.extend(scene.dialogue)
        elif scene.narration:
            utterances.append(
                UtteranceV1(
                    utterance_index=scene.scene_index,
                    speaker="narrator",
                    text=scene.narration,
                )
            )
    return sorted(utterances, key=lambda u: u.utterance_index)


def _majority_voice(utterances: list[UtteranceV1]) -> str | None:
    if not utterances:
        return None
    counts: dict[str, int] = {}
    for utt in utterances:
        if utt.voice_profile:
            counts[utt.voice_profile] = counts.get(utt.voice_profile, 0) + 1
    if not counts:
        return None
    return max(counts.items(), key=lambda kv: kv[1])[0]

