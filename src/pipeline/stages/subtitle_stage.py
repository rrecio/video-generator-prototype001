from __future__ import annotations

from src.domain.schemas import AudioPlanV1, SubtitleCueV1, SubtitlesV1
from src.providers.stt.base import STTClient

# Colour map for ASS subtitle styles (BGR hex, as per ASS spec).
_SPEAKER_STYLES: dict[str, dict] = {
    "narrator": {"colour": "&H00FFFFFF", "bold": 0},   # white
    "speaker1": {"colour": "&H0000FFFF", "bold": 1},   # yellow
    "speaker2": {"colour": "&H0080FF00", "bold": 1},   # green
    "speaker3": {"colour": "&H00FF8000", "bold": 1},   # blue-ish
}
_DEFAULT_STYLE = {"colour": "&H00AAAAAA", "bold": 0}


def _fmt_ass_time(seconds: float) -> str:
    """Format seconds as ASS timestamp H:MM:SS.cc"""
    cs = int(round(seconds * 100))
    h = cs // 360000
    cs %= 360000
    m = cs // 6000
    cs %= 6000
    s = cs // 100
    cs %= 100
    return f"{h}:{m:02}:{s:02}.{cs:02}"


def _render_ass(cues: list[SubtitleCueV1], language: str) -> str:
    """Build a minimal ASS/SSA script with per-speaker colour styles."""
    header = (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        "PlayResX: 1920\n"
        "PlayResY: 1080\n"
        f"Language: {language}\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour,"
        " Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle,"
        " Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
    )
    style_lines = ""
    for name, props in _SPEAKER_STYLES.items():
        style_lines += (
            f"Style: {name},{props['colour']},{{}},{{}},{{}},"
            f"{props['bold']},0,0,0,100,100,0,0,1,2,1,2,80,80,60,1\n"
        )
        # Rewrite as proper ASS Style line
    # Build style lines properly
    style_lines = ""
    for name, props in _SPEAKER_STYLES.items():
        style_lines += (
            f"Style: {name},Arial,52,{props['colour']},&H000000FF,&H00000000,&H64000000,"
            f"{props['bold']},0,0,0,100,100,0,0,1,2,1,2,80,80,60,1\n"
        )
    style_lines += (
        f"Style: Default,Arial,52,{_DEFAULT_STYLE['colour']},&H000000FF,&H00000000,&H64000000,"
        f"0,0,0,0,100,100,0,0,1,2,1,2,80,80,60,1\n"
    )
    events_header = (
        "\n[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )
    event_lines = ""
    for cue in cues:
        style = cue.speaker if cue.speaker and cue.speaker in _SPEAKER_STYLES else "Default"
        event_lines += (
            f"Dialogue: 0,{_fmt_ass_time(cue.start_time_s)},"
            f"{_fmt_ass_time(cue.end_time_s)},{style},,0,0,0,,{cue.text}\n"
        )
    return header + style_lines + events_header + event_lines


class SubtitleStage:
    def __init__(self, stt: STTClient | None = None, styled_subtitles: bool = False):
        self.stt = stt
        self.styled_subtitles = styled_subtitles

    def run(self, audio_plan: AudioPlanV1, language: str = "en") -> SubtitlesV1:
        utterances = []
        for track in audio_plan.tracks:
            utterances.extend(track.utterances)
        utterances.sort(key=lambda u: (u.start_time_s or 0.0, u.utterance_index))

        cues: list[SubtitleCueV1] = []
        for idx, utt in enumerate(utterances):
            start = float(utt.start_time_s or 0.0)
            duration = float(utt.duration_s or 0.0)
            end = start + max(duration, 0.001)
            text = utt.text
            if self.stt and utt.audio_file_path:
                from pathlib import Path

                stt_text = self.stt.transcribe_text(audio_wav_path=Path(utt.audio_file_path), language=language).strip()
                if stt_text:
                    text = stt_text
            cues.append(
                SubtitleCueV1(
                    cue_index=idx,
                    start_time_s=round(start, 3),
                    end_time_s=round(end, 3),
                    text=text,
                    source_utterance_index=utt.utterance_index,
                    speaker=utt.speaker,
                )
            )

        subtitle_format = "srt"
        styled_content = None
        if self.styled_subtitles:
            subtitle_format = "ass"
            styled_content = _render_ass(cues, language)

        return SubtitlesV1(
            subtitles_version="v1",
            project_id=audio_plan.project_id,
            language=language,
            cues=cues,
            format=subtitle_format,
            styled_content=styled_content,
        )

