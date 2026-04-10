from __future__ import annotations

import datetime as _dt
from typing import Literal

from pydantic import BaseModel, Field, ConfigDict, field_validator


def _utc_now_iso() -> str:
    # Keep timestamps deterministic-format (ISO 8601 UTC).
    return _dt.datetime.now(tz=_dt.timezone.utc).isoformat()


class ProjectResolutionV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    width: int = Field(..., ge=1, le=10000)
    height: int = Field(..., ge=1, le=10000)


class ProjectConstraintsV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    language: str = Field(default="en", min_length=2)
    tone: str = Field(..., min_length=1)
    style: str = Field(..., min_length=1)

    target_duration_s: float | None = Field(default=None, ge=1.0, le=6000.0)
    aspect_ratio: str | None = Field(default=None, pattern=r"^\d+:\d+$")
    max_scenes: int = Field(default=12, ge=1, le=200)

    seed: int | None = Field(default=None)


class ProjectOutputV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    resolution: ProjectResolutionV1
    fps: int = Field(default=30, ge=1, le=240)
    format: Literal["mp4", "mov"] = Field(default="mp4")


class ProjectSpecV1(BaseModel):
    """
    v1 contract for the entire run.

    This file is consumed by every pipeline stage and is meant to be stable.
    """

    model_config = ConfigDict(extra="forbid")

    spec_version: Literal["v1"] = Field(default="v1")
    project_id: str = Field(..., min_length=1)
    created_at: str = Field(default_factory=_utc_now_iso)

    brief: str = Field(..., min_length=1)
    constraints: ProjectConstraintsV1
    output: ProjectOutputV1


class UtteranceV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # Stable within a run; used to connect script -> audio -> subtitles.
    utterance_index: int = Field(..., ge=0)
    speaker: str = Field(..., min_length=1)
    text: str = Field(..., min_length=1)

    # TTS selection (provider-specific meaning is handled in adapters).
    voice_profile: str | None = Field(default=None)

    # Assigned after audio is generated.
    start_time_s: float | None = Field(default=None, ge=0.0)
    duration_s: float | None = Field(default=None, gt=0.0)
    audio_file_path: str | None = Field(default=None, min_length=1)


class ScriptSceneV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scene_index: int = Field(..., ge=0)
    scene_title: str = Field(..., min_length=1)

    # High-level visual intent for later planning stages.
    visual_description: str = Field(..., min_length=1)

    # Dialog/narration content only; no timestamps at this point.
    narration: str | None = Field(default=None, min_length=1)
    dialogue: list[UtteranceV1] = Field(default_factory=list)

    # Used for planning only; timeline will be based on generated audio.
    duration_estimate_s: float | None = Field(default=None, ge=0.5, le=1200.0)


class ScriptV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    script_version: Literal["v1"] = Field(default="v1")
    project_id: str
    title: str = Field(..., min_length=1)

    # Acts are optional; stages can infer from scenes.
    scenes: list[ScriptSceneV1] = Field(default_factory=list)

    @field_validator("scenes")
    @classmethod
    def _scenes_non_empty(cls, v: list[ScriptSceneV1]) -> list[ScriptSceneV1]:
        if not v:
            raise ValueError("scenes must not be empty")
        return v


class ShotSpecV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    shot_index: int = Field(..., ge=0)
    shot_type: str = Field(..., min_length=1)
    duration_estimate_s: float = Field(..., ge=0.3, le=1200.0)

    # Prompts used by local media adapters (image/video generation).
    camera_prompt: str = Field(..., min_length=1)
    background_prompt: str = Field(..., min_length=1)

    # Camera motion applied to this shot during rendering (Ken Burns effect).
    motion_style: Literal["zoom_in", "zoom_out", "pan_left", "pan_right", "static"] = Field(default="static")
    # What to avoid in image/video generation for this shot.
    negative_prompt: str = Field(default="")


class SceneCardV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scene_index: int = Field(..., ge=0)
    visual_intent: str = Field(..., min_length=1)
    shots: list[ShotSpecV1] = Field(default_factory=list)

    narration_utterances: list[int] = Field(default_factory=list, description="Indices into Script utterances")

    @field_validator("shots")
    @classmethod
    def _shots_non_empty(cls, v: list[ShotSpecV1]) -> list[ShotSpecV1]:
        if not v:
            raise ValueError("shots must not be empty")
        return v


class ScenePlanV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scene_plan_version: Literal["v1"] = Field(default="v1")
    project_id: str

    scenes: list[SceneCardV1] = Field(default_factory=list)


class AudioTrackV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    speaker: str
    voice_profile: str | None = None
    utterances: list[UtteranceV1] = Field(default_factory=list)


class AudioPlanV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    audio_plan_version: Literal["v1"] = Field(default="v1")
    project_id: str

    tracks: list[AudioTrackV1] = Field(default_factory=list)


class SubtitleCueV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cue_index: int = Field(..., ge=0)
    start_time_s: float = Field(..., ge=0.0)
    end_time_s: float = Field(..., gt=0.0)
    text: str = Field(..., min_length=1)

    # Optional linkage back to UtteranceV1. Useful for debugging alignment.
    source_utterance_index: int | None = None
    # Speaker name — used for colour-coding in ASS format.
    speaker: str | None = Field(default=None)

    @field_validator("end_time_s")
    @classmethod
    def _validate_end_time(cls, end_time_s: float, info):  # type: ignore[no-untyped-def]
        # Can't compare with start_time_s here because it's in a different field.
        # We'll do full cross-field validation in the model validator below.
        if end_time_s < 0.0:
            raise ValueError("end_time_s must be >= 0")
        return end_time_s


class SubtitlesV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    subtitles_version: Literal["v1"] = Field(default="v1")
    project_id: str
    language: str = Field(default="en", min_length=2)

    cues: list[SubtitleCueV1] = Field(default_factory=list)
    # When format="ass", styled_content holds the full ASS script text.
    format: Literal["srt", "ass"] = Field(default="srt")
    styled_content: str | None = Field(default=None)

    @field_validator("cues")
    @classmethod
    def _validate_cues_order(cls, v: list[SubtitleCueV1]) -> list[SubtitleCueV1]:
        if not v:
            raise ValueError("cues must not be empty")
        # Ensure strictly increasing start times and valid spans.
        last_start = -1.0
        for cue in v:
            if cue.start_time_s < last_start:
                raise ValueError("subtitle cues must be in non-decreasing start order")
            if cue.end_time_s <= cue.start_time_s:
                raise ValueError("subtitle cue end_time_s must be > start_time_s")
            last_start = cue.start_time_s
        return v


class TimelineScenePlacementV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scene_index: int = Field(..., ge=0)
    start_time_s: float = Field(..., ge=0.0)
    duration_s: float = Field(..., gt=0.0)
    motion_style: str = Field(default="static")
    scene_title: str = Field(default="")


class AvatarClipV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    speaker: str = Field(..., min_length=1)
    clip_path: str = Field(..., min_length=1)
    start_time_s: float = Field(..., ge=0.0)
    duration_s: float = Field(..., gt=0.0)


class AvatarPlanV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    avatar_plan_version: Literal["v1"] = Field(default="v1")
    project_id: str
    avatar_image_path: str = Field(..., min_length=1)
    chroma_key_color: str | None = Field(default=None)
    clips: list[AvatarClipV1] = Field(default_factory=list)


class TimelineV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    timeline_version: Literal["v1"] = Field(default="v1")
    project_id: str

    duration_s: float = Field(..., gt=0.0)
    scenes: list[TimelineScenePlacementV1] = Field(default_factory=list)

