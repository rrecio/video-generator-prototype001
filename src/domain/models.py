from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ProjectSpec:
    project_id: str
    brief: str
    language: str
    tone: str
    style: str


@dataclass(frozen=True)
class SceneSpec:
    scene_index: int
    scene_title: str
    visual_description: str


@dataclass(frozen=True)
class ShotSpec:
    shot_index: int
    shot_type: str
    duration_estimate_s: float
    camera_prompt: str
    background_prompt: str


@dataclass(frozen=True)
class VoiceTrack:
    speaker: str
    voice_profile: str | None = None
    utterance_indices: list[int] = field(default_factory=list)


@dataclass(frozen=True)
class SubtitleCue:
    cue_index: int
    start_time_s: float
    end_time_s: float
    text: str


@dataclass(frozen=True)
class TimelineScene:
    scene_index: int
    start_time_s: float
    duration_s: float


@dataclass(frozen=True)
class Timeline:
    duration_s: float
    scenes: list[TimelineScene] = field(default_factory=list)

