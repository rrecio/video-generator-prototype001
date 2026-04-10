from __future__ import annotations

import json

from src.domain.schemas import ProjectSpecV1, ScenePlanV1, ScriptV1
from src.providers.llm.base import LLMJsonClient


def _unwrap_envelope(data: dict) -> dict:
    """Strip a single-key envelope that some models add, e.g. {"scene_plan_v1": {...}}."""
    if len(data) == 1:
        inner = next(iter(data.values()))
        if isinstance(inner, dict):
            return inner
    return data


_SHOT_FIELD_ALIASES: dict[str, str] = {
    # Common LLM typos for prompt fields
    "camera_promppt": "camera_prompt",
    "camera_prompot": "camera_prompt",
    "background_promppt": "background_prompt",
    "background_prompot": "background_prompt",
    "negative_promppt": "negative_prompt",
    "negative_prompot": "negative_prompt",
}

_SHOT_TYPE_TO_MOTION: dict[str, str] = {
    "establishing": "zoom_in",
    "wide": "zoom_in",
    "close-up": "zoom_in",
    "close_up": "zoom_in",
    "closeup": "zoom_in",
    "cutaway": "pan_right",
    "medium": "static",
    "insert": "static",
    "reaction": "static",
}


def _fix_shot_typos(data: dict) -> dict:
    """Correct known LLM typos in shot field names before Pydantic validation."""
    scenes = data.get("scenes")
    if not isinstance(scenes, list):
        return data
    for scene in scenes:
        for shot in scene.get("shots", []):
            for bad, good in _SHOT_FIELD_ALIASES.items():
                if bad in shot:
                    shot[good] = shot.pop(bad)
    return data


_VALID_SHOT_FIELDS = {
    "shot_index", "shot_type", "duration_estimate_s",
    "camera_prompt", "background_prompt", "motion_style", "negative_prompt",
}


def _strip_unknown_shot_fields(data: dict) -> dict:
    """Remove any shot fields the LLM invented that aren't in ShotSpecV1."""
    scenes = data.get("scenes")
    if not isinstance(scenes, list):
        return data
    for scene in scenes:
        for shot in scene.get("shots", []):
            for key in list(shot.keys()):
                if key not in _VALID_SHOT_FIELDS:
                    shot.pop(key)
    return data


def _fill_missing_shot_fields(data: dict) -> dict:
    """Provide defaults for any required shot fields the LLM omitted."""
    scenes = data.get("scenes")
    if not isinstance(scenes, list):
        return data
    for scene in scenes:
        visual_intent = scene.get("visual_intent", "cinematic scene")
        for shot in scene.get("shots", []):
            if not shot.get("camera_prompt"):
                shot["camera_prompt"] = "static wide angle"
            if not shot.get("background_prompt"):
                shot["background_prompt"] = (
                    f"{visual_intent}, cinematic photography, "
                    "dramatic lighting, photorealistic, 8k"
                )
    return data


def _assign_motion_styles(data: dict) -> dict:
    """Set motion_style on each shot when the LLM omits the field."""
    scenes = data.get("scenes")
    if not isinstance(scenes, list):
        return data
    for scene in scenes:
        for shot in scene.get("shots", []):
            if "motion_style" not in shot:
                shot_type = shot.get("shot_type", "").lower().replace(" ", "_")
                shot["motion_style"] = _SHOT_TYPE_TO_MOTION.get(shot_type, "static")
    return data


class SceneStage:
    def __init__(self, llm: LLMJsonClient, model: str, system_prompt: str):
        self.llm = llm
        self.model = model
        self.system_prompt = system_prompt

    def run(self, project_spec: ProjectSpecV1, script: ScriptV1) -> ScenePlanV1:
        user_prompt = self._build_user_prompt(project_spec, script)
        generated = self.llm.generate_json(
            model=self.model,
            system_prompt=self.system_prompt,
            user_prompt=user_prompt,
        )
        return ScenePlanV1.model_validate(
            _assign_motion_styles(
                _fill_missing_shot_fields(
                    _strip_unknown_shot_fields(
                        _fix_shot_typos(
                            _unwrap_envelope(generated)
                        )
                    )
                )
            )
        )

    @staticmethod
    def _build_user_prompt(project_spec: ProjectSpecV1, script: ScriptV1) -> str:
        return (
            "Generate a v1 scene_plan JSON from this project spec and script.\n"
            f"project_spec={json.dumps(project_spec.model_dump(mode='json'), ensure_ascii=True)}\n"
            f"script={json.dumps(script.model_dump(mode='json'), ensure_ascii=True)}"
        )

