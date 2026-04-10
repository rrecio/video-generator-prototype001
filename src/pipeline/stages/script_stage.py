from __future__ import annotations

import json

from src.domain.schemas import ProjectSpecV1, ScriptV1
from src.providers.llm.base import LLMJsonClient


def _unwrap_envelope(data: dict) -> dict:
    """Strip a single-key envelope that some models add, e.g. {"script_v1": {...}}."""
    if len(data) == 1:
        inner = next(iter(data.values()))
        if isinstance(inner, dict):
            return inner
    return data


class ScriptStage:
    def __init__(self, llm: LLMJsonClient, model: str, system_prompt: str):
        self.llm = llm
        self.model = model
        self.system_prompt = system_prompt

    def run(self, project_spec: ProjectSpecV1) -> ScriptV1:
        user_prompt = self._build_user_prompt(project_spec)
        generated = self.llm.generate_json(
            model=self.model,
            system_prompt=self.system_prompt,
            user_prompt=user_prompt,
        )
        data = _unwrap_envelope(generated)
        if project_spec.constraints.max_scenes and isinstance(data.get("scenes"), list):
            data["scenes"] = data["scenes"][: project_spec.constraints.max_scenes]
        return ScriptV1.model_validate(data)

    @staticmethod
    def _build_user_prompt(project_spec: ProjectSpecV1) -> str:
        return (
            "Generate a v1 script JSON for this project spec.\n"
            f"{json.dumps(project_spec.model_dump(mode='json'), ensure_ascii=True, indent=2)}"
        )

