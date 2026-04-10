from __future__ import annotations

import json
from typing import Any
from urllib import request

from src.providers.llm.base import LLMJsonClient


class OllamaGenerationError(RuntimeError):
    pass


class OllamaJsonClient(LLMJsonClient):
    def __init__(self, base_url: str = "http://localhost:11434", timeout_s: float = 180.0):
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s

    def generate_json(self, *, model: str, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        payload = {
            "model": model,
            "system": system_prompt,
            "prompt": user_prompt,
            "stream": False,
            "format": "json",
        }
        body = json.dumps(payload).encode("utf-8")
        req = request.Request(
            f"{self.base_url}/api/generate",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with request.urlopen(req, timeout=self.timeout_s) as resp:  # nosec B310
                raw = resp.read().decode("utf-8")
        except Exception as exc:  # pragma: no cover
            raise OllamaGenerationError(f"Ollama request failed: {exc}") from exc

        try:
            outer = json.loads(raw)
            response_text = outer["response"]
        except Exception as exc:  # pragma: no cover
            raise OllamaGenerationError("Invalid Ollama response envelope") from exc

        try:
            return json.loads(response_text)
        except json.JSONDecodeError:
            extracted = _extract_json_object(response_text)
            if extracted is None:
                raise OllamaGenerationError("Model did not return valid JSON object")
            return extracted


def _extract_json_object(text: str) -> dict[str, Any] | None:
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    in_string = False
    escape = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                candidate = text[start : idx + 1]
                try:
                    parsed = json.loads(candidate)
                except json.JSONDecodeError:
                    return None
                return parsed if isinstance(parsed, dict) else None
    return None

