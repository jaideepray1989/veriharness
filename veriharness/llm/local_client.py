from __future__ import annotations

import json
import urllib.request

from veriharness.core.types import LeafRequest
from veriharness.leaves.prompts import render_leaf_prompt


class LocalClient:
    name = "local"

    def __init__(
        self,
        endpoint: str = "http://localhost:11434/v1/chat/completions",
        model: str = "local",
        max_tokens: int = 768,
        temperature: float = 0.0,
        top_p: float | None = None,
        seed: int | None = None,
        timeout_seconds: int = 120,
    ) -> None:
        self.endpoint = endpoint
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.seed = seed
        self.timeout_seconds = timeout_seconds

    def generate(self, request: LeafRequest) -> str:
        data = self.chat(
            [
                {"role": "system", "content": "Return only LeafOutput JSON."},
                {"role": "user", "content": render_leaf_prompt(request)},
            ]
        )
        return data["choices"][0]["message"]["content"]

    def chat(self, messages: list[dict[str, str]], *, response_format: dict | None = None) -> dict:
        """Keep usage and finish metadata for callers that score multi-turn conversations."""
        payload = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "stream": False,
            "messages": messages,
        }
        if response_format is not None:
            payload["response_format"] = response_format
        if self.top_p is not None:
            payload["top_p"] = self.top_p
        if self.seed is not None:
            payload["seed"] = self.seed
        req = urllib.request.Request(
            self.endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout_seconds) as response:  # nosec - user configured local endpoint
            return json.loads(response.read().decode("utf-8"))
