"""Minimal provider template for integration testing and extension."""

from __future__ import annotations

from typing import Any


class ExamplePerceptionProvider:
    def run(self, model_name: str, input_image_path: str, **kwargs: Any) -> dict[str, Any]:
        return {
            "status": "ok",
            "provider": "example",
            "model_name": model_name,
            "input_image_path": input_image_path,
            "arguments": kwargs,
            "message": "Example provider completed an interface-only call.",
        }
