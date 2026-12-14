"""Default provider that makes an unavailable external model diagnosable."""

from __future__ import annotations

from typing import Any


class DisabledPerceptionProvider:
    def run(self, model_name: str, input_image_path: str, **kwargs: Any) -> dict[str, Any]:
        return {
            "status": "unavailable",
            "provider": "disabled",
            "model_name": model_name,
            "input_image_path": input_image_path,
            "message": "Advanced perception is disabled. Configure a perception provider in configs/providers.yaml.",
        }
