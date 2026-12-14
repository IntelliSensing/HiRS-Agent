"""Contract for optional model-backed perception operations."""

from __future__ import annotations

from typing import Any, Protocol


class PerceptionProvider(Protocol):
    def run(self, model_name: str, input_image_path: str, **kwargs: Any) -> Any:
        """Run a named perception capability and return a JSON-serializable result."""
