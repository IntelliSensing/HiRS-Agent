"""Registry for the three specialist MCP servers."""

from __future__ import annotations

import os
import sys
from typing import Any

from hirs_agent.settings import ConfigurationError, Settings


def category_names(settings: Settings) -> list[str]:
    return list(settings.tools.get("categories", {}).keys())


def module_for_category(settings: Settings, category: str) -> str:
    category = next((name for name in category_names(settings) if name.lower() == category.lower()), category)
    try:
        return settings.tools["categories"][category]["module"]
    except KeyError as exc:
        choices = ", ".join(category_names(settings))
        raise ConfigurationError(f"Unknown tool category {category!r}; choose one of: {choices}") from exc


def mcp_server_config(settings: Settings) -> dict[str, dict[str, Any]]:
    """Build stdio server commands entirely from portable configuration."""
    output_dir = str(settings.output_dir)
    source_dir = str(settings.repo_root / "src")
    python_path = os.environ.get("PYTHONPATH", "")
    child_environment = {
        **os.environ,
        "PYTHONPATH": source_dir if not python_path else f"{source_dir}{os.pathsep}{python_path}",
        "HIRS_CONFIG_DIR": str(settings.config_dir),
    }
    return {
        category: {
            "command": sys.executable,
            "args": ["-m", module_for_category(settings, category), "--temp-dir", output_dir],
            "transport": "stdio",
            "env": child_environment,
        }
        for category in category_names(settings)
    }
