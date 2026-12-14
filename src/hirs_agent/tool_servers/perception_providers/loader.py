"""Provider selection without a dependency on a particular vision runtime."""

from __future__ import annotations

import os

from hirs_agent.settings import configured_provider_name, load_settings
from hirs_agent.tool_servers.perception_providers.disabled import DisabledPerceptionProvider
from hirs_agent.tool_servers.perception_providers.example import ExamplePerceptionProvider


def get_perception_provider():
    name = configured_provider_name(load_settings(config_dir=os.getenv("HIRS_CONFIG_DIR"))).lower()
    if name == "example":
        return ExamplePerceptionProvider()
    if name == "disabled":
        return DisabledPerceptionProvider()
    raise ValueError(f"Unsupported perception provider: {name}")
