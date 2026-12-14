from hirs_agent.tool_servers.perception_providers.disabled import DisabledPerceptionProvider
from hirs_agent.tool_servers.perception_providers.example import ExamplePerceptionProvider


def test_disabled_provider_returns_diagnostic_result():
    result = DisabledPerceptionProvider().run("MSCN", "image.tif")
    assert result["status"] == "unavailable"
    assert result["model_name"] == "MSCN"


def test_example_provider_implements_provider_contract():
    result = ExamplePerceptionProvider().run("SAM2", "image.tif", bbox=[1, 2, 3, 4])
    assert result["status"] == "ok"
    assert result["arguments"]["bbox"] == [1, 2, 3, 4]
