import asyncio
import json
from dataclasses import replace

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin


@pytest.fixture()
def geotiff(tmp_path):
    path = tmp_path / "sample.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=2,
        width=2,
        count=1,
        dtype="float32",
        transform=from_origin(0, 2, 1, 1),
    ) as dataset:
        dataset.write(np.array([[1, 2], [3, 4]], dtype="float32"), 1)
    return path


def test_analysis_and_statistics_minimal_end_to_end(geotiff):
    from hirs_agent.tool_servers import saa

    assert saa.compute_linear_trend.fn([1, 2, 3])[0] == pytest.approx(1.0)
    assert str(geotiff.name) in saa.get_filelist.fn(str(geotiff.parent))


def test_index_and_perception_write_outputs(geotiff, tmp_path, monkeypatch):
    from hirs_agent.tool_servers import spa

    output_dir = tmp_path / "outputs"
    monkeypatch.setattr(spa, "TEMP_DIR", output_dir)
    spa.calculate_ndvi(str(geotiff), str(geotiff), "ndvi.tif")
    spa.threshold_segmentation.fn(str(geotiff), 2, "mask.tif")
    assert (output_dir / "ndvi.tif").is_file()
    assert (output_dir / "mask.tif").is_file()


def test_specialist_servers_expose_paper_tool_counts_and_support_calls(geotiff, tmp_path, monkeypatch):
    from hirs_agent.agents import physical_retrieval, statistical_analytics, surface_parsing
    from hirs_agent.mcp.client import close_mcp_client, get_tools_by_categories, init_mcp_client
    from hirs_agent.mcp.registry import category_names
    from hirs_agent.settings import load_settings

    monkeypatch.setenv("HIRS_PERCEPTION_PROVIDER", "disabled")
    settings = load_settings()
    settings = replace(settings, tools={**settings.tools, "output_dir": str(tmp_path / "mcp_outputs")})
    assert category_names(settings) == ["SPA", "PRA", "SAA"]

    async def check_servers():
        client = await init_mcp_client(settings)
        try:
            spa = {tool.name for tool in get_tools_by_categories(surface_parsing.CATEGORIES)}
            pra = {tool.name for tool in get_tools_by_categories(physical_retrieval.CATEGORIES)}
            saa = {tool.name for tool in get_tools_by_categories(statistical_analytics.CATEGORIES)}
            assert (len(spa), len(pra), len(saa), len(spa | pra | saa)) == (42, 18, 60, 120)
            assert {"calculate_batch_ndvi", "threshold_segmentation", "sar_detection"} <= spa
            assert {"lst_single_channel", "search_remote_sensing_knowledge"} <= pra
            assert {"get_filelist", "calc_batch_image_mean", "compute_linear_trend"} <= saa

            async with client.session("SPA") as session:
                index_result = await session.call_tool(
                    "calculate_batch_ndvi",
                    {
                        "input_nir_paths": [str(geotiff)],
                        "input_red_paths": [str(geotiff)],
                        "output_paths": ["ndvi.tif"],
                    },
                )
                assert not index_result.isError, index_result.content
                with rasterio.open(settings.output_dir / "ndvi.tif") as dataset:
                    np.testing.assert_array_equal(dataset.read(1), np.zeros((2, 2)))
                detection = await session.call_tool("sar_detection", {"img_path": str(geotiff)})
                assert not detection.isError, detection.content
                assert json.loads(detection.content[0].text)["status"] == "unavailable"

            async with client.session("PRA") as session:
                reference = await session.call_tool("search_remote_sensing_knowledge", {"query": "地表温度 LST"})
                assert not reference.isError, reference.content
                assert "Split-window" in reference.content[0].text

            async with client.session("SAA") as session:
                mean = await session.call_tool("calc_batch_image_mean", {"file_list": [str(geotiff)]})
                assert not mean.isError, mean.content
                assert json.loads(mean.content[0].text) == pytest.approx([2.5])
        finally:
            await close_mcp_client()

    asyncio.run(check_servers())
