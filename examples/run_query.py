"""Run a single query from Python after starting a compatible model server."""

import asyncio

from hirs_agent.settings import load_settings
from hirs_agent.workflow.graph import run_query


async def main() -> None:
    settings = load_settings(data_root="/path/to/data")
    result = await run_query("List GeoTIFF files in the configured data directory.", settings)
    print(result["final"])
    print(result["trace_path"])


if __name__ == "__main__":
    asyncio.run(main())
