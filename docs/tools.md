# Tool Servers

HiRS-Agent connects to three MCP servers over stdio. Each specialist receives only its own server's tools.

The tool definitions are in `src/hirs_agent/tool_servers/spa.py`, `pra.py`, and `saa.py`, respectively.

| Server | Registered tools | Composition |
| --- | ---: | --- |
| SPA | 42 | 12 index tools, 15 perception tools, and 15 RGB/SAR provider interfaces |
| PRA | 18 | 17 inversion tools and one local remote sensing knowledge lookup |
| SAA | 60 | 50 statistics tools and 10 analysis tools |

The 15 RGB/SAR interfaces were selected from an earlier research toolkit. They reconstruct the documented tool counts. The archived configs do not establish the exact membership of this group in the paper runs.

The knowledge lookup searches a bundled reference for common indices and retrieval methods. It does not require an embedding model or an external knowledge base.

The workflow launches them automatically. For diagnostics, start an individual service:

```bash
hirs-agent tools serve SAA
```

Every server receives its generated-output directory from `configs/tools.yaml`. Use `--config-dir` to select an alternate configuration set.

SPA runs threshold, geometry, and raster operations locally. Its model-backed perception tools and RGB/SAR interfaces call the configured [vision provider](perception-provider.md). With the default provider they return an unavailable status.
