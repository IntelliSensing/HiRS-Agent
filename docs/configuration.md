# Configuration

All paths in `configs/` are repository-relative by default. No configuration requires a fixed checkout location.

- `runtime.yaml`: selected model key, endpoint URL, generation settings, external data root, and runtime directory.
- `models.yaml`: model profiles, local paths, names exposed by the inference server, and optional base-model and adapter pairings.
- `tools.yaml`: the three specialist MCP servers and their generated-output directory.
- `providers.yaml`: the advanced perception provider selection.

Set the endpoint in `configs/runtime.yaml`. Replace `my-model` with the name exposed by your inference server.

```yaml
endpoint:
  base_url: http://127.0.0.1:8000/v1
  model: my-model
  api_key_env: OPENAI_API_KEY
```

Set the named environment variable if the server requires an API key. When `endpoint.model` is empty, HiRS-Agent uses the selected profile's `serve_name` from `models.yaml`.

Use `--config-dir` to select a directory containing the four YAML files. Use `--model` to select a profile key from that directory's `models.yaml`.

```bash
hirs-agent run --config-dir /path/to/configs --data-root /path/to/data --model custom_model --question "..."
```

The example uses the `custom_model` profile shown in [models.md](models.md). See [the external model layout](../models/README.md) for how `--models-root` and `HIRS_MODELS_DIR` resolve paths.
