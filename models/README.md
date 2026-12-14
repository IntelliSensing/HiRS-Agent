# External Model Assets

Keep local weights in a directory of your choice. For example, the paths in the [model profile examples](../docs/models.md) can be resolved against this layout.

```text
models-root/
  my-model/
  my-base-model/
  adapters/
    my-adapter/
```

Set `--models-root /path/to/models-root` or the `HIRS_MODELS_DIR` environment variable to that directory. A profile path such as `models/my-model` then resolves to `/path/to/models-root/my-model`. Absolute paths in `configs/models.yaml` can also point directly to your weights.

Start the inference server with the model path and configure its endpoint in `runtime.yaml`. For a local layout check, set `require_local_models: true` and run `hirs-agent validate --models-root /path/to/models-root` with the desired profile. To verify hashes, supply a local `models/manifest.json` with a `files` list of entries containing `path` and `sha256`, then add `--verify-models`.
