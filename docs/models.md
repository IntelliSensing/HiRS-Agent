# Models

HiRS-Agent sends inference requests to the OpenAI-compatible endpoint configured in `runtime.yaml`. To use an existing endpoint, set `endpoint.base_url` and `endpoint.model` and keep `require_local_models: false`.

## Local Model Profiles

Edit `configs/models.yaml` to register your local model paths. The shipped configuration defines example profiles for a merged model and a base model with a PEFT LoRA adapter.

```yaml
models:
  custom_model:
    format: merged
    path: models/my-model
    serve_name: my-model
  custom_base:
    format: base
    path: models/my-base-model
    serve_name: my-base-model
  custom_adapter:
    format: peft_adapter
    base_model: custom_base
    adapter_path: models/adapters/my-adapter
    serve_name: my-adapter
```

Set `model_key` in `configs/runtime.yaml` or select a profile with `--model`. Leave `endpoint.model` empty to use the profile's `serve_name`. Set `require_local_models: true` to have `validate` check the selected model's local layout.

## Serving a LoRA Adapter

Start vLLM with the base model that the adapter was trained against. This example exposes the adapter as `my-adapter`. See the [vLLM LoRA guide](https://docs.vllm.ai/en/latest/features/lora/) for serving options.

```bash
vllm serve /path/to/models/my-base-model \
  --served-model-name my-base-model \
  --enable-lora \
  --lora-modules my-adapter=/path/to/models/adapters/my-adapter
```

Select `custom_adapter` with `--model custom_adapter` and use `my-adapter` as the endpoint model name, either explicitly in `runtime.yaml` or through the profile's `serve_name`. See the [external model layout](../models/README.md) for the corresponding paths.
