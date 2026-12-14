# Perception Provider

SPA's model-backed perception tools and RGB/SAR interfaces require a vision provider. The default `disabled` provider returns a structured unavailable status.

For interface testing, set `perception.provider: example` in `configs/providers.yaml`, or set `HIRS_PERCEPTION_PROVIDER=example`. The example provider returns a deterministic JSON-compatible response.

To integrate a production provider, implement `run(model_name, input_image_path, **kwargs)` and extend `perception_providers/loader.py`. Keep credentials and service URLs outside the repository configuration, such as environment variables or an untracked config directory.
