"""Configuration loading and portable path resolution."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import os

import yaml


class ConfigurationError(RuntimeError):
    """Raised when the installation configuration is incomplete."""


def repository_root() -> Path:
    """Find the checkout root without depending on a machine-specific path."""
    for candidate in (Path(__file__).resolve(), *Path(__file__).resolve().parents):
        if (candidate / "configs").is_dir() and (candidate / "pyproject.toml").is_file():
            return candidate
    raise ConfigurationError("Cannot locate the HiRS-Agent repository root")


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ConfigurationError(f"Missing configuration file: {path}")
    with path.open("r", encoding="utf-8") as handle:
        content = yaml.safe_load(handle) or {}
    if not isinstance(content, dict):
        raise ConfigurationError(f"Configuration must be a mapping: {path}")
    return content


def _resolve(value: str | Path | None, base: Path) -> Path | None:
    if value in (None, ""):
        return None
    path = Path(value).expanduser()
    return path if path.is_absolute() else (base / path).resolve()


@dataclass(frozen=True)
class Settings:
    repo_root: Path
    config_dir: Path
    runtime: dict[str, Any]
    tools: dict[str, Any]
    providers: dict[str, Any]
    models: dict[str, Any]
    data_root: Path | None
    model_key: str
    models_root: Path | None = None

    @property
    def runtime_dir(self) -> Path:
        return _resolve(self.runtime.get("runtime_dir", "runtime"), self.repo_root)  # type: ignore[return-value]

    @property
    def output_dir(self) -> Path:
        return _resolve(self.tools.get("output_dir", "runtime/outputs"), self.repo_root)  # type: ignore[return-value]

    @property
    def trace_dir(self) -> Path:
        return self.runtime_dir / "traces"

    @property
    def model_spec(self) -> dict[str, Any]:
        try:
            return self.models["models"][self.model_key]
        except KeyError as exc:
            raise ConfigurationError(f"Unknown model_key: {self.model_key}") from exc

    def model_path(self, key: str | None = None) -> Path:
        spec = self.models["models"][key or self.model_key]
        field = "adapter_path" if "adapter_path" in spec else "path"
        raw_path = Path(spec.get(field, ""))
        if self.models_root is not None and raw_path.parts and raw_path.parts[0] == "models":
            path = (self.models_root / Path(*raw_path.parts[1:])).resolve()
        else:
            path = _resolve(raw_path, self.repo_root)
        if path is None:
            raise ConfigurationError(f"Model {key or self.model_key} has no {field}")
        return path

    def model_base_path(self) -> Path | None:
        spec = self.model_spec
        base_key = spec.get("base_model")
        return self.model_path(base_key) if base_key else None

    def endpoint_model_name(self) -> str:
        configured = self.runtime.get("endpoint", {}).get("model")
        return configured or self.model_spec["serve_name"]


def load_settings(
    config_dir: str | Path | None = None,
    data_root: str | Path | None = None,
    model_key: str | None = None,
    models_root: str | Path | None = None,
) -> Settings:
    root = repository_root()
    config_path = _resolve(config_dir, Path.cwd()) if config_dir else root / "configs"
    assert config_path is not None
    runtime = _load_yaml(config_path / "runtime.yaml")
    tools = _load_yaml(config_path / "tools.yaml")
    providers = _load_yaml(config_path / "providers.yaml")
    models = _load_yaml(config_path / "models.yaml")
    selected_data_root = _resolve(data_root, Path.cwd()) if data_root else _resolve(runtime.get("data_root"), root)
    selected_model = model_key or runtime.get("model_key")
    selected_models_root = _resolve(models_root, Path.cwd()) if models_root else _resolve(os.getenv("HIRS_MODELS_DIR"), Path.cwd())
    if not selected_model:
        raise ConfigurationError("runtime.yaml must define model_key")
    return Settings(root, config_path, runtime, tools, providers, models, selected_data_root, selected_model, selected_models_root)


_active_settings: Settings | None = None


def set_active_settings(settings: Settings | None) -> None:
    """Set the process-local settings used by graph nodes during one run."""
    global _active_settings
    _active_settings = settings


def active_settings() -> Settings:
    return _active_settings or load_settings()


def validate_settings(settings: Settings, check_hashes: bool = False) -> list[str]:
    """Return user-actionable validation errors without loading model weights."""
    errors: list[str] = []
    for directory in (settings.runtime_dir, settings.output_dir, settings.trace_dir):
        directory.mkdir(parents=True, exist_ok=True)
    if settings.data_root is not None and not settings.data_root.is_dir():
        errors.append(f"Data root does not exist: {settings.data_root}")
    require_local_models = settings.runtime.get("require_local_models", True)
    try:
        spec = settings.model_spec
        model_path = settings.model_path()
        if require_local_models and not model_path.is_dir():
            errors.append(f"Model directory does not exist: {model_path}")
        if require_local_models and spec.get("format") == "peft_adapter":
            base_path = settings.model_base_path()
            if base_path is None or not base_path.is_dir():
                errors.append("The configured adapter's base model directory does not exist")
            adapter_config = model_path / "adapter_config.json"
            if not adapter_config.is_file():
                errors.append(f"Missing adapter metadata: {adapter_config}")
        elif require_local_models and not (model_path / "config.json").is_file():
            errors.append(f"Missing model config: {model_path / 'config.json'}")
    except ConfigurationError as exc:
        errors.append(str(exc))
    if check_hashes:
        manifest = settings.repo_root / "models" / "manifest.json"
        if not manifest.is_file():
            errors.append(f"Missing model manifest: {manifest}")
    return errors


def configured_provider_name(settings: Settings) -> str:
    return os.getenv("HIRS_PERCEPTION_PROVIDER", settings.providers.get("perception", {}).get("provider", "disabled"))
