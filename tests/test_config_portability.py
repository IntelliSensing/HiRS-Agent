from pathlib import Path

from hirs_agent.settings import load_settings, validate_settings


def test_default_config_uses_repository_relative_paths():
    settings = load_settings()
    assert settings.model_path().is_relative_to(settings.repo_root)
    assert settings.output_dir.is_relative_to(settings.repo_root)
    assert not validate_settings(settings)


def test_adapter_has_registered_base_model():
    settings = load_settings(model_key="custom_adapter")
    assert settings.model_base_path() == settings.repo_root / "models/my-base-model"
    if settings.runtime.get("require_local_models", True):
        assert (settings.model_path() / "adapter_config.json").is_file()


def test_external_models_root_replaces_repository_models_directory(tmp_path):
    settings = load_settings(models_root=tmp_path)
    assert settings.model_path() == tmp_path / "my-model"


def test_release_sources_have_no_legacy_machine_or_service_reference():
    root = Path(__file__).resolve().parents[1]
    forbidden = ("/home" + "/mby/", "model_" + "results.csv")
    legacy_service = "Earth" + "-Agent"
    runtime_paths = (root / "src", root / "configs")
    release_paths = [root / "src", root / "configs", root / "docs", root / "examples", root / "README.md"]
    for release_path in release_paths:
        files = [release_path] if release_path.is_file() else release_path.rglob("*")
        for path in files:
            if path.is_file() and path.suffix in {".py", ".yaml", ".md", ".json"}:
                text = path.read_text(encoding="utf-8", errors="ignore")
                assert not any(value in text for value in forbidden), path
                if release_path in runtime_paths:
                    assert legacy_service not in text, path
