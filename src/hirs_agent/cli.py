"""Command-line interface for inference, tool serving, and installation checks."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Iterable

from hirs_agent.mcp.registry import category_names, module_for_category
from hirs_agent.settings import ConfigurationError, load_settings, validate_settings
from hirs_agent.workflow.graph import run_query


def _settings_from_args(args):
    return load_settings(
        args.config_dir,
        getattr(args, "data_root", None),
        getattr(args, "model", None),
        getattr(args, "models_root", None),
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _verify_manifest(settings) -> list[str]:
    manifest_path = settings.repo_root / "models" / "manifest.json"
    if not manifest_path.is_file():
        return [f"Missing model manifest: {manifest_path}"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    errors = []
    for entry in manifest.get("files", []):
        relative_path = Path(entry["path"])
        if settings.models_root is not None and relative_path.parts[0] == "models":
            path = settings.models_root / Path(*relative_path.parts[1:])
        else:
            path = settings.repo_root / relative_path
        if not path.is_file():
            errors.append(f"Missing manifest file: {entry['path']}")
        elif _sha256(path) != entry["sha256"]:
            errors.append(f"SHA-256 mismatch: {entry['path']}")
    return errors


async def _run(args) -> int:
    settings = _settings_from_args(args)
    errors = validate_settings(settings)
    if errors:
        for error in errors:
            print(f"ERROR: {error}", file=sys.stderr)
        return 2
    question = Path(args.file).read_text(encoding="utf-8") if args.file else args.question
    result = await run_query(question, settings)
    print(result.get("final") or "No final answer generated")
    print(f"Trace: {result['trace_path']}", file=sys.stderr)
    return 0


def _serve(args) -> int:
    settings = _settings_from_args(args)
    module = module_for_category(settings, args.category)
    command = [sys.executable, "-m", module, "--temp-dir", str(settings.output_dir)]
    environment = {**os.environ, "PYTHONPATH": str(settings.repo_root / "src"), "HIRS_CONFIG_DIR": str(settings.config_dir)}
    return subprocess.call(command, env=environment)


def _serve_all(args) -> int:
    settings = _settings_from_args(args)
    environment = {**os.environ, "PYTHONPATH": str(settings.repo_root / "src"), "HIRS_CONFIG_DIR": str(settings.config_dir)}
    processes = [
        subprocess.Popen(
            [sys.executable, "-m", module_for_category(settings, category), "--temp-dir", str(settings.output_dir)],
            env=environment,
        )
        for category in category_names(settings)
    ]
    try:
        return max(process.wait() for process in processes)
    except KeyboardInterrupt:
        return 130
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()


def _validate(args) -> int:
    settings = _settings_from_args(args)
    errors = validate_settings(settings, check_hashes=args.verify_models)
    if args.verify_models:
        errors.extend(_verify_manifest(settings))
    if errors:
        for error in errors:
            print(f"ERROR: {error}")
        return 2
    print("Validation passed")
    return 0


def _add_common_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config-dir", help="Directory containing the four YAML config files")
    parser.add_argument("--data-root", help="External directory containing user data")
    parser.add_argument("--model", help="Model key from configs/models.yaml")
    parser.add_argument("--models-root", help="External directory containing the models/ children")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="hirs-agent")
    subparsers = parser.add_subparsers(dest="command", required=True)
    run = subparsers.add_parser("run", help="Run one remote-sensing question")
    source = run.add_mutually_exclusive_group(required=True)
    source.add_argument("--question")
    source.add_argument("--file", help="UTF-8 text file containing the question")
    _add_common_options(run)
    run.set_defaults(handler=lambda args: asyncio.run(_run(args)))

    tools = subparsers.add_parser("tools", help="Start local MCP tool servers")
    tool_subparsers = tools.add_subparsers(dest="tools_command", required=True)
    serve = tool_subparsers.add_parser("serve", help="Serve one tool category over stdio")
    serve.add_argument("category", help="SPA, PRA, or SAA")
    _add_common_options(serve)
    serve.set_defaults(handler=_serve)
    serve_all = tool_subparsers.add_parser("serve-all", help="Serve all categories until interrupted")
    _add_common_options(serve_all)
    serve_all.set_defaults(handler=_serve_all)

    validate = subparsers.add_parser("validate", help="Validate configuration and model layout")
    _add_common_options(validate)
    validate.add_argument("--verify-models", action="store_true", help="Hash all files registered in models/manifest.json")
    validate.set_defaults(handler=_validate)
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.handler(args)
    except ConfigurationError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
