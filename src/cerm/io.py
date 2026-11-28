from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def _contained_path(base: Path, name: str) -> Path:
    """Resolve an artifact without allowing absolute paths or directory escapes."""
    if not isinstance(name, str) or not name:
        raise ValueError("artifact path must be a non-empty relative string")
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("artifact path escapes export directory")
    root = base.resolve()
    candidate = root / relative
    path = candidate.resolve()
    if not path.is_relative_to(root):
        raise ValueError("artifact path escapes export directory")
    if any((root / Path(*relative.parts[:i])).is_symlink() for i in range(1, len(relative.parts) + 1)):
        raise ValueError("artifact symlinks are not supported")
    return path


def _verify_record(base: Path, record: dict[str, Any]) -> Path:
    if not isinstance(record, dict) or not {"file", "bytes", "sha256"} <= record.keys():
        raise ValueError("artifact record requires file, bytes and sha256")
    artifact = _contained_path(base, record["file"])
    size = record["bytes"]
    digest = record["sha256"]
    if type(size) is not int or size < 0:
        raise ValueError("artifact byte count must be a non-negative integer")
    if not isinstance(digest, str) or len(digest) != 64 or any(
        char not in "0123456789abcdef" for char in digest
    ):
        raise ValueError("invalid artifact SHA-256")
    if not artifact.is_file():
        raise FileNotFoundError(f"referenced artifact not found: {artifact}")
    if artifact.stat().st_size != size:
        raise ValueError(f"byte-count mismatch for {artifact.name}")
    hasher = hashlib.sha256()
    with artifact.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    if hasher.hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch for {artifact.name}")
    return artifact


def _verify_model_adapter_sections(manifest_path: Path, manifest: dict[str, Any]) -> None:
    base = manifest_path.parent
    model = manifest.get("model")
    if not isinstance(model, dict):
        raise ValueError("invalid model section")
    for record in model.values():
        _verify_record(base, record)
    adapter = manifest.get("adapter")
    if adapter is None:
        return
    if not isinstance(adapter, dict):
        raise ValueError("invalid adapter section")
    if adapter.get("source") == "bundle-shared-adapter":
        return
    if "file" in adapter:
        _verify_record(base, adapter)
        return
    artifact_records = {
        key: record
        for key, record in adapter.items()
        if isinstance(record, dict) and "file" in record
    }
    if not artifact_records:
        raise ValueError("adapter section does not contain artifact records")
    for record in artifact_records.values():
        _verify_record(base, record)


def verify_export(path: str | Path) -> dict[str, Any]:
    """Verify binary, regression, and multi-output CERM export manifests.

    Bundle manifests are traversed recursively, so one call validates every
    referenced binary/constant head and the head-manifest hashes recorded by the
    task-neutral bundle.
    """

    return _verify_export(Path(path), frozenset())


def _verify_export(path: Path, ancestors: frozenset[Path]) -> dict[str, Any]:
    manifest_path = path / "manifest.json" if path.is_dir() else path
    if manifest_path.is_symlink():
        raise ValueError("manifest symlinks are not supported")
    manifest_path = manifest_path.resolve()
    if manifest_path in ancestors or len(ancestors) >= 32:
        raise ValueError("cyclic or excessively nested export manifest")
    ancestors = ancestors | {manifest_path}
    if not manifest_path.is_file():
        raise FileNotFoundError(f"CERM manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("manifest must be an object")
    format_name = manifest.get("format")
    symbols = {
        "cerm-compiled-program-v1": {"cerm_predict", "cerm_graph_predict"},
        "cerm-compiled-program-v2": {"cerm_predict", "cerm_graph_predict"},
        "cerm-compiled-regression-v1": {"cerm_regression_predict"},
        "cerm-compiled-regression-v2": {"cerm_regression_predict"},
        "cerm-compiled-shared-program-v1": {"cerm_shared_predict"},
    }
    if format_name in symbols and "symbol" in manifest:
        symbol = manifest["symbol"]
        if not isinstance(symbol, str) or symbol not in symbols[format_name]:
            raise ValueError("unsupported native predictor symbol")

    if format_name in {
        "cerm-python-package-v2",
        "cerm-python-package-v3",
        "cerm-shared-program-v1",
        "cerm-shared-program-v2",
    }:
        _verify_model_adapter_sections(manifest_path, manifest)
        return manifest

    if format_name == "cerm-compiled-shared-program-v1":
        base = manifest_path.parent
        _verify_record(base, manifest["library"])
        _verify_record(base, manifest["runtime"])
        if manifest.get("source") is not None:
            _verify_record(base, manifest["source"])
        adapter = manifest.get("adapter")
        if adapter is not None:
            _verify_record(base, adapter["json"])
            _verify_record(base, adapter["npz"])
        return manifest

    if format_name in {"cerm-compiled-program-v1", "cerm-compiled-program-v2"}:
        base = manifest_path.parent
        _verify_record(base, manifest["library"])
        if manifest.get("source") is not None:
            _verify_record(base, manifest["source"])
        if format_name == "cerm-compiled-program-v1":
            _verify_record(base, manifest["state"])
        else:
            _verify_record(base, manifest["runtime"])
            adapter = manifest.get("adapter")
            if adapter is not None:
                if not isinstance(adapter, dict) or not adapter.get("portable", False):
                    raise ValueError("invalid compiled binary adapter section")
                _verify_record(base, adapter["json"])
                _verify_record(base, adapter["npz"])
        return manifest

    if format_name == "cerm-compiled-bundle-v2":
        base = manifest_path.parent
        shared = manifest.get("shared_adapter")
        if shared is not None:
            if not isinstance(shared, dict) or not shared.get("portable", False):
                raise ValueError("invalid compiled bundle shared adapter")
            _verify_record(base, shared["json"])
            _verify_record(base, shared["npz"])
        heads = manifest.get("heads")
        if not isinstance(heads, list):
            raise ValueError("invalid compiled bundle head list")
        for expected_index, head in enumerate(heads):
            if int(head.get("index", -1)) != expected_index:
                raise ValueError("compiled bundle head indices must be contiguous")
            child_manifest = _contained_path(
                _contained_path(base, head["directory"]), head["manifest"]
            )
            payload = child_manifest.read_bytes()
            if hashlib.sha256(payload).hexdigest() != head["manifest_sha256"]:
                raise ValueError(
                    f"compiled head manifest SHA-256 mismatch for head {expected_index}"
                )
            _verify_export(child_manifest, ancestors)
        return manifest

    if format_name in {"cerm-compiled-regression-v1", "cerm-compiled-regression-v2"}:
        base = manifest_path.parent
        _verify_record(base, manifest["library"])
        if manifest.get("source") is not None:
            _verify_record(base, manifest["source"])
        if format_name == "cerm-compiled-regression-v1":
            _verify_record(base, manifest["state"])
        else:
            _verify_record(base, manifest["runtime"])
            adapter = manifest.get("adapter")
            if adapter is not None:
                if not isinstance(adapter, dict) or not adapter.get("portable", False):
                    raise ValueError("invalid compiled regression adapter section")
                _verify_record(base, adapter["json"])
                _verify_record(base, adapter["npz"])
        return manifest

    if format_name == "cerm-constant-binary-v1":
        probability = float(manifest.get("probability"))
        if not 0.0 <= probability <= 1.0:
            raise ValueError("constant probability must be in [0, 1]")
        return manifest

    if format_name in {"cerm-program-bundle-v1", "cerm-program-bundle-v2"}:
        if format_name == "cerm-program-bundle-v2":
            shared = manifest.get("shared_adapter")
            if not isinstance(shared, dict):
                raise ValueError("bundle v2 requires a shared_adapter section")
            for record in shared.values():
                _verify_record(manifest_path.parent, record)
        heads = manifest.get("heads")
        if not isinstance(heads, list) or len(heads) != int(manifest.get("n_outputs", -1)):
            raise ValueError("invalid program bundle head list")
        for expected_index, head in enumerate(heads):
            if int(head.get("index", -1)) != expected_index:
                raise ValueError("program bundle head indices must be contiguous")
            child_manifest = _contained_path(
                _contained_path(manifest_path.parent, head["directory"]), head["manifest"]
            )
            payload = child_manifest.read_bytes()
            if hashlib.sha256(payload).hexdigest() != head["manifest_sha256"]:
                raise ValueError(f"head manifest SHA-256 mismatch for head {expected_index}")
            _verify_export(child_manifest, ancestors)
        return manifest

    raise ValueError(f"unsupported CERM export format: {format_name!r}")
