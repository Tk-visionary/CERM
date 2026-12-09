"""Validate CERM wheel metadata/RECORD and source-distribution contents."""

from __future__ import annotations

import base64
import csv
import hashlib
from io import StringIO
from pathlib import Path
import sys
import tarfile
import zipfile

from packaging.metadata import Metadata
from email.parser import Parser

EXPECTED_NAME = "CERM"
from check_package import read_version

EXPECTED_VERSION = read_version()
THIRD_PARTY_LICENSE_SUFFIXES = {
    "/THIRD_PARTY_NOTICES.md",
    "/LIBLINEAR-BSD-3-Clause.txt",
    "/SCIKIT-LEARN-BSD-3-Clause.txt",
}


def _require_suffixes(names: set[str], suffixes: set[str], kind: str) -> None:
    missing = [suffix for suffix in suffixes if not any(name.endswith(suffix) for name in names)]
    if missing:
        raise RuntimeError(f"{kind} is missing required files: {missing}")


ALLOWED_ROOT = {"__init__.py","_version.py","_show_versions.py",
                "structured.py","portable_model.py","_internal","_portable"}
KERNELS = {"hatmom.c","tree.c","native_local.c","split_moments.c","fused.cpp","curvature207.cpp","neighbors208.cpp","multiclass227.cpp"}


def check_source_payload(names):
    files = {name for name in names if name.startswith("cerm/")}
    for name in files:
        parts=name.split("/")
        if len(parts)<2 or parts[1] not in ALLOWED_ROOT:
            raise RuntimeError(f"unexpected engine file: {name}")
        if parts[1]=="_internal" and len(parts)>2 and parts[2] not in ("__init__.py","structured",""):
            raise RuntimeError(f"unexpected private engine file: {name}")
        if name.endswith((".so",".dll",".dylib",".pyd")):
            raise RuntimeError(f"unexpected packaged native binary/source: {name}")
    found={name.split("/")[-1] for name in files if name.endswith((".c",".cpp"))}
    if found!=KERNELS or not all("cerm/_internal/structured/"+k in files for k in KERNELS):
        raise RuntimeError("incorrect structured kernel payload")


def verify_wheel(path: Path) -> None:
    with zipfile.ZipFile(path) as archive:
        names = set(archive.namelist())
        metadata_names = [name for name in names if name.endswith(".dist-info/METADATA")]
        record_names = [name for name in names if name.endswith(".dist-info/RECORD")]
        check_source_payload(names)
        wheels=[n for n in names if n.endswith(".dist-info/WHEEL")]
        if len(wheels)!=1:
            raise RuntimeError("wheel must contain exactly one WHEEL record")
        wheel_meta=Parser().parsestr(archive.read(wheels[0]).decode("utf-8"))
        if wheel_meta["Root-Is-Purelib"]!="true" or wheel_meta.get_all("Tag")!=["py3-none-any"]:
            raise RuntimeError("expected one pure Python wheel with optional C source")
        if len(metadata_names) != 1 or len(record_names) != 1:
            raise RuntimeError("wheel must contain exactly one METADATA and RECORD")

        metadata = Metadata.from_email(archive.read(metadata_names[0]), validate=True)
        if metadata.name != EXPECTED_NAME or str(metadata.version) != EXPECTED_VERSION:
            raise RuntimeError(f"unexpected wheel identity: {metadata.name} {metadata.version}")
        if metadata.license_expression != "Apache-2.0":
            raise RuntimeError("unexpected license expression")
        if metadata.author != "Taishi Kawahara":
            raise RuntimeError("unexpected or missing author metadata")
        if any(name.startswith("tests/") for name in names):
            raise RuntimeError("tests must not be installed in the wheel")
        if any(name.startswith("cerm/_vendor/") for name in names):
            raise RuntimeError("historical cerm._vendor package must not be installed")
        if "cerm/_internal/__init__.py" not in names:
            raise RuntimeError("wheel is missing cerm._internal")
        for filename in ("cerm/portable_model.py","cerm/_portable/runtime.py",
                         "cerm/_portable/codec.py","cerm/_portable/validation.py","cerm/_portable/multiclass_mix.py"):
            if filename not in names:
                raise RuntimeError(f"wheel is missing portable inference: {filename}")
        _require_suffixes(names, THIRD_PARTY_LICENSE_SUFFIXES, "wheel")

        rows = csv.reader(StringIO(archive.read(record_names[0]).decode("utf-8")))
        for filename, digest, size in rows:
            if filename == record_names[0]:
                continue
            payload = archive.read(filename)
            if size and int(size) != len(payload):
                raise RuntimeError(f"RECORD size mismatch for {filename}")
            if digest:
                algorithm, encoded = digest.split("=", 1)
                if algorithm != "sha256":
                    raise RuntimeError(f"unsupported RECORD algorithm: {algorithm}")
                actual = base64.urlsafe_b64encode(hashlib.sha256(payload).digest()).rstrip(b"=").decode()
                if actual != encoded:
                    raise RuntimeError(f"RECORD hash mismatch for {filename}")
    print(f"wheel verified: {path.name}")


def verify_sdist(path: Path) -> None:
    required_suffixes = {
        "/pyproject.toml",
        "/README.md",
        "/CHANGELOG.md",
        "/LICENSE",
        "/THIRD_PARTY_NOTICES.md",
        "/LICENSES/LIBLINEAR-BSD-3-Clause.txt",
        "/LICENSES/SCIKIT-LEARN-BSD-3-Clause.txt",
        "/SECURITY.md",
        "/AI_ASSISTANCE.md",
        "/PROVENANCE.md",
        "/CITATION.cff",
        "/docs/benchmarking.md",
        "/docs/installation.md",
        "/examples/quickstart.py",
        "/src/cerm/__init__.py",
        "/src/cerm/_version.py",
        "/src/cerm/portable_model.py",
        "/src/cerm/_portable/runtime.py",
        "/src/cerm/_portable/multiclass_mix.py",
        "/src/cerm/structured.py",
        "/scripts/build_portable_runtime.py",
    }
    forbidden_fragments = (
        "/artifacts/",
        "/evidence/",
        "/reports/",
        "/provenance/",
        "/patches/",
        "/benchmarks/",
        "/undr/",
        "/docs/research/",
        "/.github/",
        "/tests/",
    )
    with tarfile.open(path, "r:gz") as archive:
        names = set(archive.getnames())
        _require_suffixes(names, required_suffixes, "sdist")
        check_source_payload({name.split("/src/",1)[1] for name in names if "/src/cerm/" in name})
        metadata_files = [name for name in names if name.count("/") == 1 and name.endswith("/PKG-INFO")]
        if len(metadata_files) != 1:
            raise RuntimeError("sdist must contain one top-level PKG-INFO")
        metadata_file = archive.extractfile(metadata_files[0])
        if metadata_file is None:
            raise RuntimeError("sdist metadata is not readable")
        metadata = Metadata.from_email(metadata_file.read(), validate=True)
        if metadata.name != EXPECTED_NAME or str(metadata.version) != EXPECTED_VERSION:
            raise RuntimeError(f"unexpected sdist identity: {metadata.name} {metadata.version}")
        if any("/__pycache__/" in name or name.endswith(".pyc") for name in names):
            raise RuntimeError("sdist contains generated Python cache files")
        leaked = [name for name in names if any(fragment in f"/{name}" for fragment in forbidden_fragments)]
        if leaked:
            raise RuntimeError(f"sdist contains repository-only files: {leaked[0]}")
    print(f"sdist verified: {path.name}")


def main(arguments: list[str]) -> None:
    if not arguments:
        raise SystemExit("usage: verify_distributions.py DIST [DIST ...]")
    for raw in arguments:
        path = Path(raw)
        if path.suffix == ".whl":
            verify_wheel(path)
        elif path.name.endswith(".tar.gz"):
            verify_sdist(path)
        else:
            raise RuntimeError(f"unsupported distribution type: {path}")


if __name__ == "__main__":
    main(sys.argv[1:])
