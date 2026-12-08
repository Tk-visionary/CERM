"""Check that public estimator signatures, documentation, aliases, and release metadata agree."""

from __future__ import annotations

import inspect
from pathlib import Path
import re
import sys

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - CI runs this check on modern Python
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cerm import (  # noqa: E402
    CERMClassifier, CERMRegressor, CERMStructuredRegressor, CERMAdaptiveClassifier,
)
from cerm._version import __version__  # noqa: E402
from check_api_contract import check as check_api_contract  # noqa: E402


ESTIMATORS = {
    "CERMClassifier": CERMClassifier,
    "CERMRegressor": CERMRegressor,
}
COMPATIBILITY = [(CERMStructuredRegressor,CERMRegressor),
                 (CERMAdaptiveClassifier,CERMClassifier)]

REQUIRED_PROJECT_URLS = {"Homepage", "Documentation", "Repository", "Issues", "Changelog"}


def fail(message: str) -> None:
    raise SystemExit(f"public API check failed: {message}")


def constructor_parameters(estimator) -> set[str]:
    return {
        name
        for name, parameter in inspect.signature(estimator.__init__).parameters.items()
        if name != "self"
        and parameter.kind
        not in {inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD}
    }


def inventory_parameters(text: str, estimator_name: str) -> set[str]:
    pattern = re.compile(
        rf"<!-- CERM-PARAMETERS:{re.escape(estimator_name)}:START -->(.*?)"
        rf"<!-- CERM-PARAMETERS:{re.escape(estimator_name)}:END -->",
        re.DOTALL,
    )
    match = pattern.search(text)
    if match is None:
        fail(f"parameter inventory block missing for {estimator_name}")
    return set(re.findall(r"`([A-Za-z][A-Za-z0-9_]*)`", match.group(1)))


def check_parameter_inventory() -> None:
    text = (ROOT / "docs" / "api_reference.md").read_text(encoding="utf-8")
    for name, estimator in ESTIMATORS.items():
        actual = constructor_parameters(estimator)
        documented = inventory_parameters(text, name)
        missing = sorted(actual - documented)
        stale = sorted(documented - actual)
        if missing or stale:
            fail(f"{name} inventory mismatch; missing={missing}, stale={stale}")

    for alias, primary in COMPATIBILITY:
        if constructor_parameters(alias) != constructor_parameters(primary):
            fail(f"Structured compatibility signature differs: {alias.__name__}")


def check_release_metadata() -> None:
    with (ROOT / "pyproject.toml").open("rb") as handle:
        pyproject = tomllib.load(handle)
    urls = pyproject.get("project", {}).get("urls", {})
    missing_urls = sorted(REQUIRED_PROJECT_URLS - set(urls))
    if missing_urls:
        fail(f"pyproject.toml [project.urls] missing {missing_urls}")
    if not all(str(value).startswith("https://") for value in urls.values()):
        fail("all [project.urls] values must be HTTPS URLs")

    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    if re.search(rf"(?m)^#+\s+{re.escape(__version__)}\s*$", changelog) is None:
        fail(f"CHANGELOG.md has no heading for current version {__version__}")

    citation = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    for field in ("repository-code", "url"):
        if re.search(rf"(?m)^{re.escape(field)}\s*:", citation) is None:
            fail(f"CITATION.cff is missing {field}")


def main() -> None:
    check_parameter_inventory()
    check_api_contract()
    check_release_metadata()
    print(
        "public API checks passed: "
        f"{len(ESTIMATORS)} estimator signatures, {len(COMPATIBILITY)} structured aliases, release metadata"
    )


if __name__ == "__main__":
    main()
