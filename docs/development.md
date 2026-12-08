# Development and CI

Install development requirements and run:

```bash
python -m pip install -c requirements/ci-reference.txt -e ".[test,docs]" "ruff>=0.5,<1"
python -m ruff check src tests scripts examples
python -m pytest --cov=cerm --cov-report=term-missing
python scripts/check_public_api.py
python scripts/check_documentation.py
python -m mkdocs build --strict
```

CI separates the pinned Python 3.12 numerical reference environment
from the latest allowed dependencies. Both run for pull requests,
including stacked PRs; core also runs on main pushes. Weekly/manual
full checks exercise representative lower-end dependencies and
additional platforms. Distribution and prebuilt checks are
release/manual workflows; publication requires the appropriate tag.
The numerical reference constraints do not restrict public package
dependency resolution.

Keep floating-point cross-implementation comparisons within justified
strict tolerances (for the historical LIBLINEAR comparison, rtol 1e-10
and atol 1e-12). Exact discrete labels, integer states and same-kernel
reproducibility retain exact assertions. Numerical tolerance is not
a license to skip objective/gradient or accuracy tests.

Intentional API changes require updating the generated contract using
scripts/check_api_contract.py --write. All Python documentation fences
are executed in isolated test scopes. See [legacy guarantees](guarantees.md)
for historical evidence still tested. Current loss/solver numerical
tests are under tests/test_structured*.py. Keep large research datasets
and generated artifacts out of the package. Preserve license and
third-party notices and original provenance records.
