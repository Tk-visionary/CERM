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
additional platforms. The core job also exercises forced Python fallback. Release builds
produce one pure Python wheel, one sdist and an inference-only ZIP;
publication of wheel/sdist requires the appropriate tag.
The numerical reference constraints do not restrict public package
dependency resolution.

Keep floating-point cross-implementation comparisons within justified
strict tolerances (use justified, test-specific tolerances). Exact discrete labels, integer states and same-kernel
reproducibility retain exact assertions. Numerical tolerance is not
a license to skip objective/gradient or accuracy tests.

Intentional API changes require updating the generated contract using
scripts/check_api_contract.py --write. All Python documentation fences
are executed in isolated test scopes. See [current guarantees](guarantees.md)
for the mathematical scope and executable witnesses. Current loss/solver numerical
tests are under tests/test_structured*.py. Keep large research datasets
and generated artifacts out of the package. Preserve license and
third-party notices and original provenance records.


The reference Linux CI explicitly verifies C++17 kernel compilation
and runs native/reference numerical oracles. The latest-dependency
job also enables CERM_FUSED_CPP=1 for the full suite; unavailable
native compilers on other platforms retain fallback behavior.
