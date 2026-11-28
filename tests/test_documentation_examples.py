"""Execute the complete introductory examples as documented, without network."""
from pathlib import Path
import re

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from cerm import CERMClassifier, CERMParameterError, CERMRegressor, get_tunable_params

ROOT = Path(__file__).resolve().parents[1]
PYTHON_BLOCK = re.compile(r"^\x60{3}python\s*\n(.*?)^\x60{3}[ \t]*$", re.M | re.S)


@pytest.mark.parametrize("document", ["README.md", "docs/getting_started.md"])
def test_introductory_python_examples(document, tmp_path, monkeypatch):
    source = (ROOT / document).read_text(encoding="utf-8")
    blocks = PYTHON_BLOCK.findall(source)
    assert blocks, f"no examples found in {document}"
    monkeypatch.chdir(tmp_path)
    scope = {}
    with threadpool_limits(limits=1):
        for index, block in enumerate(blocks, 1):
            exec(compile(block, f"{document}:python-block-{index}", "exec"), scope)
    assert (tmp_path / "cerm_model.joblib").is_file()
    assert (tmp_path / "cerm_export" / "manifest.json").is_file()
    assert isinstance(scope["model"], CERMClassifier)
    if document.endswith("getting_started.md"):
        assert isinstance(scope["regressor"], CERMRegressor)
        assert np.isfinite(scope["prediction"]).all()
        assert scope["prediction"].shape == scope["y_reg_test"].shape


def test_documented_alias_resolution_and_failure():
    # The direct historical default is treated as unspecified.
    assert CERMClassifier(state_detail="coarse", max_bins=16).max_bins == 4
    conflict = CERMClassifier(state_detail="coarse", max_bins=8)
    with pytest.raises(CERMParameterError, match="conflicts"):
        get_tunable_params(conflict)
    X = np.arange(80., dtype=float).reshape(40, 2)
    with pytest.raises(ValueError, match="conflicts"):
        conflict.fit(X, np.arange(40) % 2)
