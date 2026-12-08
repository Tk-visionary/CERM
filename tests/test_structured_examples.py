"""Run all shipped examples against the only remaining public engine."""
import os
from pathlib import Path
import subprocess
import sys

import pytest


ROOT=Path(__file__).resolve().parents[1]
EXAMPLES=sorted((ROOT/"examples").glob("*.py"))


@pytest.mark.parametrize("example",EXAMPLES,ids=lambda p:p.name)
def test_shipped_example(example,tmp_path):
    # Explicit source checkout path keeps the test independent of a
    # previously installed version, and uses a clean working directory.
    env=dict(os.environ,PYTHONPATH=str(ROOT/"src"),PYTHONDONTWRITEBYTECODE="1",
             OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",
             NUMEXPR_NUM_THREADS="1")
    subprocess.run([sys.executable,str(example)],cwd=tmp_path,env=env,check=True,
                   capture_output=True,timeout=90)
