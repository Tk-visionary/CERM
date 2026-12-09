"""Build a deterministic, inference-only Python zip for portable v1.

Use PYTHONPATH=runtime.zip with NumPy, SciPy, pandas and threadpoolctl
installed. It intentionally has no fitting or legacy entry points.
"""
import argparse
from pathlib import Path
import tempfile
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED


ROOT=Path(__file__).resolve().parents[1]
FILES=(
    "_version.py","_show_versions.py","portable_model.py",
    "_internal/__init__.py","_internal/structured/__init__.py",
    "_internal/structured/input_adapter.py",
    "_internal/structured/known_predictor.py",
    "_internal/structured/weights.py","_internal/structured/losses.py",
    "_internal/structured/residual_distribution.py",
    "_internal/structured/vector_distribution.py",
    "_portable/__init__.py","_portable/codec.py","_portable/runtime.py",
    "_portable/primitives.py","_portable/distribution.py","_portable/validation.py",
    "_portable/multiclass_mix.py",
)
INIT='''"""CERM inference-only runtime for portable model format v1."""
from ._version import __version__
from ._show_versions import show_versions
from .portable_model import load_portable

__all__ = ["__version__", "show_versions", "load_portable"]
'''
REQUIREMENTS="numpy>=1.24,<3\nscipy>=1.10,<2\npandas>=2.0,<4\nthreadpoolctl>=3.1,<4\n"
GUIDE="""CERM portable inference runtime v1
Requires Python 3.10+ and installed dependencies in requirements.txt.
Use this archive on PYTHONPATH in a separate inference environment:
    from cerm import load_portable
    model = load_portable("model.cerm")
    prediction = model.predict(X)
No training implementation or native training kernels are bundled.
Do not combine this archive with a different installed CERM version in
the same Python process. See CERM's API reference for metadata, calibration,
privacy and portable-format limitations. Load only trusted model files.
"""


def build(path):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    records={"cerm/"+name:(ROOT/"src"/"cerm"/name).read_bytes() for name in FILES}
    records.update({"cerm/__init__.py":INIT.encode(),
                    "requirements.txt":REQUIREMENTS.encode(),
                    "README.txt":GUIDE.encode()})
    for name in ("LICENSE","THIRD_PARTY_NOTICES.md","PROVENANCE.md","SECURITY.md",
                 "LICENSES/LIBLINEAR-BSD-3-Clause.txt","LICENSES/SCIKIT-LEARN-BSD-3-Clause.txt"):
        records[name]=(ROOT/name).read_bytes()
    tmp=None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent,prefix="."+path.name+".",delete=False) as f:
            tmp=Path(f.name)
        with ZipFile(tmp,"w",compression=ZIP_DEFLATED,compresslevel=9) as z:
            for name,data in sorted(records.items()):
                info=ZipInfo(name,date_time=(1980,1,1,0,0,0))
                info.compress_type=ZIP_DEFLATED
                info.external_attr=0o644<<16
                z.writestr(info,data,compresslevel=9)
        tmp.replace(path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    return path


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    print(build(parser.parse_args().output))
