"""Check that intentional API drift cannot silently pass the documentation gate."""
from pathlib import Path
import runpy

import pytest

from cerm import CERMClassifier

ROOT = Path(__file__).resolve().parents[1]


def _checker():
    return runpy.run_path(str(ROOT / "scripts" / "check_api_contract.py"))


def test_public_inventory_matches_live_signatures():
    assert _checker()["check"]() > 0


def test_new_method_requires_description(monkeypatch):
    monkeypatch.setattr(CERMClassifier, "new_public_method", lambda self: None, raising=False)
    with pytest.raises(ValueError, match="missing description"):
        _checker()["render"]()


def test_changed_signature_requires_inventory_update(monkeypatch):
    monkeypatch.setattr(CERMClassifier, "predict", lambda self, X, new_option=False: None)
    with pytest.raises(ValueError, match="differs"):
        _checker()["check"]()
