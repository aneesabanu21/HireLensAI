"""Shared pytest fixtures."""

import os

import pytest


@pytest.fixture(autouse=True)
def _isolate_hirelens_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove HIRELENS_* variables so a developer's real .env never affects tests."""
    for name in list(os.environ):
        if name.startswith("HIRELENS_"):
            monkeypatch.delenv(name, raising=False)