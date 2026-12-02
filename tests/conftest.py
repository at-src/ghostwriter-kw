"""Shared test setup: Hypothesis profiles, the gpu marker and a network guard.

- Hypothesis profiles: ``fast`` (3 examples, no deadline) is loaded by default; ``full``
  (100 examples) is loaded when ``GHOSTWRITER_FULL_TESTS=1``. Property tests set no
  ``max_examples`` of their own, so the profile decides.
- Tests marked ``gpu`` are skipped unless a CUDA GPU is present.
- No test may open a network connection to any host other than 127.0.0.1.
"""
from __future__ import annotations

import os
import socket

import pytest
from hypothesis import HealthCheck, settings

FULL_TESTS = os.environ.get("GHOSTWRITER_FULL_TESTS") == "1"

settings.register_profile("fast", max_examples=3, deadline=None,
                          suppress_health_check=[HealthCheck.too_slow])
settings.register_profile("full", max_examples=100, deadline=None,
                          suppress_health_check=[HealthCheck.too_slow])
settings.load_profile("full" if FULL_TESTS else "fast")


def _cuda_available() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return torch.cuda.is_available()


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if _cuda_available():
        return
    skip = pytest.mark.skip(reason="needs a CUDA GPU")
    for item in items:
        if item.get_closest_marker("gpu") is not None:
            item.add_marker(skip)


_real_connect = socket.socket.connect


def _guarded_connect(self, address):
    host = address[0] if isinstance(address, tuple) else address
    if host not in ("127.0.0.1", "localhost", "::1") and not str(host).startswith("/"):
        raise RuntimeError(f"tests may not connect to {host!r}")
    return _real_connect(self, address)


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    monkeypatch.setattr(socket.socket, "connect", _guarded_connect)
