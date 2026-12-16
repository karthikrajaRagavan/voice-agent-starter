from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from server.app import create_app
from server.config import Settings


@pytest.fixture
def client() -> TestClient:
    """The app with its defaults: fake speech-to-text and the rule agent. No network."""
    return TestClient(create_app(Settings()))
