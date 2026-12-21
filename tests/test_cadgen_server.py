"""
test_cadgen_server.py
====================================================================
Tests for CADGEN Server API endpoints.
"""

import pytest
from cadgen.server import app


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client


def test_health_endpoint(client):
    res = client.get("/api/health")
    assert res.status_code == 200
    data = res.get_json()
    assert data.get("ok") is True


def test_parts_endpoint(client):
    res = client.get("/api/parts")
    assert res.status_code == 200
    data = res.get_json()
    assert "parts" in data
    assert isinstance(data["parts"], list)
