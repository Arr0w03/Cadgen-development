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


def test_web_assets_and_wasm_mime(client):
    for path in ("/app", "/cad-engine.js", "/cad-editor.js", "/assets/ring-sample.stl", "/assets/cylinder-example.stl"):
        res = client.get(path)
        assert res.status_code == 200, f"failed to fetch {path}"
    wasm_res = client.get("/vendor/manifold/manifold.wasm")
    assert wasm_res.status_code == 200
    assert "wasm" in (wasm_res.mimetype or "")


def test_chat_edit_endpoint(client):
    res = client.post("/api/chat", json={
        "part_id": "ring-sample",
        "message": "set inner diameter to 12 mm",
        "selected_feature": {"id": "seg_0", "name": "Inner Layer", "kind": "inner_layer"},
        "features": [{"id": "seg_0", "name": "Inner Layer", "kind": "inner_layer"}],
    })
    assert res.status_code == 200
    data = res.get_json()
    assert data["ok"] is True
    assert data["operations"][0]["op"] == "resize_cylinder"
    assert data["operations"][0]["value"] == 12.0
