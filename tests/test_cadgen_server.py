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


def test_chat_right_corner_hole_and_delete_any_feature(client):
    # Right corner hole should land in positive (+x, +y) quadrant, NOT center (0, 0)
    res_hole = client.post("/api/chat", json={
        "part_id": "plate",
        "message": "cut 8 mm hole in right corner",
        "bounds": [-50, -30, -5, 50, 30, 5],
        "axis_index": 2,
        "view_context": {"camRight": [1, 0, 0], "camUp": [0, 1, 0], "camForward": [0, 0, -1]},
    })
    assert res_hole.status_code == 200
    d_hole = res_hole.get_json()
    assert d_hole["ok"] is True
    op_h = d_hole["operations"][0]
    assert op_h["op"] == "add_hole"
    assert op_h["u"] > 20.0 and op_h["v"] > 8.0

    # Any selected feature (boss, step_face, planar_face) should be deletable
    res_del = client.post("/api/chat", json={
        "part_id": "ring-sample",
        "message": "delete selected feature",
        "selected_feature": {"id": "seg_3", "name": "Step / Shoulder 1", "kind": "step_face"},
        "features": [{"id": "seg_3", "name": "Step / Shoulder 1", "kind": "step_face"}],
    })
    assert res_del.status_code == 200
    d_del = res_del.get_json()
    assert d_del["ok"] is True
    assert d_del["operations"][0]["op"] == "remove_feature"
    assert d_del["operations"][0]["segId"] == "seg_3"


def test_build_endpoint_cors_and_stl_base64_reconstruct(client, monkeypatch):
    import base64
    import trimesh

    # CORS headers + Private Network preflight for Vercel -> localhost bridge
    pre = client.open("/api/build/status", method="OPTIONS", headers={"Access-Control-Request-Private-Network": "true"})
    assert pre.status_code in (200, 204)
    assert pre.headers.get("Access-Control-Allow-Origin") == "*"
    assert pre.headers.get("Access-Control-Allow-Private-Network") == "true"

    # Box 80x50x10 with an off-center 8mm corner hole at (28, 15)
    box = trimesh.creation.box(extents=[80.0, 50.0, 10.0])
    cyl = trimesh.creation.cylinder(radius=4.0, height=14.0, sections=32)
    cyl.apply_translation([28.0, 15.0, 0.0])
    try:
        plate_with_hole = box.difference(cyl)
        if plate_with_hole is None or not getattr(plate_with_hole, "faces", None) or len(plate_with_hole.faces) == 0:
            plate_with_hole = box
    except Exception:
        plate_with_hole = box
    stl_b64 = base64.b64encode(plate_with_hole.export(file_type="stl")).decode("ascii")

    captured = {}

    def _fake_build(tree, time_budget_s=240.0, save_path=None):
        captured["tree"] = tree
        return {
            "ok": True,
            "built": sum(len(g.features) for g in tree.groups),
            "failed": 0,
            "features": [],
            "volume_mm3": float(plate_with_hole.volume),
            "document": "EditedPart.ipt",
            "parameters_count": 6,
            "material": "Aluminum 6061",
        }

    from cadgen.core import inventor_desktop
    monkeypatch.setattr(inventor_desktop, "build_tree_on_desktop", _fake_build)

    res = client.post("/api/build/test_edited_plate", json={
        "mesh_edited": True,
        "stl_base64": stl_b64,
        "edit_ops": [{"op": "add_hole", "cx": 28.0, "cy": 15.0, "diameter": 8.0, "through": True}],
    })
    assert res.status_code == 200
    body = res.get_json()
    assert body["ok"] is True
    assert body["built"] >= 1
    assert body["tree"] is not None
    assert "vba" in body and len(body["vba"]) > 50
    all_holes = [f for g in captured["tree"].groups for f in g.features if getattr(f, "kind", "") == "hole"]
    assert any(abs(h.cx - 28.0) < 1.5 and abs(h.cy - 15.0) < 1.5 for h in all_holes)
