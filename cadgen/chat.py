"""
chat.py
====================================================================
Natural-language CAD edit interpreter for the browser workspace chat box.
Uses configured free-tier LLM providers (cadgen.llm) when available,
with a fast deterministic fallback parser so edits always succeed.
"""

from __future__ import annotations

import json
import re
from typing import Any

from . import llm


_SYSTEM_SCHEMA = """You are a CAD Geometry Assistant inside a 3D STL browser workspace.
Convert the user's natural-language request into JSON describing geometric operations
to apply to the currently selected STL feature/layer (or whole part).

Return STRICT JSON with this shape:
{
  "reply": "Short, accurate engineering summary of the change.",
  "operations": [
    ...one or more operation objects...
  ]
}

Supported operation objects:
1. {"op": "resize_cylinder", "segId": "<id or null>", "measure": "diameter"|"radius", "mode": "set"|"delta", "value": <number mm>}
2. {"op": "wall_thickness", "segId": "<id or null>", "mode": "set"|"delta", "value": <number mm>}
3. {"op": "extrude_face", "segId": "<id or null>", "delta": <signed mm>, "axisIndex": 0|1|2}
4. {"op": "set_height", "segId": "<id or null>", "height": <positive mm>, "axisIndex": 0|1|2}
5. {"op": "resize_axis", "segId": "<id or null>", "axis": 0|1|2, "mode": "set"|"delta", "value": <number mm>}
6. {"op": "set_bbox", "segId": "<id or null>", "x": <mm>, "y": <mm>, "z": <mm or null>}
7. {"op": "scale", "segId": "<id or null>", "factor": <positive number>}
8. {"op": "translate", "segId": "<id or null>", "dx": <mm>, "dy": <mm>, "dz": <mm>}
9. {"op": "offset_normal", "segId": "<id or null>", "offset": <signed mm>}
10. {"op": "add_hole", "diameter": <mm>, "u": <mm>, "v": <mm>, "segId": "<id or null>"}
11. {"op": "add_boss", "diameter": <mm>, "height": <mm>, "segId": "<id or null>"}
12. {"op": "cut_pocket", "width": <mm>, "depth2d": <mm>, "cutDepth": <mm>, "segId": "<id or null>"}
13. {"op": "remove_feature", "segId": "<id>"}

Rules:
- Units are ALWAYS millimeters.
- Prefer targeting selected_feature.id when the user says "this", "it", "selected", or edits a dimension that fits selected_feature.
- If the user refers explicitly to "inner layer" or "outer layer" or a specific hole/face, pick that matching segment id from features.
- Keep "reply" concise (1 sentence).
"""


def _fallback_parse(
    message: str,
    selected_feature: dict | None,
    features: list[dict],
    bounds: list | None = None,
    axis_index: int = 2,
    view_context: dict | None = None,
) -> dict[str, Any]:
    text = (message or "").strip()
    lower = text.lower()
    nums = [float(x) for x in re.findall(r"[-+]?\d*\.?\d+", lower)]
    seg_id = (selected_feature or {}).get("id")

    if not text:
        return {"ok": False, "error": "Message is required."}

    if re.search(r"\b(remove|delete|fill|plug|close|erase)\b", lower) and seg_id:
        return {
            "ok": True,
            "reply": f"Deleting {(selected_feature or {}).get('name', 'selected feature')}…",
            "operations": [{"op": "remove_feature", "segId": seg_id}],
            "provider": "deterministic",
        }

    if re.search(r"\b(cut|drill|add|punch|make|create)\b", lower) and re.search(r"\b(hole|bore)\b", lower):
        dia = nums[0] if nums else 8.0
        if re.search(r"\bradius\b", lower) and nums:
            dia = nums[0] * 2.0
        other = [k for k in (0, 1, 2) if k != axis_index]
        u_val, v_val = 0.0, 0.0
        b_lo, b_hi = None, None
        if bounds and len(bounds) == 2 and isinstance(bounds[0], (list, tuple)):
            b_lo, b_hi = bounds[0], bounds[1]
        elif bounds and len(bounds) == 6:
            b_lo, b_hi = bounds[:3], bounds[3:]
        if b_lo is not None and b_hi is not None:
            hu = max(1.0, 0.5 * (float(b_hi[other[0]]) - float(b_lo[other[0]])))
            hv = max(1.0, 0.5 * (float(b_hi[other[1]]) - float(b_lo[other[1]])))
            cu = 0.5 * (float(b_lo[other[0]]) + float(b_hi[other[0]]))
            cv = 0.5 * (float(b_lo[other[1]]) + float(b_hi[other[1]]))
            has_r = bool(re.search(r"\bright\b", lower))
            has_l = bool(re.search(r"\bleft\b", lower))
            has_t = bool(re.search(r"\b(top|upper|north)\b", lower))
            has_b = bool(re.search(r"\b(bottom|lower|south)\b", lower))
            has_c = bool(re.search(r"\bcorner\b", lower))
            if has_r or has_l or has_t or has_b or has_c:
                sx = 1.0 if has_r else (-1.0 if has_l else (1.0 if has_c else 0.0))
                sy = 1.0 if has_t else (-1.0 if has_b else (1.0 if has_c else 0.0))
                cam_r = (view_context or {}).get("camRight") or [1.0, 0.0, 0.0]
                cam_u = (view_context or {}).get("camUp") or [0.0, 1.0, 0.0]
                r_u, r_v = float(cam_r[other[0]]), float(cam_r[other[1]])
                if r_u * r_u + r_v * r_v < 0.08:
                    r_u, r_v = 1.0, 0.0
                else:
                    rn = (r_u * r_u + r_v * r_v) ** 0.5
                    r_u, r_v = r_u / rn, r_v / rn
                u_u, u_v = float(cam_u[other[0]]), float(cam_u[other[1]])
                dot = u_u * r_u + u_v * r_v
                u_u -= dot * r_u
                u_v -= dot * r_v
                if u_u * u_u + u_v * u_v < 0.08:
                    u_u, u_v = -r_v, r_u
                else:
                    un = (u_u * u_u + u_v * u_v) ** 0.5
                    u_u, u_v = u_u / un, u_v / un
                du = sx * r_u + sy * u_u
                dv = sx * r_v + sy * u_v
                dn = (du * du + dv * dv) ** 0.5 or 1.0
                nu, nv = du / dn, dv / dn
                r = max(0.5, dia * 0.5)
                ru = max(0.0, hu - min(hu * 0.48, max(r * 1.7 + 2.0, hu * 0.24)))
                rv = max(0.0, hv - min(hv * 0.48, max(r * 1.7 + 2.0, hv * 0.24)))
                scale_f = (1.0 / max(abs(nu), abs(nv))) if (abs(nu) > 0.3 and abs(nv) > 0.3) else 1.0
                u_val = cu + max(-ru, min(ru, nu * scale_f * ru))
                v_val = cv + max(-rv, min(rv, nv * scale_f * rv))
        return {
            "ok": True,
            "reply": f"Cutting Ø {dia:.2f} mm through-hole at ({u_val:.1f}, {v_val:.1f}).",
            "operations": [{"op": "add_hole", "diameter": max(0.5, dia), "u": u_val, "v": v_val, "cx": u_val, "cy": v_val, "axisIndex": axis_index, "segId": seg_id}],
            "provider": "deterministic",
        }

    if re.search(r"\b(add|create)\b", lower) and re.search(r"\b(boss|cylinder|pin|hub)\b", lower):
        dia = nums[0] if nums else 14.0
        h = nums[1] if len(nums) > 1 else 8.0
        return {
            "ok": True,
            "reply": f"Adding Ø {dia:.2f} mm × {h:.2f} mm boss.",
            "operations": [{"op": "add_boss", "diameter": max(1.0, dia), "height": max(0.5, h), "segId": seg_id}],
            "provider": "deterministic",
        }

    if re.search(r"\bwall\b", lower) and nums:
        is_delta = bool(re.search(r"\b(by|increase|decrease|add|reduce|thicker|thinner)\b", lower))
        neg = bool(re.search(r"\b(decrease|reduce|thinner|shrink)\b", lower))
        val = (-abs(nums[0]) if neg else abs(nums[0])) if is_delta else abs(nums[0])
        return {
            "ok": True,
            "reply": f"Updating wall thickness ({val:+.2f} mm)." if is_delta else f"Setting wall thickness to {val:.2f} mm.",
            "operations": [{"op": "wall_thickness", "segId": seg_id, "mode": "delta" if is_delta else "set", "value": val}],
            "provider": "deterministic",
        }

    if re.search(r"\b(dia|diameter|radius|inner|outer|bore|hole)\b", lower) and nums:
        target_id = seg_id
        if "inner" in lower:
            match = next((f for f in features if f.get("kind") in ("inner_layer", "hole")), None)
            if match:
                target_id = match.get("id")
        elif "outer" in lower:
            match = next((f for f in features if f.get("kind") == "outer_layer"), None)
            if match:
                target_id = match.get("id")
        is_radius = bool(re.search(r"\bradius\b", lower))
        is_delta = bool(re.search(r"\b(by|increase|decrease|expand|shrink|widen|narrow)\b", lower)) and not re.search(r"\bto\b", lower)
        neg = bool(re.search(r"\b(decrease|shrink|reduce|narrow)\b", lower))
        val = (-abs(nums[0]) if neg else abs(nums[0])) if is_delta else abs(nums[0])
        return {
            "ok": True,
            "reply": f"Updating {'radius' if is_radius else 'diameter'}.",
            "operations": [{
                "op": "resize_cylinder",
                "segId": target_id,
                "measure": "radius" if is_radius else "diameter",
                "mode": "delta" if is_delta else "set",
                "value": val,
            }],
            "provider": "deterministic",
        }

    if re.search(r"\b(extrude|push|pull|height|thick|thickness|taller|shorter)\b", lower) and nums:
        is_push = bool(re.search(r"\b(push|shorter|thinner|reduce|decrease)\b", lower))
        is_set = bool(re.search(r"\bto\b", lower)) and bool(re.search(r"\b(height|thickness)\b", lower))
        if is_set:
            return {
                "ok": True,
                "reply": f"Setting height to {abs(nums[0]):.2f} mm.",
                "operations": [{"op": "set_height", "segId": seg_id, "height": abs(nums[0]), "axisIndex": 2}],
                "provider": "deterministic",
            }
        delta = -abs(nums[0]) if is_push else abs(nums[0])
        return {
            "ok": True,
            "reply": f"Extruding feature by {delta:+.2f} mm.",
            "operations": [{"op": "extrude_face", "segId": seg_id, "delta": delta, "axisIndex": 2}],
            "provider": "deterministic",
        }

    if re.search(r"\bscale\b", lower) and nums:
        return {
            "ok": True,
            "reply": f"Scaling geometry by {nums[0]:.2f}x.",
            "operations": [{"op": "scale", "segId": None if "whole" in lower else seg_id, "factor": nums[0]}],
            "provider": "deterministic",
        }

    return {"ok": False, "error": "Unrecognized edit command for fallback parser.", "provider": "deterministic"}


def interpret_chat_edit(
    message: str,
    selected_feature: dict | None = None,
    features: list[dict] | None = None,
    part_id: str | None = None,
    bounds: list | None = None,
    axis_index: int = 2,
    view_context: dict | None = None,
) -> dict[str, Any]:
    """Translate a natural-language CAD edit into structured operations."""
    features = features or []
    active_p = llm.active()
    if active_p is not None:
        compact_feats = [
            {
                "id": f.get("id"),
                "name": f.get("name"),
                "kind": f.get("kind"),
                "subtitle": f.get("subtitle"),
                "editableParams": f.get("editableParams"),
            }
            for f in features[:32]
        ]
        prompt = (
            f"{_SYSTEM_SCHEMA}\n\n"
            f"Part ID: {part_id or 'part'}\n"
            f"Bounds mm: {json.dumps(bounds)}\n"
            f"Selected feature: {json.dumps(selected_feature or None)}\n"
            f"Detected features: {json.dumps(compact_feats)}\n"
            f"User request: {message}\n"
        )
        raw, source = llm._call(prompt, timeout=20, json_mode=True)
        if raw:
            try:
                parsed = json.loads(raw)
                ops = parsed.get("operations")
                if isinstance(ops, list) and ops:
                    return {
                        "ok": True,
                        "reply": str(parsed.get("reply") or "Applied requested CAD edit."),
                        "operations": ops,
                        "provider": source,
                    }
            except Exception:
                pass

    return _fallback_parse(message, selected_feature, features, bounds=bounds, axis_index=axis_index, view_context=view_context)
