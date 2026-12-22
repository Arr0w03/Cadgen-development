/**
 * cad-editor.js
 * ====================================================================
 * Browser-native parametric + CSG CAD editing engine driven by chat.
 * Combines welded-vertex parametric deformation (zero mesh tearing),
 * exact Manifold-3D WASM solid booleans, and three-bvh-csg fallback.
 */

import * as THREE from 'three';
import { Brush, Evaluator, ADDITION, SUBTRACTION } from '/vendor/three-bvh-csg/index.module.js';
import { buildMeshTopology } from '/cad-engine.js';

let manifoldPromise = null;
export async function getManifold() {
  if (!manifoldPromise) {
    manifoldPromise = (async () => {
      const modUrl = new URL('./vendor/manifold/manifold.js', import.meta.url).href;
      const wasmUrl = new URL('./vendor/manifold/manifold.wasm', import.meta.url).href;
      const { default: Module } = await import(modUrl);
      const wasm = await Module({
        locateFile: () => wasmUrl,
      });
      wasm.setup();
      return wasm;
    })();
  }
  return manifoldPromise;
}

function numList(str) {
  const m = String(str).match(/[-+]?\d*\.?\d+/g);
  return m ? m.map(Number).filter(Number.isFinite) : [];
}

function round2(v) {
  return Math.round(Number(v) * 100) / 100;
}

/**
 * Context-aware quick edit suggestions for the chat box.
 */
export function getQuickPromptsForSegment(seg, analysis) {
  if (!seg) {
    return [
      { label: 'Scale 1.2×', prompt: 'scale whole part 1.2x' },
      { label: 'Cut 8 mm center hole', prompt: 'cut an 8 mm hole at center' },
      { label: 'Height +5 mm', prompt: 'increase height by 5 mm' },
      { label: 'Add 14 mm boss', prompt: 'add a 14 mm boss height 8 mm' },
    ];
  }
  const c = seg.cylFit;
  switch (seg.kind) {
    case 'inner_layer': {
      const d = c ? c.diameter : 12;
      const bigger = round2(d + 4);
      const smaller = round2(Math.max(2, d - 3));
      return [
        { label: `Set inner Ø ${bigger} mm`, prompt: `set inner diameter to ${bigger} mm` },
        { label: `Shrink Ø ${smaller} mm`, prompt: `set inner diameter to ${smaller} mm` },
        { label: 'Expand +2 mm', prompt: 'increase diameter by 2 mm' },
        { label: `Delete ${seg.name}`, prompt: 'delete selected feature' },
      ];
    }
    case 'hole': {
      const d = c ? c.diameter : 6;
      const bigger = round2(d + 2);
      return [
        { label: `Set hole Ø ${bigger} mm`, prompt: `set diameter to ${bigger} mm` },
        { label: 'Widen +1 mm', prompt: 'increase diameter by 1 mm' },
        { label: 'Shrink -1 mm', prompt: 'decrease diameter by 1 mm' },
        { label: `Delete ${seg.name}`, prompt: 'delete selected feature' },
      ];
    }
    case 'outer_layer': {
      const d = c ? c.diameter : 40;
      const bigger = round2(d + 6);
      return [
        { label: `Set outer Ø ${bigger} mm`, prompt: `set outer diameter to ${bigger} mm` },
        { label: 'Height +4 mm', prompt: 'increase height by 4 mm' },
        { label: 'Wall +2 mm', prompt: 'increase wall thickness by 2 mm' },
        { label: `Delete ${seg.name}`, prompt: 'delete selected feature' },
      ];
    }
    case 'boss': {
      const d = c ? c.diameter : 16;
      return [
        { label: `Boss Ø ${round2(d + 4)} mm`, prompt: `set diameter to ${round2(d + 4)} mm` },
        { label: 'Taller +5 mm', prompt: 'extrude +5 mm' },
        { label: 'Shorter -3 mm', prompt: 'push -3 mm' },
        { label: `Delete ${seg.name}`, prompt: 'delete selected feature' },
      ];
    }
    case 'top_face':
    case 'bottom_face':
    case 'step_face':
      return [
        { label: 'Extrude +4 mm', prompt: 'extrude +4 mm' },
        { label: 'Push -2 mm', prompt: 'push -2 mm' },
        { label: 'Cut 8 mm hole', prompt: 'cut an 8 mm hole here' },
        { label: `Delete ${seg.name}`, prompt: 'delete selected feature' },
      ];
    case 'side_face':
    case 'slot_wall':
      return [
        { label: 'Pull out +3 mm', prompt: 'extrude +3 mm' },
        { label: 'Push in -2 mm', prompt: 'push -2 mm' },
        { label: 'Offset +1 mm', prompt: 'offset +1 mm' },
        { label: `Delete ${seg.name}`, prompt: 'delete selected feature' },
      ];
    default:
      return [
        { label: 'Offset +1 mm', prompt: 'offset +1 mm' },
        { label: 'Offset -1 mm', prompt: 'offset -1 mm' },
        { label: 'Scale 1.1×', prompt: 'scale 1.1x' },
        { label: `Delete ${seg.name}`, prompt: 'delete selected feature' },
      ];
  }
}

/**
 * Resolve natural spatial descriptors ("right corner", "top left", "bottom edge",
 * "at x, y", "center") onto the part's 2D working plane using live camera basis
 * vectors when provided so screen directions match the 3D view reliably.
 */
function resolveSpatialPlacement2D(lower, analysis, planeAx, seg, marginR = 4.0, viewContext = null) {
  const other = [0, 1, 2].filter((k) => k !== planeAx);
  const uAx = other[0];
  const vAx = other[1];

  const xyMatch = lower.match(/(?:at|coord(?:inate)?s?)\s*\(?\s*([-+]?\d*\.?\d+)\s*[, ]\s*([-+]?\d*\.?\d+)/);
  if (xyMatch) {
    return { u: parseFloat(xyMatch[1]), v: parseFloat(xyMatch[2]), axisIndex: planeAx };
  }

  const pBox = analysis?.bounds;
  const sBox = seg?.bounds;
  const pSpanU = pBox ? (pBox[1][uAx] - pBox[0][uAx]) : 40;
  const pSpanV = pBox ? (pBox[1][vAx] - pBox[0][vAx]) : 40;
  const sSpanU = sBox ? (sBox[1][uAx] - sBox[0][uAx]) : 0;
  const sSpanV = sBox ? (sBox[1][vAx] - sBox[0][vAx]) : 0;

  // Use selected planar face bounds only when it covers a broad plate region; otherwise full part bounds
  const refBox = (sBox && sSpanU > pSpanU * 0.45 && sSpanV > pSpanV * 0.45) ? sBox : (pBox || [[-20, -20, -5], [20, 20, 5]]);
  const uMin = refBox[0][uAx], uMax = refBox[1][uAx];
  const vMin = refBox[0][vAx], vMax = refBox[1][vAx];
  const cu = 0.5 * (uMin + uMax);
  const cv = 0.5 * (vMin + vMax);
  const halfU = Math.max(1.0, 0.5 * (uMax - uMin));
  const halfV = Math.max(1.0, 0.5 * (vMax - vMin));

  const hasRight = /\bright\b/.test(lower);
  const hasLeft = /\bleft\b/.test(lower);
  const hasTop = /\b(top|upper|north)\b/.test(lower);
  const hasBottom = /\b(bottom|lower|south)\b/.test(lower);
  const hasCorner = /\bcorner\b/.test(lower);
  const hasCenter = /\b(center|centre|middle|mid)\b/.test(lower);
  const hasDir = hasRight || hasLeft || hasTop || hasBottom || hasCorner;

  if (!hasDir && !hasCenter && seg?.center) {
    return { u: seg.center[uAx], v: seg.center[vAx], axisIndex: planeAx };
  }
  if (!hasDir) {
    return { u: cu, v: cv, axisIndex: planeAx };
  }

  // Screen right & screen up unit directions in (uAx, vAx) plane
  let rU = 1, rV = 0;
  let uU = 0, uV = 1;
  if (viewContext?.camRight && viewContext?.camUp) {
    const crU = viewContext.camRight[uAx], crV = viewContext.camRight[vAx];
    const crLen = Math.hypot(crU, crV);
    if (crLen > 0.2) { rU = crU / crLen; rV = crV / crLen; }
    const cuU = viewContext.camUp[uAx], cuV = viewContext.camUp[vAx];
    const cuLen = Math.hypot(cuU, cuV);
    if (cuLen > 0.2) {
      // Orthogonalize up against right when nearly perpendicular
      const proj = (cuU * rU + cuV * rV);
      const oU = cuU - proj * rU, oV = cuV - proj * rV;
      const oLen = Math.hypot(oU, oV);
      if (oLen > 0.2) { uU = oU / oLen; uV = oV / oLen; }
      else { uU = cuU / cuLen; uV = cuV / cuLen; }
    }
  }

  let sx = hasRight ? 1 : (hasLeft ? -1 : 0);
  let sy = hasTop ? 1 : (hasBottom ? -1 : 0);
  if (hasCorner && sx === 0) sx = 1;
  if (hasCorner && sy === 0) sy = 1; // "right corner" -> upper-right corner

  const dirU = sx * rU + sy * uU;
  const dirV = sx * rV + sy * uV;
  const norm = Math.hypot(dirU, dirV) || 1;
  const nU = dirU / norm;
  const nV = dirV / norm;

  const insetU = Math.min(halfU * 0.48, Math.max(marginR * 1.7 + 2.0, halfU * 0.24));
  const insetV = Math.min(halfV * 0.48, Math.max(marginR * 1.7 + 2.0, halfV * 0.24));
  const reachU = Math.max(0, halfU - insetU);
  const reachV = Math.max(0, halfV - insetV);

  // Support radial component normalization on corner vectors so (sx=1, sy=1) reaches corner cleanly
  const scaleFactor = (Math.abs(nU) > 0.3 && Math.abs(nV) > 0.3) ? 1.0 / Math.max(Math.abs(nU), Math.abs(nV)) : 1.0;
  return {
    u: cu + Math.max(-reachU, Math.min(reachU, nU * scaleFactor * reachU)),
    v: cv + Math.max(-reachV, Math.min(reachV, nV * scaleFactor * reachV)),
    axisIndex: planeAx,
  };
}

/**
 * Deterministic natural-language parser for browser CAD editing.
 * Returns { ok, operations, reply, clientAction? }
 */
export function parseLocalChatCommand(rawText, seg, analysis, viewContext = null) {
  const text = (rawText || '').trim();
  const lower = text.toLowerCase();
  if (!text) return { ok: false, error: 'Enter an edit instruction.' };

  // Workspace/history & query actions
  if (/^(undo|revert)\b/.test(lower)) return { ok: true, clientAction: 'undo', operations: [], reply: 'Undid last edit.' };
  if (/^redo\b/.test(lower)) return { ok: true, clientAction: 'redo', operations: [], reply: 'Redid edit.' };
  if (/^(reset|restore original)\b/.test(lower)) return { ok: true, clientAction: 'reset', operations: [], reply: 'Reset mesh to original STL.' };
  if (/\b(export|download)\s+(stl|mesh)\b/.test(lower)) return { ok: true, clientAction: 'export_stl', operations: [], reply: 'Exporting current edited STL…' };
  if (/\b(x-?ray|wireframe|fit\s*view)\b/.test(lower)) {
    const act = /\bx-?ray\b/.test(lower) ? 'toggle_xray' : /\bwireframe\b/.test(lower) ? 'toggle_wire' : 'fit_view';
    return { ok: true, clientAction: act, operations: [], reply: 'Updated viewer display.' };
  }
  if (/^(select|pick|focus)\b/.test(lower)) {
    return { ok: true, clientAction: 'select_by_name', query: lower.replace(/^(select|pick|focus)\s+/, ''), operations: [] };
  }
  if (/\b(measure|dimensions?|what\s+is\s+the\s+size|how\s+big)\b/.test(lower) && !nums.length) {
    return { ok: true, clientAction: 'measure', operations: [] };
  }

  const axisIdx = analysis?.axisIndex ?? 2;
  const nums = numList(lower);

  // 1. Remove / delete / fill selected feature (only works when feature selected or explicitly named)
  if (/\b(remove|delete|fill|plug|close|erase)\b/.test(lower)) {
    if (seg) {
      return {
        ok: true,
        operations: [{ op: 'remove_feature', segId: seg.id }],
        reply: `Deleting ${seg.name}…`,
      };
    }
    if (/\b(bore|inner|hole)\b/.test(lower)) {
      const target = (analysis?.segments || []).find((s) => s.kind === 'inner_layer' || s.kind === 'hole');
      if (target) {
        return {
          ok: true,
          operations: [{ op: 'remove_feature', segId: target.id }],
          reply: `Filling ${target.name}…`,
        };
      }
    }
    return {
      ok: false,
      error: 'Select a feature in the overview or 3D model first before deleting.',
    };
  }

  // 2. Cut / drill / add hole (with view-aware corner, edge, center, or coordinate placement)
  if (/\b(cut|drill|add|make|punch|create)\b/.test(lower) && /\b(hole|bore)\b/.test(lower)) {
    let holeAx = axisIdx;
    if (viewContext?.camForward) {
      // Pick axis most aligned with the view direction when user is looking head-on at a flat view (e.g. Front)
      const cf = viewContext.camForward.map(Math.abs);
      const camDomAx = cf[0] > cf[1] && cf[0] > cf[2] ? 0 : cf[1] > cf[2] ? 1 : 2;
      if (cf[camDomAx] > 0.85 && analysis?.bounds) {
        const otherCam = [0, 1, 2].filter((k) => k !== camDomAx);
        const spanCam = analysis.bounds[1][camDomAx] - analysis.bounds[0][camDomAx];
        const spanMinOther = Math.min(
          analysis.bounds[1][otherCam[0]] - analysis.bounds[0][otherCam[0]],
          analysis.bounds[1][otherCam[1]] - analysis.bounds[0][otherCam[1]]
        );
        if (spanCam <= spanMinOther * 0.9) holeAx = camDomAx;
      }
    }
    if (seg && seg.isPlane) {
      const an = seg.avgNormal.map(Math.abs);
      holeAx = an[0] > an[1] && an[0] > an[2] ? 0 : an[1] > an[2] ? 1 : 2;
    }

    const otherAx = [0, 1, 2].filter((k) => k !== holeAx);
    const minHalfSpan = analysis?.bounds
      ? 0.5 * Math.min(
          analysis.bounds[1][otherAx[0]] - analysis.bounds[0][otherAx[0]],
          analysis.bounds[1][otherAx[1]] - analysis.bounds[0][otherAx[1]]
        )
      : 20;

    const isRadius = /\bradius\b|\br\s*=/.test(lower);
    let dia = Math.min(8.0, Math.max(2.0, round2(minHalfSpan * 0.45)));
    const diaMatch = lower.match(/(\d*\.?\d+)\s*(?:mm)?\s*(?:dia|diameter|hole|bore)/) ||
                     lower.match(/(?:dia|diameter|ø)\s*(?:of|to|=|:)?\s*(\d*\.?\d+)/);
    if (diaMatch) {
      dia = parseFloat(diaMatch[1]);
    } else if (nums.length && !/(?:at|coord)\s*\(?\s*[-+]?\d/.test(lower)) {
      dia = isRadius ? nums[0] * 2 : nums[0];
    }
    dia = Math.max(0.5, dia);

    const pos2d = resolveSpatialPlacement2D(lower, analysis, holeAx, seg, dia * 0.5, viewContext);
    return {
      ok: true,
      operations: [{
        op: 'add_hole',
        diameter: dia,
        u: pos2d.u,
        v: pos2d.v,
        axisIndex: pos2d.axisIndex,
        segId: seg?.id || null,
      }],
      reply: `Cutting Ø ${dia.toFixed(2)} mm through-hole…`,
    };
  }

  // 3. Add boss / cylinder / pin (with spatial corner/edge placement too)
  if (/\b(add|create|extrude)\b/.test(lower) && /\b(boss|cylinder|pin|hub|stud)\b/.test(lower)) {
    const diaMatch = lower.match(/(?:dia|diameter|ø)?\s*(\d*\.?\d+)\s*(?:mm)?\s*(?:boss|cylinder|pin|hub|stud)/) ||
                     lower.match(/(?:dia|diameter)\s*(?:to|of|=)?\s*(\d*\.?\d+)/);
    const hMatch = lower.match(/(?:height|tall|thick|h)\s*(?:of|to|=|:)?\s*(\d*\.?\d+)/);
    const dia = Math.max(1, diaMatch ? parseFloat(diaMatch[1]) : (nums[0] || 14));
    const h = Math.max(0.5, hMatch ? parseFloat(hMatch[1]) : (nums[1] || 8));
    let bossAx = axisIdx;
    if (seg && seg.isPlane) {
      const an = seg.avgNormal.map(Math.abs);
      bossAx = an[0] > an[1] && an[0] > an[2] ? 0 : an[1] > an[2] ? 1 : 2;
    }
    const pos2d = resolveSpatialPlacement2D(lower, analysis, bossAx, seg, dia * 0.5, viewContext);
    return {
      ok: true,
      operations: [{ op: 'add_boss', diameter: dia, height: h, u: pos2d.u, v: pos2d.v, axisIndex: pos2d.axisIndex, segId: seg?.id || null }],
      reply: `Adding Ø ${dia.toFixed(2)} mm × ${h.toFixed(2)} mm boss…`,
    };
  }

  // 4. Cut pocket / slot
  if (/\b(cut|add|make)\b/.test(lower) && /\b(pocket|slot|groove|notch)\b/.test(lower)) {
    const w = nums[0] || 16;
    const d = nums[1] || (/\bslot\b/.test(lower) ? 6 : w);
    const depth = nums[2] || 4;
    let pAx = axisIdx;
    if (seg && seg.isPlane) {
      const an = seg.avgNormal.map(Math.abs);
      pAx = an[0] > an[1] && an[0] > an[2] ? 0 : an[1] > an[2] ? 1 : 2;
    }
    const pos2d = resolveSpatialPlacement2D(lower, analysis, pAx, seg, Math.max(w, d) * 0.5, viewContext);
    return {
      ok: true,
      operations: [{ op: 'cut_pocket', width: w, depth2d: d, cutDepth: depth, u: pos2d.u, v: pos2d.v, axisIndex: pos2d.axisIndex, segId: seg?.id || null }],
      reply: `Cutting ${w.toFixed(1)} × ${d.toFixed(1)} mm pocket (depth ${depth.toFixed(1)} mm)…`,
    };
  }

  // 5. Wall thickness edits (for concentric rings / inner_layer / outer_layer)
  if (/\bwall\b/.test(lower) && nums.length) {
    const val = nums[0];
    const isDelta = /\b(increase|add|expand|thicker|grow|more|by|\+)\b/.test(lower) ||
                    /\b(decrease|reduce|shrink|thinner|less|-)\b/.test(lower);
    const sign = /\b(decrease|reduce|shrink|thinner|less)\b/.test(lower) || /^\s*-/.test(text) ? -1 : 1;
    const targetSeg = seg || (analysis?.segments || []).find((s) => s.kind === 'inner_layer' || s.kind === 'outer_layer');
    if (targetSeg) {
      return {
        ok: true,
        operations: [{
          op: 'wall_thickness',
          segId: targetSeg.id,
          mode: isDelta ? 'delta' : 'set',
          value: isDelta ? sign * Math.abs(val) : val,
        }],
      };
    }
  }

  // 6. Explicit resize W x D x H
  const dimTriple = lower.match(/(\d*\.?\d+)\s*[x×]\s*(\d*\.?\d+)(?:\s*[x×]\s*(\d*\.?\d+))?/);
  if (dimTriple && /\b(resize|size|set|make|dimensions?)\b/.test(lower)) {
    const x = parseFloat(dimTriple[1]);
    const y = parseFloat(dimTriple[2]);
    const z = dimTriple[3] ? parseFloat(dimTriple[3]) : null;
    return {
      ok: true,
      operations: [{ op: 'set_bbox', segId: seg?.id || null, x, y, z }],
    };
  }

  // 7. Scale / Percentage / Factor
  if (/\b(scale|double|triple|half|bigger|smaller|larger|tiny)\b/.test(lower) || /%/.test(lower) || /\d+\s*x\b/.test(lower)) {
    let factor = null;
    if (/\bdouble\b/.test(lower)) factor = 2.0;
    else if (/\btriple\b/.test(lower)) factor = 3.0;
    else if (/\bhalf\b/.test(lower)) factor = 0.5;
    else if (/%/.test(lower) && nums.length) {
      const pct = nums[0];
      if (/\b(bigger|larger|increase|expand|grow|more|\+)\b/.test(lower)) factor = 1 + Math.abs(pct) / 100;
      else if (/\b(smaller|shrink|reduce|decrease|less|-)\b/.test(lower)) factor = Math.max(0.1, 1 - Math.abs(pct) / 100);
      else factor = pct / 100;
    } else if (nums.length) {
      factor = nums[0];
    }
    if (factor && factor > 0.05 && factor < 20) {
      const whole = /\b(whole|all|entire|part|model)\b/.test(lower) || !seg;
      return {
        ok: true,
        operations: [{ op: 'scale', segId: whole ? null : seg.id, factor }],
      };
    }
  }

  // 8. Cylinder / Ring / Bore / Hole / Boss radial edits (diameter / radius / widen / shrink)
  const isRadialIntent = /\b(dia|diameter|radius|rad|inner|outer|bore|hole|ring|widen|narrow)\b/.test(lower) ||
    (seg?.cylFit && !/\b(height|tall|thick|thickness|extrude|push|pull|elevate|z|depth|move|shift)\b/.test(lower));

  if (isRadialIntent && nums.length) {
    // Allow targeting inner/outer layer explicitly even if another part was selected
    let targetSeg = seg;
    if (/\binner\b/.test(lower) && (!targetSeg || targetSeg.kind !== 'inner_layer')) {
      targetSeg = (analysis?.segments || []).find((s) => s.kind === 'inner_layer' || s.kind === 'hole') || targetSeg;
    } else if (/\bouter\b/.test(lower) && (!targetSeg || targetSeg.kind !== 'outer_layer')) {
      targetSeg = (analysis?.segments || []).find((s) => s.kind === 'outer_layer') || targetSeg;
    }
    if (targetSeg && (targetSeg.cylFit || targetSeg.kind === 'inner_layer' || targetSeg.kind === 'outer_layer' || targetSeg.kind === 'hole' || targetSeg.kind === 'boss')) {
      const val = nums[0];
      const isRadius = /\bradius\b|\brad\b|\br\s*=/.test(lower);
      const isDelta = /\b(by|increase|expand|grow|widen|add|bigger|larger|\+|decrease|shrink|reduce|narrow|smaller|-)\b/.test(lower) &&
                      !/\b(to|=|is)\b/.test(lower.replace(/\bby\b/, ''));
      const neg = /\b(decrease|shrink|reduce|narrow|smaller|less)\b/.test(lower) || /(?:^|\s)-\d/.test(lower);
      const signedVal = isDelta ? (neg ? -Math.abs(val) : Math.abs(val)) : Math.abs(val);
      return {
        ok: true,
        operations: [{
          op: 'resize_cylinder',
          segId: targetSeg.id,
          measure: isRadius ? 'radius' : 'diameter',
          mode: isDelta ? 'delta' : 'set',
          value: signedVal,
        }],
      };
    }
  }

  // 9. Extrude / Push-Pull / Height / Thickness / Depth
  if (/\b(extrude|pull|push|height|tall|taller|shorter|thick|thickness|thicker|thinner|depth|deepen|raise|lower)\b/.test(lower) && nums.length) {
    const val = nums[0];
    const isPush = /\b(push|shorter|thinner|reduce|decrease|lower|less|inward)\b/.test(lower) || /(?:^|\s)-\d/.test(lower);
    const isSet = /\b(to|=|is)\b/.test(lower) && !/\bby\b/.test(lower) && /\b(height|thickness|depth)\b/.test(lower);
    if (isSet) {
      return {
        ok: true,
        operations: [{ op: 'set_height', segId: seg?.id || null, height: Math.abs(val), axisIndex: axisIdx }],
      };
    }
    const delta = isPush ? -Math.abs(val) : Math.abs(val);
    return {
      ok: true,
      operations: [{
        op: 'extrude_face',
        segId: seg?.id || null,
        delta,
        axisIndex: axisIdx,
      }],
    };
  }

  // 10. Width / Depth / Length along X / Y / Z
  if (/\b(width|length|depth|wide|long)\b/.test(lower) && nums.length) {
    const val = nums[0];
    const isDelta = /\b(by|increase|expand|add|decrease|shrink|reduce|\+|-)\b/.test(lower) && !/\bto\b/.test(lower);
    const neg = /\b(decrease|shrink|reduce|less)\b/.test(lower);
    const axis = /\b(depth|y)\b/.test(lower) ? (analysis?.otherAxes?.[1] ?? 1) : (analysis?.otherAxes?.[0] ?? 0);
    return {
      ok: true,
      operations: [{
        op: 'resize_axis',
        segId: seg?.id || null,
        axis,
        mode: isDelta ? 'delta' : 'set',
        value: isDelta ? (neg ? -Math.abs(val) : Math.abs(val)) : Math.abs(val),
      }],
    };
  }

  // 11. Move / Translate / Offset
  if (/\b(move|shift|translate|nudge)\b/.test(lower) && nums.length) {
    const val = nums[0];
    const neg = /\b(down|left|back|negative)\b/.test(lower) || /(?:^|\s)-\d/.test(lower);
    let dx = 0, dy = 0, dz = 0;
    const d = neg ? -Math.abs(val) : Math.abs(val);
    if (/\bx\b/.test(lower)) dx = d;
    else if (/\by\b/.test(lower)) dy = d;
    else if (/\bz\b|\bup\b|\bdown\b/.test(lower)) dz = d;
    else {
      // along axisIdx
      if (axisIdx === 0) dx = d; else if (axisIdx === 1) dy = d; else dz = d;
    }
    return {
      ok: true,
      operations: [{ op: 'translate', segId: seg?.id || null, dx, dy, dz }],
    };
  }

  if (/\b(offset|inset|outset|inflate|deflate)\b/.test(lower) && nums.length) {
    const val = nums[0];
    const neg = /\b(in|inset|inward|deflate|shrink)\b/.test(lower) || /(?:^|\s)-\d/.test(lower);
    return {
      ok: true,
      operations: [{ op: 'offset_normal', segId: seg?.id || null, offset: neg ? -Math.abs(val) : Math.abs(val) }],
    };
  }

  // Fallback for bare number when a feature is selected: treat as primary dimension!
  if (seg && nums.length === 1) {
    const val = nums[0];
    if (seg.cylFit) {
      return {
        ok: true,
        operations: [{ op: 'resize_cylinder', segId: seg.id, measure: 'diameter', mode: 'set', value: Math.abs(val) }],
      };
    }
    if (seg.isPlane) {
      return {
        ok: true,
        operations: [{ op: 'extrude_face', segId: seg.id, delta: val, axisIndex: axisIdx }],
      };
    }
  }

  return {
    ok: false,
    error: `Could not interpret "${text}". Try e.g. "set inner diameter to 12 mm", "extrude +4 mm", "wall thickness 6 mm", "cut 8 mm hole", or "scale 1.2x".`,
  };
}

/**
 * Commit welded vertex coordinate edits back into BufferGeometry.
 */
function commitVertCoords(topo) {
  const pos = topo.geometry.getAttribute('position');
  for (let vid = 0; vid < topo.numVerts; vid++) {
    const x = topo.vertCoords[vid * 3];
    const y = topo.vertCoords[vid * 3 + 1];
    const z = topo.vertCoords[vid * 3 + 2];
    const corners = topo.vertToCorners[vid];
    for (let i = 0; i < corners.length; i++) {
      pos.setXYZ(corners[i], x, y, z);
    }
  }
  pos.needsUpdate = true;
  topo.geometry.computeVertexNormals();
  topo.geometry.computeBoundingBox();
  topo.geometry.computeBoundingSphere();
}

/**
 * Convert Three.js geometry/topology to Manifold solid and back.
 */
async function runManifoldBoolean(topo, buildToolFn, subtract = true) {
  const wasm = await getManifold();
  const rawMesh = new wasm.Mesh({
    numProp: 3,
    vertProperties: new Float32Array(topo.vertCoords),
    triVerts: new Uint32Array(topo.cornerToVert),
  });
  const merged = rawMesh.merge();
  const baseSolid = new wasm.Manifold(merged.triVerts.length ? merged : rawMesh);
  const toolSolid = buildToolFn(wasm);
  const result = subtract ? baseSolid.subtract(toolSolid) : baseSolid.add(toolSolid);
  const outMesh = result.getMesh();

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(outMesh.vertProperties), 3));
  geo.setIndex(new THREE.BufferAttribute(new Uint32Array(outMesh.triVerts), 1));
  const nonIdx = geo.toNonIndexed();
  geo.dispose();
  nonIdx.computeVertexNormals();
  nonIdx.computeBoundingBox();

  baseSolid.delete();
  toolSolid.delete();
  result.delete();
  return nonIdx;
}

/**
 * Fallback CSG using three-bvh-csg (works even on non-manifold STLs).
 */
function runBvhCSGBoolean(baseGeo, toolGeo, subtract = true) {
  const evaluator = new Evaluator();
  const baseMesh = baseGeo.index ? baseGeo.toNonIndexed() : baseGeo.clone();
  if (!baseMesh.getAttribute('normal')) baseMesh.computeVertexNormals();
  if (!baseMesh.getAttribute('uv')) {
    const count = baseMesh.getAttribute('position').count;
    baseMesh.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(count * 2), 2));
  }
  const toolNonIdx = toolGeo.index ? toolGeo.toNonIndexed() : toolGeo.clone();
  if (!toolNonIdx.getAttribute('normal')) toolNonIdx.computeVertexNormals();
  if (!toolNonIdx.getAttribute('uv')) {
    const count = toolNonIdx.getAttribute('position').count;
    toolNonIdx.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(count * 2), 2));
  }

  const brushA = new Brush(baseMesh);
  brushA.updateMatrixWorld();
  const brushB = new Brush(toolNonIdx);
  brushB.updateMatrixWorld();
  const resBrush = evaluator.evaluate(brushA, brushB, subtract ? SUBTRACTION : ADDITION);
  const out = resBrush.geometry.clone();
  out.computeVertexNormals();
  out.computeBoundingBox();
  baseMesh.dispose();
  toolNonIdx.dispose();
  resBrush.geometry.dispose();
  return out;
}

function orientGeometryToAxis(geo, axisIndex, center3) {
  // Three.js CylinderGeometry is along Y (axisIndex 1).
  if (axisIndex === 2) geo.rotateX(Math.PI / 2);
  else if (axisIndex === 0) geo.rotateZ(Math.PI / 2);
  geo.translate(center3[0], center3[1], center3[2]);
  return geo;
}

function orientManifoldCylinder(wasm, height, radius, axisIndex, center3) {
  // Manifold cylinder is along Z (axisIndex 2).
  let m = wasm.Manifold.cylinder(height, radius, radius, 48, true);
  if (axisIndex === 1) m = m.rotate([90, 0, 0]);
  else if (axisIndex === 0) m = m.rotate([0, 90, 0]);
  return m.translate(center3);
}

/**
 * Execute an ordered list of CAD edit operations in the browser.
 */
export async function executeOperations(ops, { geometry, topo, analysis, selectedSeg, selectedSegs, tree }) {
  let activeGeo = geometry;
  let activeTopo = topo;
  const summaryLines = [];
  const changedParams = [];

  for (const op of ops) {
    const resolvedSeg = op.segId ? analysis?.segments?.find((s) => s.id === op.segId) : null;
    const useMultiSelection = Array.isArray(selectedSegs) && selectedSegs.length > 1 && (!op.segId || op.segId === selectedSeg?.id);
    const segsTarget = useMultiSelection
      ? selectedSegs
      : (resolvedSeg ? [resolvedSeg] : (selectedSeg ? [selectedSeg] : []));
    const seg = segsTarget[0] || null;

    if (op.op === 'resize_cylinder' || op.op === 'wall_thickness') {
      const targets = segsTarget.filter((s) => s.cylFit);
      const list = targets.length ? targets : (() => {
        const fb = analysis.segments.find((s) => s.kind === 'inner_layer' || s.kind === 'outer_layer' || s.cylFit);
        return fb ? [fb] : [];
      })();
      if (!list.length) {
        return { ok: false, error: 'Select a cylindrical layer, bore, hole, or boss first.' };
      }

      for (const target of list) {
        const c = target.cylFit;
        const oldR = c.radius;
        let newR = oldR;

        if (op.op === 'wall_thickness') {
          const outerSeg = analysis.segments.find((s) => s.kind === 'outer_layer' && s.cylFit);
          const innerSeg = analysis.segments.find((s) => s.kind === 'inner_layer' && s.cylFit);
          const rOut = outerSeg?.cylFit?.radius ?? analysis.maxOuterRadius ?? oldR * 1.5;
          const rIn = innerSeg?.cylFit?.radius ?? oldR * 0.5;
          const curWall = Math.max(0.2, rOut - rIn);
          const nextWall = op.mode === 'delta' ? curWall + op.value : op.value;
          if (nextWall <= 0.25) return { ok: false, error: `Wall thickness (${nextWall.toFixed(2)} mm) must be > 0.25 mm.` };
          if (target.kind === 'inner_layer') newR = rOut - nextWall;
          else newR = rIn + nextWall;
          if (newR <= 0.25) return { ok: false, error: `Wall thickness ${nextWall.toFixed(2)} mm exceeds outer radius (${rOut.toFixed(2)} mm).` };
        } else {
          const factor = op.measure === 'diameter' ? 0.5 : 1.0;
          newR = op.mode === 'delta' ? oldR + op.value * factor : op.value * factor;
        }

        if (newR <= 0.2) return { ok: false, error: `Resulting radius (${newR.toFixed(2)} mm) is too small.` };
        if (target.kind === 'inner_layer' && analysis.maxOuterRadius && newR >= analysis.maxOuterRadius - 0.25) {
          return { ok: false, error: `Inner diameter (${(newR * 2).toFixed(2)} mm) cannot exceed outer diameter (${(analysis.maxOuterRadius * 2).toFixed(2)} mm).` };
        }

        const ratio = newR / oldR;
        const [uAx, vAx] = c.other;
        for (const vid of target.vertIds) {
          const du = activeTopo.vertCoords[vid * 3 + uAx] - c.cx;
          const dv = activeTopo.vertCoords[vid * 3 + vAx] - c.cy;
          activeTopo.vertCoords[vid * 3 + uAx] = c.cx + du * ratio;
          activeTopo.vertCoords[vid * 3 + vAx] = c.cy + dv * ratio;
        }
        changedParams.push({ kind: target.kind, oldRadius: oldR, newRadius: newR, cx: c.cx, cy: c.cy, treeRef: target.treeRef });
      }
      commitVertCoords(activeTopo);
      const sample = list[0];
      const oldD = (sample.cylFit.radius * 2).toFixed(2);
      const newD = (changedParams[changedParams.length - 1].newRadius * 2).toFixed(2);
      summaryLines.push(
        list.length > 1
          ? `Updated ${list.length} matching features: Ø ${oldD} mm to Ø ${newD} mm`
          : `${sample.name}: Ø ${oldD} mm to Ø ${newD} mm`
      );
    } else if (op.op === 'extrude_face') {
      if (!segsTarget.length) return { ok: false, error: 'Hover or select a face/feature on the model first to extrude or push/pull it.' };
      const delta = Number(op.delta) || 0;
      const movedVerts = new Set();
      for (const target of segsTarget) {
        let dir = [0, 0, 0];
        if (target.isPlane) {
          dir = [...target.avgNormal];
          for (const vid of target.vertIds) {
            if (movedVerts.has(vid)) continue;
            movedVerts.add(vid);
            activeTopo.vertCoords[vid * 3] += dir[0] * delta;
            activeTopo.vertCoords[vid * 3 + 1] += dir[1] * delta;
            activeTopo.vertCoords[vid * 3 + 2] += dir[2] * delta;
          }
        } else {
          const ax = target.cylFit ? target.cylFit.axis : (op.axisIndex ?? analysis.axisIndex ?? 2);
          const midAx = 0.5 * (target.bounds[0][ax] + target.bounds[1][ax]);
          for (const vid of target.vertIds) {
            if (movedVerts.has(vid)) continue;
            if (activeTopo.vertCoords[vid * 3 + ax] >= midAx) {
              movedVerts.add(vid);
              activeTopo.vertCoords[vid * 3 + ax] += delta;
            }
          }
        }
        changedParams.push({ kind: 'extrude', delta, segName: target.name, treeRef: target.treeRef });
      }
      commitVertCoords(activeTopo);
      summaryLines.push(`${segsTarget.length > 1 ? segsTarget.length + ' features' : seg.name}: extruded ${delta >= 0 ? '+' : ''}${delta.toFixed(2)} mm`);
    } else if (op.op === 'set_height') {
      const ax = op.axisIndex ?? seg?.cylFit?.axis ?? analysis.axisIndex ?? 2;
      const box = seg ? seg.bounds : [activeTopo.bounds.min.toArray(), activeTopo.bounds.max.toArray()];
      const curH = box[1][ax] - box[0][ax];
      if (curH <= 1e-4) return { ok: false, error: 'Cannot measure height on this flat surface.' };
      const delta = op.height - curH;
      const midAx = 0.5 * (box[0][ax] + box[1][ax]);
      const verts = seg ? seg.vertIds : Array.from({ length: activeTopo.numVerts }, (_, i) => i);
      for (const vid of verts) {
        const z = activeTopo.vertCoords[vid * 3 + ax];
        activeTopo.vertCoords[vid * 3 + ax] += z >= midAx ? delta * 0.5 : -delta * 0.5;
      }
      commitVertCoords(activeTopo);
      summaryLines.push(`${seg ? seg.name : 'Part'} height: ${curH.toFixed(2)} mm to ${op.height.toFixed(2)} mm`);
      changedParams.push({ kind: 'height', oldHeight: curH, newHeight: op.height, treeRef: seg?.treeRef });
    } else if (op.op === 'resize_axis') {
      const ax = op.axis;
      const box = seg ? seg.bounds : [activeTopo.bounds.min.toArray(), activeTopo.bounds.max.toArray()];
      const curSpan = box[1][ax] - box[0][ax];
      if (curSpan <= 1e-4) return { ok: false, error: 'Selected feature has zero span along that axis.' };
      const nextSpan = op.mode === 'delta' ? curSpan + op.value : op.value;
      if (nextSpan <= 0.2) return { ok: false, error: 'Dimension must be > 0.2 mm.' };
      const ratio = nextSpan / curSpan;
      const mid = 0.5 * (box[0][ax] + box[1][ax]);
      const verts = seg ? seg.vertIds : Array.from({ length: activeTopo.numVerts }, (_, i) => i);
      for (const vid of verts) {
        activeTopo.vertCoords[vid * 3 + ax] = mid + (activeTopo.vertCoords[vid * 3 + ax] - mid) * ratio;
      }
      commitVertCoords(activeTopo);
      const axLabel = 'XYZ'[ax];
      summaryLines.push(`${seg ? seg.name : 'Part'} ${axLabel} span: ${curSpan.toFixed(2)} mm to ${nextSpan.toFixed(2)} mm`);
      changedParams.push({ kind: 'axis_span', axis: ax, oldVal: curSpan, newVal: nextSpan, treeRef: seg?.treeRef });
    } else if (op.op === 'set_bbox') {
      const box = seg ? seg.bounds : [activeTopo.bounds.min.toArray(), activeTopo.bounds.max.toArray()];
      const cur = [box[1][0] - box[0][0], box[1][1] - box[0][1], box[1][2] - box[0][2]];
      const ctr = [0.5 * (box[0][0] + box[1][0]), 0.5 * (box[0][1] + box[1][1]), 0.5 * (box[0][2] + box[1][2])];
      const targets = [op.x, op.y, op.z];
      const verts = seg ? seg.vertIds : Array.from({ length: activeTopo.numVerts }, (_, i) => i);
      for (let ax = 0; ax < 3; ax++) {
        if (targets[ax] && cur[ax] > 1e-4) {
          const ratio = targets[ax] / cur[ax];
          for (const vid of verts) {
            activeTopo.vertCoords[vid * 3 + ax] = ctr[ax] + (activeTopo.vertCoords[vid * 3 + ax] - ctr[ax]) * ratio;
          }
        }
      }
      commitVertCoords(activeTopo);
      summaryLines.push(`${seg ? seg.name : 'Part'} resized to ${op.x.toFixed(1)} × ${op.y.toFixed(1)}${op.z ? ' × ' + op.z.toFixed(1) : ''} mm`);
    } else if (op.op === 'scale') {
      const f = op.factor;
      const verts = seg && op.segId ? seg.vertIds : Array.from({ length: activeTopo.numVerts }, (_, i) => i);
      const ctr = seg && op.segId ? seg.center : [0, 0, 0];
      for (const vid of verts) {
        activeTopo.vertCoords[vid * 3] = ctr[0] + (activeTopo.vertCoords[vid * 3] - ctr[0]) * f;
        activeTopo.vertCoords[vid * 3 + 1] = ctr[1] + (activeTopo.vertCoords[vid * 3 + 1] - ctr[1]) * f;
        activeTopo.vertCoords[vid * 3 + 2] = ctr[2] + (activeTopo.vertCoords[vid * 3 + 2] - ctr[2]) * f;
      }
      commitVertCoords(activeTopo);
      summaryLines.push(`Scaled ${seg && op.segId ? seg.name : 'whole part'} by ${f.toFixed(2)}×`);
    } else if (op.op === 'translate') {
      const verts = seg ? seg.vertIds : Array.from({ length: activeTopo.numVerts }, (_, i) => i);
      for (const vid of verts) {
        activeTopo.vertCoords[vid * 3] += op.dx;
        activeTopo.vertCoords[vid * 3 + 1] += op.dy;
        activeTopo.vertCoords[vid * 3 + 2] += op.dz;
      }
      commitVertCoords(activeTopo);
      summaryLines.push(`Moved ${seg ? seg.name : 'part'} by (${op.dx.toFixed(2)}, ${op.dy.toFixed(2)}, ${op.dz.toFixed(2)}) mm`);
    } else if (op.op === 'offset_normal') {
      const verts = seg ? seg.vertIds : Array.from({ length: activeTopo.numVerts }, (_, i) => i);
      const vNormals = new Float32Array(activeTopo.numVerts * 3);
      for (const vid of verts) {
        const tris = activeTopo.vertToTris[vid];
        let nx = 0, ny = 0, nz = 0;
        for (const t of tris) {
          const a = activeTopo.triAreas[t];
          nx += activeTopo.triNormals[t * 3] * a;
          ny += activeTopo.triNormals[t * 3 + 1] * a;
          nz += activeTopo.triNormals[t * 3 + 2] * a;
        }
        const ln = Math.hypot(nx, ny, nz) || 1;
        vNormals[vid * 3] = nx / ln;
        vNormals[vid * 3 + 1] = ny / ln;
        vNormals[vid * 3 + 2] = nz / ln;
      }
      for (const vid of verts) {
        activeTopo.vertCoords[vid * 3] += vNormals[vid * 3] * op.offset;
        activeTopo.vertCoords[vid * 3 + 1] += vNormals[vid * 3 + 1] * op.offset;
        activeTopo.vertCoords[vid * 3 + 2] += vNormals[vid * 3 + 2] * op.offset;
      }
      commitVertCoords(activeTopo);
      summaryLines.push(`Offset ${seg ? seg.name : 'surface'} by ${op.offset >= 0 ? '+' : ''}${op.offset.toFixed(2)} mm`);
    } else if (op.op === 'add_hole' || op.op === 'add_boss' || op.op === 'cut_pocket' || op.op === 'remove_feature') {
      const ax = analysis.axisIndex ?? 2;
      const other = analysis.otherAxes || [0, 1, 2].filter((i) => i !== ax);
      const span = activeTopo.span;
      const bMin = activeTopo.bounds.min.toArray();
      const bMax = activeTopo.bounds.max.toArray();
      const partHeight = bMax[ax] - bMin[ax];

      if (op.op === 'add_hole') {
        const r = op.diameter / 2;
        let holeAx = op.axisIndex ?? ax;
        if (op.axisIndex == null && seg && seg.isPlane) {
          const an = seg.avgNormal.map(Math.abs);
          holeAx = an[0] > an[1] && an[0] > an[2] ? 0 : an[1] > an[2] ? 1 : 2;
        }
        const holeOther = [0, 1, 2].filter((k) => k !== holeAx);
        const c3 = [0, 0, 0];
        c3[holeOther[0]] = op.u ?? (seg ? seg.center[holeOther[0]] : 0);
        c3[holeOther[1]] = op.v ?? (seg ? seg.center[holeOther[1]] : 0);
        c3[holeAx] = 0.5 * (bMin[holeAx] + bMax[holeAx]);
        const h = (bMax[holeAx] - bMin[holeAx]) + Math.max(4, span * 0.2);
        try {
          activeGeo = await runManifoldBoolean(activeTopo, (w) => orientManifoldCylinder(w, h, r, holeAx, c3), true);
        } catch (_) {
          const toolGeo = orientGeometryToAxis(new THREE.CylinderGeometry(r, r, h, 48), holeAx, c3);
          activeGeo = runBvhCSGBoolean(activeGeo, toolGeo, true);
          toolGeo.dispose();
        }
        changedParams.push({ kind: 'add_hole', diameter: op.diameter, u: c3[holeOther[0]], v: c3[holeOther[1]], axisIndex: holeAx });
        summaryLines.push(`Cut Ø ${op.diameter.toFixed(2)} mm through-hole at (${c3[holeOther[0]].toFixed(1)}, ${c3[holeOther[1]].toFixed(1)})`);
      } else if (op.op === 'add_boss') {
        const r = op.diameter / 2;
        const h = op.height;
        let bossAx = op.axisIndex ?? ax;
        let dirSign = 1;
        if (seg && seg.isPlane) {
          const an = seg.avgNormal.map(Math.abs);
          if (op.axisIndex == null) bossAx = an[0] > an[1] && an[0] > an[2] ? 0 : an[1] > an[2] ? 1 : 2;
          dirSign = seg.avgNormal[bossAx] >= 0 ? 1 : -1;
        }
        const bossOther = [0, 1, 2].filter((k) => k !== bossAx);
        const c3 = [0, 0, 0];
        c3[bossOther[0]] = op.u ?? (seg ? seg.center[bossOther[0]] : 0);
        c3[bossOther[1]] = op.v ?? (seg ? seg.center[bossOther[1]] : 0);
        const facePos = seg ? (dirSign > 0 ? seg.bounds[1][bossAx] : seg.bounds[0][bossAx]) : bMax[bossAx];
        c3[bossAx] = facePos + dirSign * (h * 0.5 - 0.1);
        try {
          activeGeo = await runManifoldBoolean(activeTopo, (w) => orientManifoldCylinder(w, h + 0.2, r, bossAx, c3), false);
        } catch (_) {
          const toolGeo = orientGeometryToAxis(new THREE.CylinderGeometry(r, r, h + 0.2, 48), bossAx, c3);
          activeGeo = runBvhCSGBoolean(activeGeo, toolGeo, false);
          toolGeo.dispose();
        }
        changedParams.push({ kind: 'add_boss', diameter: op.diameter, height: h, u: c3[bossOther[0]], v: c3[bossOther[1]], axisIndex: bossAx });
        summaryLines.push(`Added Ø ${op.diameter.toFixed(2)} mm boss at (${c3[bossOther[0]].toFixed(1)}, ${c3[bossOther[1]].toFixed(1)})`);
      } else if (op.op === 'cut_pocket') {
        let pAx = op.axisIndex ?? ax;
        let dirSign = 1;
        if (seg && seg.isPlane) {
          const an = seg.avgNormal.map(Math.abs);
          if (op.axisIndex == null) pAx = an[0] > an[1] && an[0] > an[2] ? 0 : an[1] > an[2] ? 1 : 2;
          dirSign = seg.avgNormal[pAx] >= 0 ? 1 : -1;
        }
        const pOther = [0, 1, 2].filter((k) => k !== pAx);
        const dims = [1, 1, 1];
        dims[pOther[0]] = op.width;
        dims[pOther[1]] = op.depth2d;
        dims[pAx] = op.cutDepth + 0.4;
        const c3 = [0, 0, 0];
        c3[pOther[0]] = op.u ?? (seg ? seg.center[pOther[0]] : 0);
        c3[pOther[1]] = op.v ?? (seg ? seg.center[pOther[1]] : 0);
        const facePos = seg ? (dirSign > 0 ? seg.bounds[1][pAx] : seg.bounds[0][pAx]) : bMax[pAx];
        c3[pAx] = facePos - dirSign * (op.cutDepth * 0.5 - 0.1);
        try {
          activeGeo = await runManifoldBoolean(activeTopo, (w) => w.Manifold.cube(dims, true).translate(c3), true);
        } catch (_) {
          const toolGeo = new THREE.BoxGeometry(dims[0], dims[1], dims[2]);
          toolGeo.translate(c3[0], c3[1], c3[2]);
          activeGeo = runBvhCSGBoolean(activeGeo, toolGeo, true);
          toolGeo.dispose();
        }
        changedParams.push({ kind: 'cut_pocket', width: op.width, depth2d: op.depth2d, cutDepth: op.cutDepth, u: c3[pOther[0]], v: c3[pOther[1]], axisIndex: pAx });
        summaryLines.push(`Cut ${op.width.toFixed(1)} × ${op.depth2d.toFixed(1)} mm pocket (depth ${op.cutDepth.toFixed(1)} mm)`);
      } else if (op.op === 'remove_feature') {
        const list = segsTarget;
        if (!list.length) {
          return { ok: false, error: 'Select a feature on the model or overview first to delete it.' };
        }
        const isTrueSmoothCylinder = (s) => {
          const cf = s?.cylFit;
          if (!cf || (s.vertIds?.length || 0) < 20) return false;
          if (cf.residual > Math.max(0.08, cf.radius * 0.025)) return false;
          if (s.bounds && cf.other) {
            const su = Math.abs(s.bounds[1][cf.other[0]] - s.bounds[0][cf.other[0]]);
            const sv = Math.abs(s.bounds[1][cf.other[1]] - s.bounds[0][cf.other[1]]);
            if (Math.max(su, sv) > 1e-3 && Math.abs(su - sv) / Math.max(su, sv) > 0.08) return false;
          }
          return true;
        };
        const cylTargets = list.filter(isTrueSmoothCylinder);
        if (cylTargets.length === list.length) {
          for (const target of cylTargets) {
            const c = target.cylFit;
            const isHole = c.facing < 0;
            let maxR = c.radius;
            for (const vid of target.vertIds) {
              const du = activeTopo.vertCoords[vid * 3 + c.other[0]] - c.cx;
              const dv = activeTopo.vertCoords[vid * 3 + c.other[1]] - c.cy;
              const rr = Math.hypot(du, dv);
              if (rr > maxR) maxR = rr;
            }
            const tLo = target.bounds ? target.bounds[0][c.axis] : (c.center3[c.axis] - c.length * 0.5);
            const tHi = target.bounds ? target.bounds[1][c.axis] : (c.center3[c.axis] + c.length * 0.5);
            const axisSpan = Math.max(0.4, tHi - tLo);
            const curMin = activeTopo.bounds.min.getComponent(c.axis);
            const curMax = activeTopo.bounds.max.getComponent(c.axis);
            const curPartH = Math.max(0.5, curMax - curMin);

            if (isHole) {
              const r = maxR + 0.28;
              const c3 = [...c.center3];
              c3[c.axis] = 0.5 * (tLo + tHi);
              try {
                activeGeo = await runManifoldBoolean(activeTopo, (w) => orientManifoldCylinder(w, axisSpan, r, c.axis, c3), false);
              } catch (_) {
                const toolGeo = orientGeometryToAxis(new THREE.CylinderGeometry(r, r, axisSpan, 48), c.axis, c3);
                activeGeo = runBvhCSGBoolean(activeGeo, toolGeo, false);
                toolGeo.dispose();
              }
            } else {
              // Stepped flange / collar / boss removal without obliterating narrower core shaft
              const neighborCyl = (analysis?.segments || []).find((s) =>
                s.id !== target.id && s.cylFit && s.cylFit.facing >= 0 && s.cylFit.axis === c.axis &&
                s.cylFit.radius < c.radius - 0.5 && s.bounds &&
                s.bounds[0][c.axis] <= tHi + 1.5 && s.bounds[1][c.axis] >= tLo - 1.5
              );
              if (neighborCyl) {
                const rKeep = Math.max(0.4, neighborCyl.cylFit.radius);
                const rOut = maxR + 0.45;
                const cutLo = tLo - (tLo <= curMin + 0.35 ? 0.25 : 0.03);
                const cutHi = tHi + (tHi >= curMax - 0.35 ? 0.25 : 0.03);
                const c3 = [...c.center3];
                c3[c.axis] = 0.5 * (cutLo + cutHi);
                const cutH = Math.max(0.4, cutHi - cutLo);
                activeGeo = await runManifoldBoolean(activeTopo, (w) => {
                  const outerSolid = orientManifoldCylinder(w, cutH, rOut, c.axis, c3);
                  const coreKeep = orientManifoldCylinder(w, cutH + 0.6, rKeep, c.axis, c3);
                  const ring = outerSolid.subtract(coreKeep);
                  outerSolid.delete(); coreKeep.delete();
                  return ring;
                }, true);
              } else if (axisSpan < curPartH - 0.5) {
                const freeAtTop = tHi >= curMax - 0.35;
                const cutLo = freeAtTop ? (tLo + 0.01) : (tLo - 0.4);
                const cutHi = freeAtTop ? (tHi + 0.4) : (tHi - 0.01);
                const c3 = [...c.center3];
                c3[c.axis] = 0.5 * (cutLo + cutHi);
                const cutH = Math.max(0.4, cutHi - cutLo);
                const rOut = maxR + 0.35;
                try {
                  activeGeo = await runManifoldBoolean(activeTopo, (w) => orientManifoldCylinder(w, cutH, rOut, c.axis, c3), true);
                } catch (_) {
                  const toolGeo = orientGeometryToAxis(new THREE.CylinderGeometry(rOut, rOut, cutH, 48), c.axis, c3);
                  activeGeo = runBvhCSGBoolean(activeGeo, toolGeo, true);
                  toolGeo.dispose();
                }
              } else {
                return { ok: false, error: `Cannot delete the primary base wall "${target.name}". Select a hole, boss, flange, or step instead.` };
              }
            }
            activeTopo = buildMeshTopology(activeGeo);
            changedParams.push({
              kind: 'remove_feature', segId: target.id, name: target.name, segKind: target.kind,
              holeCenter: [c.cx, c.cy], treeRef: target.treeRef,
            });
          }
          const sample = cylTargets[0];
          const isHole = sample.cylFit.facing < 0;
          summaryLines.push(cylTargets.length > 1 ? `Deleted ${cylTargets.length} ${isHole ? 'holes' : 'features'}` : `Deleted ${sample.name}`);
        } else {
          // Non-cylindrical cavity (spline bore, slot, pocket) OR recessed/raised planar step
          for (const target of list) {
            const tVerts = new Set(target.vertIds || []);
            const tTris = new Set(target.triIndices || []);
            const ctr = target.center || [0, 0, 0];
            // Measure radial orientation around feature center to distinguish inward cavities (splines/slots)
            let radSum = 0;
            let radW = 0;
            for (const ti of tTris) {
              const fn = activeTopo.faceNormals;
              const fa = activeTopo.triAreas ? activeTopo.triAreas[ti] : 1;
              if (!fn) continue;
              const a = activeTopo.cornerToVert[ti * 3];
              const b = activeTopo.cornerToVert[ti * 3 + 1];
              const cIdx = activeTopo.cornerToVert[ti * 3 + 2];
              const tc = [
                (activeTopo.vertCoords[a * 3] + activeTopo.vertCoords[b * 3] + activeTopo.vertCoords[cIdx * 3]) / 3 - ctr[0],
                (activeTopo.vertCoords[a * 3 + 1] + activeTopo.vertCoords[b * 3 + 1] + activeTopo.vertCoords[cIdx * 3 + 1]) / 3 - ctr[1],
                (activeTopo.vertCoords[a * 3 + 2] + activeTopo.vertCoords[b * 3 + 2] + activeTopo.vertCoords[cIdx * 3 + 2]) / 3 - ctr[2],
              ];
              tc[ax] = 0;
              radSum += (tc[0] * fn[ti * 3] + tc[1] * fn[ti * 3 + 1] + tc[2] * fn[ti * 3 + 2]) * fa;
              radW += Math.hypot(tc[0], tc[1], tc[2]) * fa;
            }
            const inwardScore = radW > 1e-4 ? radSum / radW : 0;
            const isCavityWall = target.kind === 'inner_layer' || target.kind === 'hole' || target.kind === 'slot_wall' || (!target.isPlane && inwardScore < -0.15);

            if (isCavityWall && tVerts.size >= 4) {
              // Fill arbitrary spline bore / slot / keyway cavity solidly using Manifold.hull
              const zMin = target.bounds ? target.bounds[0][ax] : bMin[ax];
              const zMax = target.bounds ? target.bounds[1][ax] : bMax[ax];
              const pts = [];
              for (const vid of tVerts) {
                const px = activeTopo.vertCoords[vid * 3];
                const py = activeTopo.vertCoords[vid * 3 + 1];
                const pz = activeTopo.vertCoords[vid * 3 + 2];
                const d = [px - ctr[0], py - ctr[1], pz - ctr[2]];
                d[ax] = 0;
                const dLen = Math.hypot(d[0], d[1], d[2]) || 1;
                const p = [px + (d[0] / dLen) * 0.25, py + (d[1] / dLen) * 0.25, pz + (d[2] / dLen) * 0.25];
                p[ax] = Math.max(zMin, Math.min(zMax, p[ax]));
                pts.push(p);
              }
              activeGeo = await runManifoldBoolean(activeTopo, (w) => w.Manifold.hull(pts), false);
              activeTopo = buildMeshTopology(activeGeo);
              changedParams.push({
                kind: 'remove_feature', segId: target.id, name: target.name, segKind: target.kind,
                holeCenter: [ctr[other[0]], ctr[other[1]]], treeRef: target.treeRef,
              });
              continue;
            }

            const adjVerts = new Set();
            for (const vid of tVerts) {
              const incTris = activeTopo.vertToTris?.[vid] || [];
              for (const ti of incTris) {
                if (tTris.has(ti)) continue;
                for (let k = 0; k < 3; k++) {
                  const nv = activeTopo.cornerToVert[ti * 3 + k];
                  if (!tVerts.has(nv)) adjVerts.add(nv);
                }
              }
            }
            if (!adjVerts.size) {
              return { ok: false, error: `Cannot delete root body "${target.name}". Select a cutout, boss, step, or groove instead.` };
            }

            const nVec = new THREE.Vector3(...(target.avgNormal || [0, 0, 1]));
            if (nVec.lengthSq() < 1e-6) nVec.set(0, 0, 1);
            nVec.normalize();

            const projDot = (vid) =>
              activeTopo.vertCoords[vid * 3] * nVec.x +
              activeTopo.vertCoords[vid * 3 + 1] * nVec.y +
              activeTopo.vertCoords[vid * 3 + 2] * nVec.z;

            let selfSum = 0;
            for (const vid of tVerts) selfSum += projDot(vid);
            const dSelf = selfSum / Math.max(1, tVerts.size);
            let dMin = Infinity, dMax = -Infinity, dSum = 0;
            for (const avid of adjVerts) {
              const dv = projDot(avid);
              if (dv < dMin) dMin = dv;
              if (dv > dMax) dMax = dv;
              dSum += dv;
            }

            // Guard full-footprint outer top/bottom cap so part thickness does not collapse to zero
            if (target.isPlane && (target.kind === 'top_face' || target.kind === 'bottom_face') &&
                dMax <= dSelf + 0.15 && target.bounds) {
              const domN = Math.abs(nVec.x) > Math.abs(nVec.y) && Math.abs(nVec.x) > Math.abs(nVec.z) ? 0
                         : Math.abs(nVec.y) > Math.abs(nVec.z) ? 1 : 2;
              const oN = [0, 1, 2].filter((k) => k !== domN);
              const cov0 = (target.bounds[1][oN[0]] - target.bounds[0][oN[0]]) / Math.max(1e-3, bMax[oN[0]] - bMin[oN[0]]);
              const cov1 = (target.bounds[1][oN[1]] - target.bounds[0][oN[1]]) / Math.max(1e-3, bMax[oN[1]] - bMin[oN[1]]);
              if (cov0 > 0.78 && cov1 > 0.78) {
                return { ok: false, error: `Cannot delete primary outer cap "${target.name}". Extrude/push it or select a hole, step, or boss.` };
              }
            }

            const targetDot = dMax > dSelf + 0.2 ? dMax : (dMin < dSelf - 0.2 ? dMin : (dSum / adjVerts.size));
            for (const vid of tVerts) {
              const delta = targetDot - projDot(vid);
              activeTopo.vertCoords[vid * 3] += nVec.x * delta;
              activeTopo.vertCoords[vid * 3 + 1] += nVec.y * delta;
              activeTopo.vertCoords[vid * 3 + 2] += nVec.z * delta;
            }
            commitVertCoords(activeTopo);
            changedParams.push({ kind: 'remove_feature', segId: target.id, name: target.name, segKind: target.kind, treeRef: target.treeRef });
          }
          if (cylTargets.length !== list.length) {
            summaryLines.push(list.length > 1 ? `Deleted ${list.length} selected features` : `Deleted ${list[0].name}`);
          }
        }
      }
    }
  }

  return {
    ok: true,
    geometry: activeGeo,
    summaryLines,
    changedParams,
  };
}

/**
 * Sync tree parameters + produce clean client-side Inventor VBA fallback
 * when editing in standalone browser mode without the backend.
 */
export function syncTreeWithChanges(tree, changedParams, analysis) {
  if (!tree || !Array.isArray(tree.groups)) return false;
  let touched = false;

  for (const ch of changedParams) {
    if (ch.treeRef) {
      const g = tree.groups[ch.treeRef.g];
      const f = g && g.features && g.features[ch.treeRef.f];
      if (f) {
        if ((ch.kind === 'hole' || ch.kind === 'inner_layer') && f.radius != null && ch.newRadius != null) {
          f.radius = round2(ch.newRadius);
          touched = true;
        }
        if (ch.kind === 'boss' && f.diameter != null && ch.newRadius != null) {
          f.diameter = round2(ch.newRadius * 2);
          touched = true;
        }
        if (ch.kind === 'height' && ch.newHeight != null) {
          if (f.thickness != null) { f.thickness = round2(ch.newHeight); touched = true; }
          if (f.height != null) { f.height = round2(ch.newHeight); touched = true; }
          if (f.z_to != null && f.z_from != null) {
            f.z_to = round2(f.z_from + ch.newHeight);
            touched = true;
          }
        }
        if (ch.kind === 'extrude' && ch.delta != null) {
          if (f.thickness != null) { f.thickness = round2(Math.max(0.2, f.thickness + ch.delta)); touched = true; }
          if (f.height != null) { f.height = round2(Math.max(0.2, f.height + ch.delta)); touched = true; }
        }
      }
    }
    if (ch.kind === 'remove_feature') {
      if (ch.treeRef && tree.groups[ch.treeRef.g]?.features?.[ch.treeRef.f]) {
        tree.groups[ch.treeRef.g].features.splice(ch.treeRef.f, 1);
        touched = true;
      } else if (Array.isArray(ch.holeCenter)) {
        const [hx, hy] = ch.holeCenter;
        for (const g of tree.groups) {
          const before = g.features.length;
          g.features = g.features.filter((f) =>
            !(f.cx != null && f.cy != null && Math.hypot(f.cx - hx, f.cy - hy) < 1.2)
          );
          if (g.features.length !== before) touched = true;
        }
      }
      tree.groups = tree.groups.filter((g) => g.features && g.features.length > 0);
    }
  }
  return touched;
}

/**
 * Generate a lightweight Inventor VBA macro directly in the browser from the
 * current segmented layers so VBA export stays current even offline.
 */
export function generateBrowserVBA(partId, analysis, topo) {
  const name = (partId || 'BrowserPart').replace(/[^\w]/g, '_');
  const segs = analysis?.segments || [];
  const bb = topo?.bounds;
  const size = new THREE.Vector3();
  if (bb) bb.getSize(size);
  const cm = (mm) => (Number(mm) / 10).toFixed(5);

  const outer = segs.find((s) => s.kind === 'outer_layer' && s.cylFit);
  const inner = segs.find((s) => s.kind === 'inner_layer' && s.cylFit);
  const holes = segs.filter((s) => s.kind === 'hole' && s.cylFit);
  const bosses = segs.filter((s) => s.kind === 'boss' && s.cylFit);

  const axIdx = analysis?.axisIndex ?? 2;
  const planeNum = [1, 2, 3][axIdx] || 3; // 1=YZ, 2=XZ, 3=XY
  const depthMm = size.getComponent(axIdx) || 10;
  const o = analysis?.otherAxes || [0, 1];
  const spanU = size.getComponent(o[0]);
  const spanV = size.getComponent(o[1]);

  const lines = [
    'Option Explicit',
    '',
    `' ====================================================================`,
    `' Part ID:    ${name} (Senior CAD Parametric Build)`,
    `' Extents:    ${size.x.toFixed(2)} x ${size.y.toFixed(2)} x ${size.z.toFixed(2)} mm`,
    `' Standard:   15-Year Senior CAD Designer ($fx Parameters + Origin Planes)`,
    `' Units:      Inventor API uses cm (values below are mm / 10)`,
    `' ====================================================================`,
    '',
    'Private Sub EnsureUserParam(ByVal up As UserParameters, ByVal pName As String, ByVal valCm As Double)',
    '    On Error Resume Next',
    '    Dim p As UserParameter: Set p = up.Item(pName)',
    '    If p Is Nothing Then',
    '        up.AddByValue pName, valCm, kCentimeterLengthUnits',
    '    Else',
    '        p.Value = valCm',
    '    End If',
    '    On Error GoTo 0',
    'End Sub',
    '',
    'Public Sub Main()',
    '    Dim app As Inventor.Application: Set app = ThisApplication',
    '    Dim doc As PartDocument',
    '    Set doc = app.Documents.Add(kPartDocumentObject, app.FileManager.GetTemplateFile(kPartDocumentObject), True)',
    '    Dim cd As PartComponentDefinition: Set cd = doc.ComponentDefinition',
    '    Dim tg As TransientGeometry: Set tg = app.TransientGeometry',
    '    Dim up As UserParameters: Set up = cd.Parameters.UserParameters',
    '',
    `    ' $fx Parametric Drivers`,
    `    EnsureUserParam up, "Part_Width", ${cm(spanU)}`,
    `    EnsureUserParam up, "Part_Depth", ${cm(spanV)}`,
    `    EnsureUserParam up, "Part_Thickness", ${cm(depthMm)}`,
    '',
    `    On Error Resume Next`,
    `    cd.Material = doc.Materials.Item("Aluminum 6061")`,
    `    On Error GoTo 0`,
    '',
  ];

  if (outer?.cylFit) {
    lines.push(`    ' 01 Base Outer Layer (OD ${outer.cylFit.diameter.toFixed(2)} mm, H ${depthMm.toFixed(2)} mm)`);
    lines.push(`    EnsureUserParam up, "Outer_Dia", ${cm(outer.cylFit.diameter)}`);
    lines.push(`    Dim skBase As PlanarSketch: Set skBase = cd.Sketches.Add(cd.WorkPlanes.Item(${planeNum}))`);
    lines.push(`    Call skBase.SketchCircles.AddByCenterRadius(tg.CreatePoint2d(${cm(outer.cylFit.cx)}, ${cm(outer.cylFit.cy)}), ${cm(outer.cylFit.radius)})`);
    lines.push('    Dim profBase As Profile: Set profBase = skBase.Profiles.AddForSolid');
    lines.push(`    Call cd.Features.ExtrudeFeatures.AddByDistanceExtent(profBase, ${cm(depthMm)}, kSymmetricExtentDirection, kJoinOperation)`);
    lines.push('    skBase.Visible = False');
    lines.push('');
  } else {
    const hw = spanU / 2;
    const hd = spanV / 2;
    lines.push(`    ' 01 Base Machined Block (${spanU.toFixed(2)} x ${spanV.toFixed(2)} x ${depthMm.toFixed(2)} mm)`);
    lines.push(`    Dim skBase As PlanarSketch: Set skBase = cd.Sketches.Add(cd.WorkPlanes.Item(${planeNum}))`);
    lines.push(`    Call skBase.SketchLines.AddAsTwoPointRectangle(tg.CreatePoint2d(${cm(-hw)}, ${cm(-hd)}), tg.CreatePoint2d(${cm(hw)}, ${cm(hd)}))`);
    lines.push('    Dim profBase As Profile: Set profBase = skBase.Profiles.AddForSolid');
    lines.push(`    Call cd.Features.ExtrudeFeatures.AddByDistanceExtent(profBase, ${cm(depthMm)}, kSymmetricExtentDirection, kJoinOperation)`);
    lines.push('    skBase.Visible = False');
    lines.push('');
  }

  if (inner?.cylFit) {
    lines.push(`    ' 02 Inner Layer Bore (ID ${inner.cylFit.diameter.toFixed(2)} mm)`);
    lines.push(`    EnsureUserParam up, "Inner_Bore_Dia", ${cm(inner.cylFit.diameter)}`);
    lines.push(`    Dim skInner As PlanarSketch: Set skInner = cd.Sketches.Add(cd.WorkPlanes.Item(${planeNum}))`);
    lines.push(`    Call skInner.SketchCircles.AddByCenterRadius(tg.CreatePoint2d(${cm(inner.cylFit.cx)}, ${cm(inner.cylFit.cy)}), ${cm(inner.cylFit.radius)})`);
    lines.push('    Dim profInner As Profile: Set profInner = skInner.Profiles.AddForSolid');
    lines.push(`    Call cd.Features.ExtrudeFeatures.AddByDistanceExtent(profInner, ${cm(depthMm + 2)}, kSymmetricExtentDirection, kCutOperation)`);
    lines.push('    skInner.Visible = False');
    lines.push('');
  }

  holes.forEach((h, i) => {
    lines.push(`    ' Drilled Hole ${i + 1} (Dia ${h.cylFit.diameter.toFixed(2)} mm at ${h.cylFit.cx.toFixed(2)}, ${h.cylFit.cy.toFixed(2)})`);
    lines.push(`    EnsureUserParam up, "Hole_${i + 1}_Dia", ${cm(h.cylFit.diameter)}`);
    lines.push(`    Dim skH${i} As PlanarSketch: Set skH${i} = cd.Sketches.Add(cd.WorkPlanes.Item(${planeNum}))`);
    lines.push(`    Call skH${i}.SketchCircles.AddByCenterRadius(tg.CreatePoint2d(${cm(h.cylFit.cx)}, ${cm(h.cylFit.cy)}), ${cm(h.cylFit.radius)})`);
    lines.push(`    Dim profH${i} As Profile: Set profH${i} = skH${i}.Profiles.AddForSolid`);
    lines.push(`    Call cd.Features.ExtrudeFeatures.AddByDistanceExtent(profH${i}, ${cm(depthMm + 2)}, kSymmetricExtentDirection, kCutOperation)`);
    lines.push(`    skH${i}.Visible = False`);
    lines.push('');
  });

  bosses.forEach((b, i) => {
    const bLen = b.cylFit.length || 6;
    lines.push(`    ' Extruded Boss ${i + 1} (Dia ${b.cylFit.diameter.toFixed(2)} mm)`);
    lines.push(`    Dim skB${i} As PlanarSketch: Set skB${i} = cd.Sketches.Add(cd.WorkPlanes.AddByPlaneAndOffset(cd.WorkPlanes.Item(${planeNum}), ${cm(depthMm * 0.5)}))`);
    lines.push(`    Call skB${i}.SketchCircles.AddByCenterRadius(tg.CreatePoint2d(${cm(b.cylFit.cx)}, ${cm(b.cylFit.cy)}), ${cm(b.cylFit.radius)})`);
    lines.push(`    Dim profB${i} As Profile: Set profB${i} = skB${i}.Profiles.AddForSolid`);
    lines.push(`    Call cd.Features.ExtrudeFeatures.AddByDistanceExtent(profB${i}, ${cm(bLen)}, kPositiveExtentDirection, kJoinOperation)`);
    lines.push(`    skB${i}.Visible = False`);
    lines.push('');
  });

  lines.push('    doc.Update2');
  lines.push('    app.ActiveView.Fit');
  lines.push('    app.ActiveView.Update');
  lines.push('End Sub');
  return lines.join('\n') + '\n';
}
