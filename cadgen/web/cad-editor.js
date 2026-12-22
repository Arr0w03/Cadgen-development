/**
 * cad-editor.js
 * ====================================================================
 * Browser-native parametric + CSG CAD editing engine driven by chat.
 * Combines welded-vertex parametric deformation (zero mesh tearing),
 * exact Manifold-3D WASM solid booleans, and three-bvh-csg fallback.
 */

import * as THREE from 'three';
import { Brush, Evaluator, ADDITION, SUBTRACTION } from '/vendor/three-bvh-csg/index.module.js';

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
        { label: 'Fill inner bore', prompt: 'fill this inner bore' },
      ];
    }
    case 'hole': {
      const d = c ? c.diameter : 6;
      const bigger = round2(d + 2);
      return [
        { label: `Set hole Ø ${bigger} mm`, prompt: `set diameter to ${bigger} mm` },
        { label: 'Widen +1 mm', prompt: 'increase diameter by 1 mm' },
        { label: 'Shrink -1 mm', prompt: 'decrease diameter by 1 mm' },
        { label: 'Fill / remove hole', prompt: 'remove this hole' },
      ];
    }
    case 'outer_layer': {
      const d = c ? c.diameter : 40;
      const bigger = round2(d + 6);
      return [
        { label: `Set outer Ø ${bigger} mm`, prompt: `set outer diameter to ${bigger} mm` },
        { label: 'Height +4 mm', prompt: 'increase height by 4 mm' },
        { label: 'Wall +2 mm', prompt: 'increase wall thickness by 2 mm' },
        { label: 'Scale 1.15×', prompt: 'scale 1.15x' },
      ];
    }
    case 'boss': {
      const d = c ? c.diameter : 16;
      return [
        { label: `Boss Ø ${round2(d + 4)} mm`, prompt: `set diameter to ${round2(d + 4)} mm` },
        { label: 'Taller +5 mm', prompt: 'extrude +5 mm' },
        { label: 'Shorter -3 mm', prompt: 'push -3 mm' },
        { label: 'Remove boss', prompt: 'remove this boss' },
      ];
    }
    case 'top_face':
    case 'bottom_face':
    case 'step_face':
      return [
        { label: 'Extrude +4 mm', prompt: 'extrude +4 mm' },
        { label: 'Push -2 mm', prompt: 'push -2 mm' },
        { label: 'Cut 8 mm hole', prompt: 'cut an 8 mm hole on this face' },
        { label: 'Add 12 mm boss', prompt: 'add a 12 mm boss height 6 mm' },
      ];
    case 'side_face':
    case 'slot_wall':
      return [
        { label: 'Pull out +3 mm', prompt: 'extrude +3 mm' },
        { label: 'Push in -2 mm', prompt: 'push -2 mm' },
        { label: 'Offset +1 mm', prompt: 'offset +1 mm' },
      ];
    default:
      return [
        { label: 'Offset +1 mm', prompt: 'offset +1 mm' },
        { label: 'Offset -1 mm', prompt: 'offset -1 mm' },
        { label: 'Scale 1.1×', prompt: 'scale 1.1x' },
      ];
  }
}

/**
 * Deterministic natural-language parser for browser CAD editing.
 * Returns { ok, operations, reply, clientAction? }
 */
export function parseLocalChatCommand(rawText, seg, analysis) {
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

  // 1. Remove / fill selected feature (hole, inner bore, boss)
  if (/\b(remove|delete|fill|plug|close|erase)\b/.test(lower)) {
    if (seg && (seg.kind === 'inner_layer' || seg.kind === 'hole' || seg.kind === 'boss')) {
      return {
        ok: true,
        operations: [{ op: 'remove_feature', segId: seg.id }],
        reply: `Removing ${seg.name} via solid boolean…`,
      };
    }
    if (/\b(bore|inner|hole)\b/.test(lower)) {
      const target = (analysis?.segments || []).find((s) => s.kind === 'inner_layer' || s.kind === 'hole');
      if (target) {
        return {
          ok: true,
          operations: [{ op: 'remove_feature', segId: target.id }],
          reply: `Filling ${target.name} via solid boolean…`,
        };
      }
    }
  }

  // 2. Cut / drill / add hole
  if (/\b(cut|drill|add|make|punch|create)\b/.test(lower) && /\b(hole|bore)\b/.test(lower)) {
    const isRadius = /\bradius\b|\br\s*=/.test(lower);
    let dia = 8.0;
    const diaMatch = lower.match(/(\d*\.?\d+)\s*(?:mm)?\s*(?:dia|diameter|hole|bore)/) ||
                     lower.match(/(?:dia|diameter|ø)\s*(?:of|to|=|:)?\s*(\d*\.?\d+)/);
    if (diaMatch) {
      dia = parseFloat(diaMatch[1]);
    } else if (nums.length) {
      dia = isRadius ? nums[0] * 2 : nums[0];
    }
    const xyMatch = lower.match(/at\s*\(?\s*([-+]?\d*\.?\d+)\s*[, ]\s*([-+]?\d*\.?\d+)/);
    const x = xyMatch ? parseFloat(xyMatch[1]) : (seg?.center?.[analysis.otherAxes[0]] ?? 0);
    const y = xyMatch ? parseFloat(xyMatch[2]) : (seg?.center?.[analysis.otherAxes[1]] ?? 0);
    return {
      ok: true,
      operations: [{ op: 'add_hole', diameter: Math.max(0.5, dia), u: x, v: y, segId: seg?.id || null }],
      reply: `Cutting Ø ${dia.toFixed(2)} mm hole…`,
    };
  }

  // 3. Add boss / cylinder / pin
  if (/\b(add|create|extrude)\b/.test(lower) && /\b(boss|cylinder|pin|hub|stud)\b/.test(lower)) {
    const diaMatch = lower.match(/(?:dia|diameter|ø)?\s*(\d*\.?\d+)\s*(?:mm)?\s*(?:boss|cylinder|pin|hub|stud)/) ||
                     lower.match(/(?:dia|diameter)\s*(?:to|of|=)?\s*(\d*\.?\d+)/);
    const hMatch = lower.match(/(?:height|tall|thick|h)\s*(?:of|to|=|:)?\s*(\d*\.?\d+)/);
    const dia = diaMatch ? parseFloat(diaMatch[1]) : (nums[0] || 14);
    const h = hMatch ? parseFloat(hMatch[1]) : (nums[1] || 8);
    return {
      ok: true,
      operations: [{ op: 'add_boss', diameter: Math.max(1, dia), height: Math.max(0.5, h), segId: seg?.id || null }],
      reply: `Adding Ø ${dia.toFixed(2)} mm × ${h.toFixed(2)} mm boss…`,
    };
  }

  // 4. Cut pocket / slot
  if (/\b(cut|add|make)\b/.test(lower) && /\b(pocket|slot|groove|notch)\b/.test(lower)) {
    const w = nums[0] || 16;
    const d = nums[1] || (/\bslot\b/.test(lower) ? 6 : w);
    const depth = nums[2] || 4;
    return {
      ok: true,
      operations: [{ op: 'cut_pocket', width: w, depth2d: d, cutDepth: depth, segId: seg?.id || null }],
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
        let holeAx = ax;
        if (seg && seg.isPlane) {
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
        summaryLines.push(`Cut Ø ${op.diameter.toFixed(2)} mm through-hole at (${c3[holeOther[0]].toFixed(1)}, ${c3[holeOther[1]].toFixed(1)})`);
      } else if (op.op === 'add_boss') {
        const r = op.diameter / 2;
        const h = op.height;
        let bossAx = ax;
        let dirSign = 1;
        if (seg && seg.isPlane) {
          const an = seg.avgNormal.map(Math.abs);
          bossAx = an[0] > an[1] && an[0] > an[2] ? 0 : an[1] > an[2] ? 1 : 2;
          dirSign = seg.avgNormal[bossAx] >= 0 ? 1 : -1;
        }
        const bossOther = [0, 1, 2].filter((k) => k !== bossAx);
        const c3 = [0, 0, 0];
        c3[bossOther[0]] = seg ? seg.center[bossOther[0]] : 0;
        c3[bossOther[1]] = seg ? seg.center[bossOther[1]] : 0;
        const facePos = seg ? (dirSign > 0 ? seg.bounds[1][bossAx] : seg.bounds[0][bossAx]) : bMax[bossAx];
        c3[bossAx] = facePos + dirSign * (h * 0.5 - 0.1);
        try {
          activeGeo = await runManifoldBoolean(activeTopo, (w) => orientManifoldCylinder(w, h + 0.2, r, bossAx, c3), false);
        } catch (_) {
          const toolGeo = orientGeometryToAxis(new THREE.CylinderGeometry(r, r, h + 0.2, 48), bossAx, c3);
          activeGeo = runBvhCSGBoolean(activeGeo, toolGeo, false);
          toolGeo.dispose();
        }
        summaryLines.push(`Added Ø ${op.diameter.toFixed(2)} mm boss (height ${h.toFixed(2)} mm)`);
      } else if (op.op === 'cut_pocket') {
        let pAx = ax;
        let dirSign = 1;
        if (seg && seg.isPlane) {
          const an = seg.avgNormal.map(Math.abs);
          pAx = an[0] > an[1] && an[0] > an[2] ? 0 : an[1] > an[2] ? 1 : 2;
          dirSign = seg.avgNormal[pAx] >= 0 ? 1 : -1;
        }
        const pOther = [0, 1, 2].filter((k) => k !== pAx);
        const dims = [1, 1, 1];
        dims[pOther[0]] = op.width;
        dims[pOther[1]] = op.depth2d;
        dims[pAx] = op.cutDepth + 0.4;
        const c3 = [0, 0, 0];
        c3[pOther[0]] = seg ? seg.center[pOther[0]] : 0;
        c3[pOther[1]] = seg ? seg.center[pOther[1]] : 0;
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
        summaryLines.push(`Cut ${op.width.toFixed(1)} × ${op.depth2d.toFixed(1)} mm pocket (depth ${op.cutDepth.toFixed(1)} mm)`);
      } else if (op.op === 'remove_feature') {
        const target = seg;
        if (!target || !target.cylFit) {
          return { ok: false, error: 'Select a bore, inner layer, hole, or boss to remove/fill via boolean.' };
        }
        const c = target.cylFit;
        const isHole = c.facing < 0;
        // For splined/non-circular inner bores, find max radial extent so plug fills all teeth
        let maxR = c.radius;
        for (const vid of target.vertIds) {
          const du = activeTopo.vertCoords[vid * 3 + c.other[0]] - c.cx;
          const dv = activeTopo.vertCoords[vid * 3 + c.other[1]] - c.cy;
          const rr = Math.hypot(du, dv);
          if (rr > maxR) maxR = rr;
        }
        const r = (isHole ? maxR + 0.25 : c.radius + 0.25);
        const h = c.length + (isHole ? -0.02 : 0.4);
        const c3 = [...c.center3];
        try {
          activeGeo = await runManifoldBoolean(activeTopo, (w) => orientManifoldCylinder(w, Math.max(0.5, h), r, c.axis, c3), !isHole);
        } catch (_) {
          const toolGeo = orientGeometryToAxis(new THREE.CylinderGeometry(r, r, Math.max(0.5, h), 48), c.axis, c3);
          activeGeo = runBvhCSGBoolean(activeGeo, toolGeo, !isHole);
          toolGeo.dispose();
        }
        summaryLines.push(`${isHole ? 'Filled' : 'Removed'} ${target.name} (Ø ${(r * 2).toFixed(2)} mm)`);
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

  const lines = [
    'Option Explicit',
    '',
    `' ====================================================================`,
    `' Part ID: ${name} (Updated in CadGen Browser CAD Editor)`,
    `' Extents: ${size.x.toFixed(2)} x ${size.y.toFixed(2)} x ${size.z.toFixed(2)} mm`,
    `' Units: Inventor API uses cm (values below are mm / 10)`,
    `' ====================================================================`,
    '',
    'Public Sub Main()',
    '    Dim app As Inventor.Application: Set app = ThisApplication',
    '    Dim doc As PartDocument',
    '    Set doc = app.Documents.Add(kPartDocumentObject, "", True)',
    '    Dim cd As PartComponentDefinition: Set cd = doc.ComponentDefinition',
    '    Dim tg As TransientGeometry: Set tg = app.TransientGeometry',
    '',
  ];

  const axIdx = analysis?.axisIndex ?? 2;
  const depthMm = size.getComponent(axIdx) || 10;

  if (outer?.cylFit) {
    lines.push(`    ' Outer Layer (OD ${(outer.cylFit.diameter).toFixed(2)} mm, H ${depthMm.toFixed(2)} mm)`);
    lines.push('    Dim skBase As PlanarSketch: Set skBase = cd.Sketches.Add(cd.WorkPlanes.Item(3))');
    lines.push(`    Call skBase.SketchCircles.AddByCenterRadius(tg.CreatePoint2d(${cm(outer.cylFit.cx)}, ${cm(outer.cylFit.cy)}), ${cm(outer.cylFit.radius)})`);
    lines.push('    Dim profBase As Profile: Set profBase = skBase.Profiles.AddForSolid');
    lines.push(`    Call cd.Features.ExtrudeFeatures.AddByDistanceExtent(profBase, ${cm(depthMm)}, kSymmetricExtentDirection, kJoinOperation)`);
    lines.push('');
  } else {
    const o = analysis?.otherAxes || [0, 1];
    const hw = size.getComponent(o[0]) / 2;
    const hd = size.getComponent(o[1]) / 2;
    lines.push(`    ' Base Prism (${size.getComponent(o[0]).toFixed(2)} x ${size.getComponent(o[1]).toFixed(2)} x ${depthMm.toFixed(2)} mm)`);
    lines.push('    Dim skBase As PlanarSketch: Set skBase = cd.Sketches.Add(cd.WorkPlanes.Item(3))');
    lines.push(`    Call skBase.SketchLines.AddAsTwoPointRectangle(tg.CreatePoint2d(${cm(-hw)}, ${cm(-hd)}), tg.CreatePoint2d(${cm(hw)}, ${cm(hd)}))`);
    lines.push('    Dim profBase As Profile: Set profBase = skBase.Profiles.AddForSolid');
    lines.push(`    Call cd.Features.ExtrudeFeatures.AddByDistanceExtent(profBase, ${cm(depthMm)}, kSymmetricExtentDirection, kJoinOperation)`);
    lines.push('');
  }

  if (inner?.cylFit) {
    lines.push(`    ' Inner Layer Bore (ID ${(inner.cylFit.diameter).toFixed(2)} mm)`);
    lines.push('    Dim skInner As PlanarSketch: Set skInner = cd.Sketches.Add(cd.WorkPlanes.Item(3))');
    lines.push(`    Call skInner.SketchCircles.AddByCenterRadius(tg.CreatePoint2d(${cm(inner.cylFit.cx)}, ${cm(inner.cylFit.cy)}), ${cm(inner.cylFit.radius)})`);
    lines.push('    Dim profInner As Profile: Set profInner = skInner.Profiles.AddForSolid');
    lines.push(`    Call cd.Features.ExtrudeFeatures.AddByDistanceExtent(profInner, ${cm(depthMm + 2)}, kSymmetricExtentDirection, kCutOperation)`);
    lines.push('');
  }

  holes.forEach((h, i) => {
    lines.push(`    ' Hole ${i + 1} (Dia ${h.cylFit.diameter.toFixed(2)} mm)`);
    lines.push(`    Dim skH${i} As PlanarSketch: Set skH${i} = cd.Sketches.Add(cd.WorkPlanes.Item(3))`);
    lines.push(`    Call skH${i}.SketchCircles.AddByCenterRadius(tg.CreatePoint2d(${cm(h.cylFit.cx)}, ${cm(h.cylFit.cy)}), ${cm(h.cylFit.radius)})`);
    lines.push(`    Dim profH${i} As Profile: Set profH${i} = skH${i}.Profiles.AddForSolid`);
    lines.push(`    Call cd.Features.ExtrudeFeatures.AddByDistanceExtent(profH${i}, ${cm(depthMm + 2)}, kSymmetricExtentDirection, kCutOperation)`);
    lines.push('');
  });

  lines.push('    doc.Update');
  lines.push('    app.ActiveView.Fit');
  lines.push('End Sub');
  return lines.join('\n') + '\n';
}
