/**
 * cad-engine.js
 * ====================================================================
 * Browser-native STL topology welding, BVH-accelerated raycasting,
 * CAD feature & layer segmentation (planes, inner/outer rings, holes,
 * bosses, steps, fillets), and 3D hover/selection highlight overlays.
 */

import * as THREE from 'three';
import {
  computeBoundsTree,
  disposeBoundsTree,
  acceleratedRaycast,
} from '/vendor/three-mesh-bvh/index.module.js';

let bvhPatched = false;
export function ensureBVHPatched() {
  if (bvhPatched) return;
  THREE.BufferGeometry.prototype.computeBoundsTree = computeBoundsTree;
  THREE.BufferGeometry.prototype.disposeBoundsTree = disposeBoundsTree;
  THREE.Mesh.prototype.raycast = acceleratedRaycast;
  bvhPatched = true;
}

const LAYER_PALETTE = [
  '#e4e4e7', // zinc 200
  '#a1a1aa', // zinc 400
  '#cbd5e1', // slate 300
  '#94a3b8', // slate 400
  '#71717a', // zinc 500
  '#93c5fd', // soft titanium blue accent
  '#d4d4d8', // zinc 300
  '#64748b', // slate 500
];

function kasaCircle2D(pts2) {
  const n = pts2.length;
  if (n < 6) return null;
  let sx = 0, sy = 0, sx2 = 0, sy2 = 0, sxy = 0, sx3 = 0, sy3 = 0, sxy2 = 0, sx2y = 0;
  for (let i = 0; i < n; i++) {
    const x = pts2[i][0], y = pts2[i][1];
    const x2 = x * x, y2 = y * y;
    sx += x; sy += y;
    sx2 += x2; sy2 += y2; sxy += x * y;
    sx3 += x2 * x; sy3 += y2 * y;
    sxy2 += x * y2; sx2y += x2 * y;
  }
  const a11 = 2 * (sx2 - (sx * sx) / n);
  const a12 = 2 * (sxy - (sx * sy) / n);
  const a22 = 2 * (sy2 - (sy * sy) / n);
  const det = a11 * a22 - a12 * a12;
  if (Math.abs(det) < 1e-10) return null;

  const rhs1 = sx3 + sxy2 - (sx * (sx2 + sy2)) / n;
  const rhs2 = sx2y + sy3 - (sy * (sx2 + sy2)) / n;
  const cx = (rhs1 * a22 - rhs2 * a12) / det;
  const cy = (a11 * rhs2 - a12 * rhs1) / det;
  if (!Number.isFinite(cx) || !Number.isFinite(cy)) return null;

  let rSum = 0;
  const radii = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const r = Math.hypot(pts2[i][0] - cx, pts2[i][1] - cy);
    radii[i] = r;
    rSum += r;
  }
  const rMean = rSum / n;
  if (rMean < 1e-4) return null;

  let err2 = 0;
  for (let i = 0; i < n; i++) {
    const d = radii[i] - rMean;
    err2 += d * d;
  }
  const residual = Math.sqrt(err2 / n);

  // Compute angular coverage around circle center
  const angles = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    angles[i] = Math.atan2(pts2[i][1] - cy, pts2[i][0] - cx);
  }
  angles.sort();
  let maxGap = (angles[0] + Math.PI * 2) - angles[n - 1];
  for (let i = 1; i < n; i++) {
    const gap = angles[i] - angles[i - 1];
    if (gap > maxGap) maxGap = gap;
  }
  const sweepDeg = ((Math.PI * 2 - maxGap) * 180) / Math.PI;

  return { cx, cy, radius: rMean, residual, sweepDeg };
}

/**
 * Convert indexed or non-indexed BufferGeometry into welded topology.
 */
export function buildMeshTopology(geometry) {
  const pos = geometry.getAttribute('position');
  const idxAttr = geometry.getIndex();
  const numTris = idxAttr ? Math.floor(idxAttr.count / 3) : Math.floor(pos.count / 3);

  geometry.computeBoundingBox();
  const bb = geometry.boundingBox;
  const size = new THREE.Vector3();
  bb.getSize(size);
  const span = Math.max(size.x, size.y, size.z, 1e-3);
  const weldEps = Math.max(1e-5, span * 2e-4);
  const invEps = 1 / weldEps;

  const vertMap = new Map();
  const vertCoordsList = [];
  const vertToCorners = [];
  const vertToTris = [];
  const cornerToVert = new Uint32Array(numTris * 3);
  const triRawIdx = new Uint32Array(numTris * 3);

  const triNormals = new Float32Array(numTris * 3);
  const triCenters = new Float32Array(numTris * 3);
  const triAreas = new Float32Array(numTris);

  const pA = new THREE.Vector3();
  const pB = new THREE.Vector3();
  const pC = new THREE.Vector3();
  const e1 = new THREE.Vector3();
  const e2 = new THREE.Vector3();
  const nrm = new THREE.Vector3();

  const getVertId = (rawIdx, triIdx, cornerOffset) => {
    const x = pos.getX(rawIdx);
    const y = pos.getY(rawIdx);
    const z = pos.getZ(rawIdx);
    const kx = Math.round(x * invEps);
    const ky = Math.round(y * invEps);
    const kz = Math.round(z * invEps);
    let vid;
    const weld2 = weldEps * weldEps * 1.5;
    // Check current and immediate neighbor buckets so boundary rounding never breaks edge sharing
    outer: for (let dx = -1; dx <= 1; dx++) {
      for (let dy = -1; dy <= 1; dy++) {
        for (let dz = -1; dz <= 1; dz++) {
          const cand = vertMap.get(`${kx + dx},${ky + dy},${kz + dz}`);
          if (cand !== undefined) {
            const ddx = vertCoordsList[cand * 3] - x;
            const ddy = vertCoordsList[cand * 3 + 1] - y;
            const ddz = vertCoordsList[cand * 3 + 2] - z;
            if (ddx * ddx + ddy * ddy + ddz * ddz <= weld2) {
              vid = cand;
              break outer;
            }
          }
        }
      }
    }
    if (vid === undefined) {
      vid = vertCoordsList.length / 3;
      vertMap.set(`${kx},${ky},${kz}`, vid);
      vertCoordsList.push(x, y, z);
      vertToCorners.push([]);
      vertToTris.push([]);
    }
    vertToCorners[vid].push(rawIdx);
    vertToTris[vid].push(triIdx);
    cornerToVert[triIdx * 3 + cornerOffset] = vid;
    return vid;
  };

  const edgeMap = new Map();
  const addEdge = (u, v, tri) => {
    if (u === v) return;
    const a = u < v ? u : v;
    const b = u < v ? v : u;
    const key = a * 4294967296 + b;
    let list = edgeMap.get(key);
    if (!list) {
      edgeMap.set(key, [tri]);
    } else {
      list.push(tri);
    }
  };

  for (let t = 0; t < numTris; t++) {
    const i0 = idxAttr ? idxAttr.getX(t * 3) : t * 3;
    const i1 = idxAttr ? idxAttr.getX(t * 3 + 1) : t * 3 + 1;
    const i2 = idxAttr ? idxAttr.getX(t * 3 + 2) : t * 3 + 2;
    triRawIdx[t * 3] = i0;
    triRawIdx[t * 3 + 1] = i1;
    triRawIdx[t * 3 + 2] = i2;

    const v0 = getVertId(i0, t, 0);
    const v1 = getVertId(i1, t, 1);
    const v2 = getVertId(i2, t, 2);

    pA.fromBufferAttribute(pos, i0);
    pB.fromBufferAttribute(pos, i1);
    pC.fromBufferAttribute(pos, i2);

    e1.subVectors(pB, pA);
    e2.subVectors(pC, pA);
    nrm.crossVectors(e1, e2);
    const area2 = nrm.length();
    const area = area2 * 0.5;
    if (area2 > 1e-12) nrm.divideScalar(area2);
    else nrm.set(0, 0, 1);

    triAreas[t] = area;
    triNormals[t * 3] = nrm.x;
    triNormals[t * 3 + 1] = nrm.y;
    triNormals[t * 3 + 2] = nrm.z;

    triCenters[t * 3] = (pA.x + pB.x + pC.x) / 3;
    triCenters[t * 3 + 1] = (pA.y + pB.y + pC.y) / 3;
    triCenters[t * 3 + 2] = (pA.z + pB.z + pC.z) / 3;

    addEdge(v0, v1, t);
    addEdge(v1, v2, t);
    addEdge(v2, v0, t);
  }

  const triNeighbors = Array.from({ length: numTris }, () => []);
  for (const tris of edgeMap.values()) {
    if (tris.length === 2) {
      const a = tris[0], b = tris[1];
      const dot = Math.max(
        -1,
        Math.min(
          1,
          triNormals[a * 3] * triNormals[b * 3] +
            triNormals[a * 3 + 1] * triNormals[b * 3 + 1] +
            triNormals[a * 3 + 2] * triNormals[b * 3 + 2]
        )
      );
      const angDeg = (Math.acos(dot) * 180) / Math.PI;
      triNeighbors[a].push({ tri: b, angDeg });
      triNeighbors[b].push({ tri: a, angDeg });
    }
  }

  return {
    geometry,
    numTris,
    numVerts: vertCoordsList.length / 3,
    span,
    size,
    bounds: bb.clone(),
    weldEps,
    vertCoords: new Float32Array(vertCoordsList),
    vertToCorners,
    vertToTris,
    cornerToVert,
    triRawIdx,
    triNormals,
    triCenters,
    triAreas,
    triNeighbors,
    edgeMap,
  };
}

function detectDominantAxis(topo) {
  const { numTris, triNormals, triAreas } = topo;
  const axialArea = [0, 0, 0];
  for (let t = 0; t < numTris; t++) {
    const a = triAreas[t];
    const nx = Math.abs(triNormals[t * 3]);
    const ny = Math.abs(triNormals[t * 3 + 1]);
    const nz = Math.abs(triNormals[t * 3 + 2]);
    if (nx > 0.94) axialArea[0] += a;
    if (ny > 0.94) axialArea[1] += a;
    if (nz > 0.94) axialArea[2] += a;
  }
  let best = 2;
  if (axialArea[1] > axialArea[best]) best = 1;
  if (axialArea[0] > axialArea[best]) best = 0;
  // If no strong planar cap, pick axis perpendicular to dominant cylindrical normals
  if (axialArea[best] < 1e-4) {
    const normSpread = [0, 0, 0];
    for (let t = 0; t < numTris; t++) {
      const a = triAreas[t];
      normSpread[0] += Math.abs(triNormals[t * 3]) * a;
      normSpread[1] += Math.abs(triNormals[t * 3 + 1]) * a;
      normSpread[2] += Math.abs(triNormals[t * 3 + 2]) * a;
    }
    best = normSpread[0] <= normSpread[1] && normSpread[0] <= normSpread[2] ? 0
      : normSpread[1] <= normSpread[2] ? 1 : 2;
  }
  return best;
}

/**
 * Segment mesh triangles into semantic CAD features & layers.
 */
export function segmentSTLFeatures(topo, serverTree = null) {
  const {
    numTris,
    span,
    bounds,
    triNormals,
    triCenters,
    triAreas,
    triNeighbors,
    cornerToVert,
  } = topo;

  if (!numTris) {
    return { axisIndex: 2, segments: [], faceToSegment: new Int32Array(0), treeLinks: new Map() };
  }

  const axisIndex = detectDominantAxis(topo);
  const other = [0, 1, 2].filter((i) => i !== axisIndex);
  const creaseDeg = 22.0;

  // Pass 1: Connected components & dihedral crease region growing
  const visited = new Uint8Array(numTris);
  const rawPatches = [];

  for (let start = 0; start < numTris; start++) {
    if (visited[start]) continue;
    const queue = [start];
    visited[start] = 1;
    let qHead = 0;
    while (qHead < queue.length) {
      const cur = queue[qHead++];
      const nbrs = triNeighbors[cur];
      for (let i = 0; i < nbrs.length; i++) {
        const nb = nbrs[i];
        if (!visited[nb.tri] && nb.angDeg < creaseDeg) {
          visited[nb.tri] = 1;
          queue.push(nb.tri);
        }
      }
    }
    rawPatches.push(queue);
  }

  // Pass 2: Split mixed smooth patches (e.g. smooth/torus rings with inner+outer+caps)
  const refinedPatches = [];
  const meshCenter = new THREE.Vector3();
  bounds.getCenter(meshCenter);

  for (const patch of rawPatches) {
    if (patch.length < 16) {
      refinedPatches.push(patch);
      continue;
    }

    // Check if patch mixes top/bottom axial caps and inward/outward radial walls
    let nTop = 0, nBot = 0, nIn = 0, nOut = 0;
    const zones = new Uint8Array(patch.length); // 1=top, 2=bot, 3=inner, 4=outer, 0=other
    for (let i = 0; i < patch.length; i++) {
      const t = patch[i];
      const nAx = triNormals[t * 3 + axisIndex];
      if (nAx > 0.62) {
        zones[i] = 1; nTop++;
      } else if (nAx < -0.62) {
        zones[i] = 2; nBot++;
      } else {
        const du = triCenters[t * 3 + other[0]] - meshCenter.getComponent(other[0]);
        const dv = triCenters[t * 3 + other[1]] - meshCenter.getComponent(other[1]);
        const r = Math.hypot(du, dv);
        if (r > span * 0.03) {
          const nu = triNormals[t * 3 + other[0]];
          const nv = triNormals[t * 3 + other[1]];
          const dot = (du * nu + dv * nv) / r;
          if (dot < -0.22) { zones[i] = 3; nIn++; }
          else if (dot > 0.22) { zones[i] = 4; nOut++; }
        }
      }
    }

    const distinctMajorZones =
      (nTop >= 4 ? 1 : 0) + (nBot >= 4 ? 1 : 0) + (nIn >= 6 ? 1 : 0) + (nOut >= 6 ? 1 : 0);

    if (distinctMajorZones >= 2 && ((nIn >= 6 && nOut >= 6) || (nTop >= 6 && (nIn >= 6 || nOut >= 6)))) {
      const buckets = new Map();
      for (let i = 0; i < patch.length; i++) {
        const z = zones[i] || (nOut >= nIn ? 4 : 3);
        if (!buckets.has(z)) buckets.set(z, []);
        buckets.get(z).push(patch[i]);
      }
      for (const b of buckets.values()) {
        if (b.length >= 3) refinedPatches.push(b);
        else refinedPatches[refinedPatches.length - 1]?.push(...b);
      }
    } else {
      refinedPatches.push(patch);
    }
  }

  // Merge only genuine tiny/degenerate slivers (< minPatchArea) into a smoothly adjacent neighbor
  let totalArea = 0;
  for (let t = 0; t < numTris; t++) totalArea += triAreas[t];
  const minPatchArea = Math.max(0.25, totalArea * 0.0005);
  const patchArea = (p) => {
    let a = 0;
    for (let i = 0; i < p.length; i++) a += triAreas[p[i]];
    return a;
  };

  const patchOfTri = new Int32Array(numTris).fill(-1);
  refinedPatches.forEach((p, idx) => {
    for (let i = 0; i < p.length; i++) patchOfTri[p[i]] = idx;
  });

  const isMajor = refinedPatches.map((p) => patchArea(p) >= minPatchArea);
  for (let pi = 0; pi < refinedPatches.length; pi++) {
    const p = refinedPatches[pi];
    if (isMajor[pi] || !p.length) continue;
    let bestTarget = -1, bestAng = 45;
    for (const t of p) {
      for (const nb of triNeighbors[t]) {
        const np = patchOfTri[nb.tri];
        if (np !== pi && np >= 0 && isMajor[np] && nb.angDeg < bestAng) {
          bestAng = nb.angDeg;
          bestTarget = np;
        }
      }
    }
    if (bestTarget >= 0) {
      refinedPatches[bestTarget].push(...p);
      for (const t of p) patchOfTri[t] = bestTarget;
      refinedPatches[pi] = [];
    }
  }
  const finalPatches = [];
  for (const p of refinedPatches) {
    if (p.length > 0 && patchArea(p) >= minPatchArea * 0.25) finalPatches.push(p);
  }

  // Pass 3: Fit primitives & classify each patch
  const segments = [];
  const meshMin = bounds.min.toArray();
  const meshMax = bounds.max.toArray();
  const tolZ = Math.max(0.08, span * 0.008);

  for (let idx = 0; idx < finalPatches.length; idx++) {
    const tris = finalPatches[idx];
    const vertSet = new Set();
    let area = 0;
    let cx = 0, cy = 0, cz = 0;
    let nx = 0, ny = 0, nz = 0;
    const minB = [Infinity, Infinity, Infinity];
    const maxB = [-Infinity, -Infinity, -Infinity];

    for (let i = 0; i < tris.length; i++) {
      const t = tris[i];
      const a = Math.max(triAreas[t], 1e-9);
      area += a;
      const tx = triCenters[t * 3];
      const ty = triCenters[t * 3 + 1];
      const tz = triCenters[t * 3 + 2];
      cx += tx * a; cy += ty * a; cz += tz * a;
      nx += triNormals[t * 3] * a;
      ny += triNormals[t * 3 + 1] * a;
      nz += triNormals[t * 3 + 2] * a;

      for (let k = 0; k < 3; k++) {
        const vid = cornerToVert[t * 3 + k];
        vertSet.add(vid);
        const vx = topo.vertCoords[vid * 3];
        const vy = topo.vertCoords[vid * 3 + 1];
        const vz = topo.vertCoords[vid * 3 + 2];
        if (vx < minB[0]) minB[0] = vx; if (vx > maxB[0]) maxB[0] = vx;
        if (vy < minB[1]) minB[1] = vy; if (vy > maxB[1]) maxB[1] = vy;
        if (vz < minB[2]) minB[2] = vz; if (vz > maxB[2]) maxB[2] = vz;
      }
    }

    cx /= area; cy /= area; cz /= area;
    const nLen = Math.hypot(nx, ny, nz) || 1;
    nx /= nLen; ny /= nLen; nz /= nLen;
    const avgNormal = [nx, ny, nz];

    // Check planar consistency
    let dotSum = 0;
    const d0 = cx * nx + cy * ny + cz * nz;
    let planeErr2 = 0;
    for (let i = 0; i < tris.length; i++) {
      const t = tris[i];
      const a = Math.max(triAreas[t], 1e-9);
      const d = triNormals[t * 3] * nx + triNormals[t * 3 + 1] * ny + triNormals[t * 3 + 2] * nz;
      dotSum += d * a;
      const dist = triCenters[t * 3] * nx + triCenters[t * 3 + 1] * ny + triCenters[t * 3 + 2] * nz - d0;
      planeErr2 += dist * dist * a;
    }
    const normalConsistency = dotSum / area;
    const planeRms = Math.sqrt(planeErr2 / area);
    const isPlane = normalConsistency > 0.965 && planeRms < Math.max(0.06, span * 0.008);

    // Check cylindrical fit across dominant axis (and other axes if non-planar)
    let cylFit = null;
    if (!isPlane) {
      const candAxes = [axisIndex, ...other];
      for (const ax of candAxes) {
        const o = [0, 1, 2].filter((k) => k !== ax);
        // Check if normals are largely perpendicular to candidate axis
        let perpWeight = 0;
        for (let i = 0; i < tris.length; i++) {
          const t = tris[i];
          const na = Math.abs(triNormals[t * 3 + ax]);
          perpWeight += (1 - na) * triAreas[t];
        }
        if (perpWeight / area < 0.72) continue;

        const pts2 = [];
        for (const vid of vertSet) {
          pts2.push([topo.vertCoords[vid * 3 + o[0]], topo.vertCoords[vid * 3 + o[1]]]);
        }
        const fit = kasaCircle2D(pts2);
        if (fit && fit.residual < Math.max(0.15, fit.radius * 0.09) && fit.sweepDeg >= 55) {
          // Determine inward (concave) vs outward (convex)
          let facingSum = 0;
          for (let i = 0; i < tris.length; i++) {
            const t = tris[i];
            const du = triCenters[t * 3 + o[0]] - fit.cx;
            const dv = triCenters[t * 3 + o[1]] - fit.cy;
            const rl = Math.hypot(du, dv) || 1;
            const nu = triNormals[t * 3 + o[0]];
            const nv = triNormals[t * 3 + o[1]];
            facingSum += ((du * nu + dv * nv) / rl) * triAreas[t];
          }
          const facing = facingSum / area;
          const length = maxB[ax] - minB[ax];
          const center3 = [0, 0, 0];
          center3[o[0]] = fit.cx;
          center3[o[1]] = fit.cy;
          center3[ax] = 0.5 * (minB[ax] + maxB[ax]);
          cylFit = {
            axis: ax,
            other: o,
            cx: fit.cx,
            cy: fit.cy,
            center3,
            radius: fit.radius,
            diameter: fit.radius * 2,
            length,
            residual: fit.residual,
            sweepDeg: fit.sweepDeg,
            facing, // <0 concave (inner bore / hole), >0 convex (outer wall / boss)
          };
          break;
        }
      }
    }

    // Also measure radial facing if non-planar, non-cylindrical (e.g. keyed bore, torus inner layer)
    let radialFacing = 0;
    let avgRadiusFromCenter = 0;
    for (let i = 0; i < tris.length; i++) {
      const t = tris[i];
      const du = triCenters[t * 3 + other[0]] - meshCenter.getComponent(other[0]);
      const dv = triCenters[t * 3 + other[1]] - meshCenter.getComponent(other[1]);
      const r = Math.hypot(du, dv);
      avgRadiusFromCenter += r * triAreas[t];
      if (r > 1e-4) {
        const dot = (du * triNormals[t * 3 + other[0]] + dv * triNormals[t * 3 + other[1]]) / r;
        radialFacing += dot * triAreas[t];
      }
    }
    radialFacing /= area;
    avgRadiusFromCenter /= area;

    segments.push({
      rawIdx: idx,
      triIndices: new Int32Array(tris),
      vertIds: Array.from(vertSet),
      bounds: [minB, maxB],
      center: [cx, cy, cz],
      area,
      avgNormal,
      isPlane,
      cylFit,
      radialFacing,
      avgRadiusFromCenter,
      extents: [maxB[0] - minB[0], maxB[1] - minB[1], maxB[2] - minB[2]],
    });
  }

  // Merge co-axial cylindrical patches AND multi-facet inner/outer spline or polygon loops
  const mergedSegments = [];
  const usedSeg = new Uint8Array(segments.length);

  const combineGroup = (group) => {
    const base = group[0];
    if (group.length === 1) return base;
    const trisList = [];
    const vertSet = new Set();
    let area = 0;
    let cx = 0, cy = 0, cz = 0;
    let nx = 0, ny = 0, nz = 0;
    let radFacing = 0, rSum = 0;
    const minB = [Infinity, Infinity, Infinity];
    const maxB = [-Infinity, -Infinity, -Infinity];
    let allCyl = true;
    for (const s of group) {
      if (!s.cylFit) allCyl = false;
      for (let k = 0; k < s.triIndices.length; k++) trisList.push(s.triIndices[k]);
      for (const vid of s.vertIds) vertSet.add(vid);
      const a = Math.max(s.area, 1e-6);
      area += a;
      cx += s.center[0] * a; cy += s.center[1] * a; cz += s.center[2] * a;
      nx += s.avgNormal[0] * a; ny += s.avgNormal[1] * a; nz += s.avgNormal[2] * a;
      radFacing += s.radialFacing * a;
      rSum += s.avgRadiusFromCenter * a;
      for (let ax = 0; ax < 3; ax++) {
        if (s.bounds[0][ax] < minB[ax]) minB[ax] = s.bounds[0][ax];
        if (s.bounds[1][ax] > maxB[ax]) maxB[ax] = s.bounds[1][ax];
      }
    }
    const nLen = Math.hypot(nx, ny, nz) || 1;
    const out = {
      ...base,
      triIndices: new Int32Array(trisList),
      vertIds: Array.from(vertSet),
      bounds: [minB, maxB],
      center: [cx / area, cy / area, cz / area],
      area,
      avgNormal: [nx / nLen, ny / nLen, nz / nLen],
      radialFacing: radFacing / area,
      avgRadiusFromCenter: rSum / area,
      extents: [maxB[0] - minB[0], maxB[1] - minB[1], maxB[2] - minB[2]],
      isPlane: false,
      subPatches: group.map(g => ({ rawIdx: g.rawIdx, triIndices: g.triIndices, vertIds: g.vertIds, area: g.area, center: g.center })),
    };
    if (allCyl && base.cylFit) {
      out.cylFit = {
        ...base.cylFit,
        length: maxB[base.cylFit.axis] - minB[base.cylFit.axis],
        center3: [...base.cylFit.center3],
      };
      out.cylFit.center3[base.cylFit.axis] = 0.5 * (minB[base.cylFit.axis] + maxB[base.cylFit.axis]);
    } else {
      out.cylFit = null;
    }
    return out;
  };

  // 3A. Merge co-axial cylindrical patches
  for (let i = 0; i < segments.length; i++) {
    if (usedSeg[i]) continue;
    const base = segments[i];
    const group = [base];
    usedSeg[i] = 1;
    if (base.cylFit) {
      for (let j = i + 1; j < segments.length; j++) {
        if (usedSeg[j]) continue;
        const cand = segments[j];
        if (!cand.cylFit) continue;
        const c1 = base.cylFit, c2 = cand.cylFit;
        if (c1.axis !== c2.axis || Math.sign(c1.facing) !== Math.sign(c2.facing)) continue;
        const cDist = Math.hypot(c1.cx - c2.cx, c1.cy - c2.cy);
        const rDiff = Math.abs(c1.radius - c2.radius);
        if (cDist < Math.max(0.5, c1.radius * 0.08) && rDiff < Math.max(0.35, c1.radius * 0.06)) {
          usedSeg[j] = 1;
          group.push(cand);
        }
      }
    }
    mergedSegments.push(combineGroup(group));
  }

  // 3B. Merge multi-facet spline/gear/polygonal loops (e.g. toothed inner bore or outer gear teeth)
  // Build shared-vertex adjacency between segments to find connected non-cap facet rings
  const segAdj = Array.from({ length: mergedSegments.length }, () => new Set());
  const vertToSegs = new Map();
  mergedSegments.forEach((s, si) => {
    for (const vid of s.vertIds) {
      let arr = vertToSegs.get(vid);
      if (!arr) { arr = []; vertToSegs.set(vid, arr); }
      arr.push(si);
    }
  });
  for (const arr of vertToSegs.values()) {
    if (arr.length >= 2 && arr.length <= 6) {
      for (let a = 0; a < arr.length; a++) {
        for (let b = a + 1; b < arr.length; b++) {
          segAdj[arr[a]].add(arr[b]);
          segAdj[arr[b]].add(arr[a]);
        }
      }
    }
  }

  const maxCylOuter = mergedSegments
    .filter(s => s.cylFit && s.cylFit.facing > 0.25)
    .reduce((m, s) => Math.max(m, s.cylFit.radius), 0) ||
    Math.max(topo.size.getComponent(other[0]), topo.size.getComponent(other[1])) * 0.5;

  const isWallFacet = (s) => !s.cylFit && Math.abs(s.avgNormal[axisIndex]) < 0.78;
  const visitedWall = new Uint8Array(mergedSegments.length);
  const groupedSegments = [];

  for (let i = 0; i < mergedSegments.length; i++) {
    if (visitedWall[i]) continue;
    const seed = mergedSegments[i];
    if (!isWallFacet(seed)) {
      visitedWall[i] = 1;
      groupedSegments.push(seed);
      continue;
    }

    // Flood-fill connected non-cap wall facets with matching axial span & radial orientation
    const q = [i];
    visitedWall[i] = 1;
    const z0 = seed.bounds[0][axisIndex], z1 = seed.bounds[1][axisIndex];
    const zTol = Math.max(1.0, (z1 - z0) * 0.25);
    const isSeedInward = seed.radialFacing < 0;
    for (let h = 0; h < q.length; h++) {
      const cur = q[h];
      for (const nb of segAdj[cur]) {
        if (visitedWall[nb]) continue;
        const cs = mergedSegments[nb];
        if (!isWallFacet(cs)) continue;
        if ((cs.radialFacing < 0) !== isSeedInward) continue;
        if (Math.abs(cs.bounds[0][axisIndex] - z0) > zTol || Math.abs(cs.bounds[1][axisIndex] - z1) > zTol) continue;
        visitedWall[nb] = 1;
        q.push(nb);
      }
    }

    if (q.length >= 4) {
      const grp = q.map(idx => mergedSegments[idx]);
      const combined = combineGroup(grp);
      combined.isSplineLoop = true;
      combined.facetCount = q.length;
      groupedSegments.push(combined);
    } else {
      for (const idx of q) groupedSegments.push(mergedSegments[idx]);
    }
  }

  segments.length = 0;
  segments.push(...groupedSegments);

  // Pass 4: Assign semantic CAD roles & labels relative to whole part
  const cylOuters = segments.filter((s) => s.cylFit && s.cylFit.facing > 0.25);
  const maxOuterRadius = cylOuters.reduce((m, s) => Math.max(m, s.cylFit.radius), 0) ||
    Math.max(topo.size.getComponent(other[0]), topo.size.getComponent(other[1])) * 0.5;

  const cylInners = segments.filter((s) => s.cylFit && s.cylFit.facing < -0.25);
  const maxInnerSpan = cylInners.reduce((m, s) => Math.max(m, s.cylFit.radius * s.cylFit.length), 0);

  let holeIdx = 0;
  let bossIdx = 0;
  let innerIdx = 0;
  let outerIdx = 0;
  let stepIdx = 0;
  let sideIdx = 0;
  let blendIdx = 0;

  for (const seg of segments) {
    const nAx = seg.avgNormal[axisIndex];
    const axCenterDist = Math.hypot(
      (seg.cylFit ? seg.cylFit.cx : seg.center[other[0]]) - meshCenter.getComponent(other[0]),
      (seg.cylFit ? seg.cylFit.cy : seg.center[other[1]]) - meshCenter.getComponent(other[1])
    );

    if (seg.cylFit) {
      const c = seg.cylFit;
      const cAxDist = Math.hypot(
        c.cx - meshCenter.getComponent(c.other[0]),
        c.cy - meshCenter.getComponent(c.other[1])
      );
      const isCenteredOnOwnAxis = c.axis === axisIndex && cAxDist < Math.max(span * 0.08, c.radius * 0.35);
      if (c.facing < -0.2) {
        if (isCenteredOnOwnAxis || (c.axis === axisIndex && c.radius * c.length >= maxInnerSpan * 0.9 && cAxDist < span * 0.2)) {
          innerIdx++;
          seg.kind = 'inner_layer';
          seg.name = innerIdx === 1 ? 'Inner Layer' : `Inner Layer ${innerIdx}`;
          seg.subtitle = `Cylindrical bore · Ø ${c.diameter.toFixed(2)} mm`;
          seg.priority = 1;
        } else {
          holeIdx++;
          seg.kind = 'hole';
          seg.name = c.axis !== axisIndex ? `Cross Bore ${holeIdx}` : `Hole ${holeIdx}`;
          seg.subtitle = `Bore · Ø ${c.diameter.toFixed(2)} mm · Depth ${c.length.toFixed(1)} mm`;
          seg.priority = 2;
        }
        seg.editableParams = {
          diameter: round2(c.diameter),
          radius: round2(c.radius),
          length: round2(c.length),
          wall_to_outer: round2(Math.max(0, maxOuterRadius - c.radius)),
        };
      } else {
        if (isCenteredOnOwnAxis || c.radius >= maxOuterRadius * 0.65) {
          outerIdx++;
          seg.kind = 'outer_layer';
          const isFlange = c.radius >= maxOuterRadius * 0.92 && c.length < (meshMax[axisIndex] - meshMin[axisIndex]) * 0.85;
          seg.name = isFlange ? 'Outer Flange' : (outerIdx === 1 ? 'Outer Layer' : `Outer Layer ${outerIdx}`);
          seg.subtitle = `Outer wall · Ø ${c.diameter.toFixed(2)} mm · H ${c.length.toFixed(1)} mm`;
          seg.priority = 3;
        } else {
          bossIdx++;
          seg.kind = 'boss';
          seg.name = `Boss ${bossIdx}`;
          seg.subtitle = `Protrusion · Ø ${c.diameter.toFixed(2)} mm · H ${c.length.toFixed(1)} mm`;
          seg.priority = 4;
        }
        seg.editableParams = {
          diameter: round2(c.diameter),
          radius: round2(c.radius),
          height: round2(c.length),
        };
      }
    } else if (seg.isPlane) {
      if (nAx > 0.85) {
        if (seg.bounds[1][axisIndex] >= meshMax[axisIndex] - tolZ) {
          seg.kind = 'top_face';
          seg.name = 'Top Face';
          seg.subtitle = `Planar cap · ${seg.extents[other[0]].toFixed(1)} × ${seg.extents[other[1]].toFixed(1)} mm`;
          seg.priority = 5;
        } else {
          stepIdx++;
          seg.kind = 'step_face';
          seg.name = `Step / Shoulder ${stepIdx}`;
          seg.subtitle = `Recessed ledge · Z=${seg.center[axisIndex].toFixed(2)} mm`;
          seg.priority = 4;
        }
        seg.editableParams = {
          elevation: round2(seg.center[axisIndex]),
          area_mm2: round2(seg.area),
        };
      } else if (nAx < -0.85) {
        if (seg.bounds[0][axisIndex] <= meshMin[axisIndex] + tolZ) {
          seg.kind = 'bottom_face';
          seg.name = 'Bottom Face';
          seg.subtitle = `Base cap · ${seg.extents[other[0]].toFixed(1)} × ${seg.extents[other[1]].toFixed(1)} mm`;
          seg.priority = 6;
        } else {
          stepIdx++;
          seg.kind = 'step_face';
          seg.name = `Underside Step ${stepIdx}`;
          seg.subtitle = `Overhang face · Z=${seg.center[axisIndex].toFixed(2)} mm`;
          seg.priority = 5;
        }
        seg.editableParams = {
          elevation: round2(seg.center[axisIndex]),
          area_mm2: round2(seg.area),
        };
      } else {
        sideIdx++;
        const isInterior = seg.radialFacing < -0.2;
        seg.kind = isInterior ? 'slot_wall' : 'side_face';
        seg.name = isInterior ? `Inner Wall ${sideIdx}` : `Side Face ${sideIdx}`;
        seg.subtitle = `${isInterior ? 'Internal cavity wall' : 'Outer side face'} · ${seg.area.toFixed(0)} mm²`;
        seg.priority = isInterior ? 2 : 7;
        seg.editableParams = {
          area_mm2: round2(seg.area),
        };
      }
    } else if (seg.radialFacing < -0.25 && (axCenterDist < span * 0.35 || seg.isSplineLoop)) {
      innerIdx++;
      seg.kind = 'inner_layer';
      seg.name = innerIdx === 1 ? 'Inner Layer' : `Inner Layer ${innerIdx}`;
      const approxDia = seg.avgRadiusFromCenter * 2;
      seg.subtitle = seg.isSplineLoop
        ? `Inner spline / profile (${seg.facetCount} faces) · ~Ø ${approxDia.toFixed(1)} mm`
        : `Inner contour · ~Ø ${approxDia.toFixed(1)} mm`;
      seg.priority = 1;
      seg.cylFit = {
        axis: axisIndex,
        other,
        cx: meshCenter.getComponent(other[0]),
        cy: meshCenter.getComponent(other[1]),
        center3: [...seg.center],
        radius: seg.avgRadiusFromCenter,
        diameter: approxDia,
        length: seg.extents[axisIndex],
        facing: -1,
        approximate: true,
      };
      seg.editableParams = {
        diameter: round2(approxDia),
        radius: round2(seg.avgRadiusFromCenter),
        height: round2(seg.extents[axisIndex]),
      };
    } else if (seg.radialFacing > 0.25 && (seg.avgRadiusFromCenter >= maxOuterRadius * 0.7 || seg.isSplineLoop)) {
      outerIdx++;
      seg.kind = 'outer_layer';
      seg.name = outerIdx === 1 ? 'Outer Layer' : `Outer Layer ${outerIdx}`;
      const approxDia = seg.avgRadiusFromCenter * 2;
      seg.subtitle = seg.isSplineLoop
        ? `Outer profile (${seg.facetCount} faces) · ~Ø ${approxDia.toFixed(1)} mm`
        : `Outer contour · ~Ø ${approxDia.toFixed(1)} mm`;
      seg.priority = 3;
      seg.cylFit = {
        axis: axisIndex,
        other,
        cx: meshCenter.getComponent(other[0]),
        cy: meshCenter.getComponent(other[1]),
        center3: [...seg.center],
        radius: seg.avgRadiusFromCenter,
        diameter: approxDia,
        length: seg.extents[axisIndex],
        facing: 1,
        approximate: true,
      };
      seg.editableParams = {
        diameter: round2(approxDia),
        radius: round2(seg.avgRadiusFromCenter),
        height: round2(seg.extents[axisIndex]),
      };
    } else {
      blendIdx++;
      const isBlend = Math.abs(nAx) > 0.25 && Math.abs(nAx) < 0.88 && seg.area < span * span * 0.25;
      seg.kind = isBlend ? 'chamfer_fillet' : 'surface';
      seg.name = isBlend ? `Fillet / Bevel ${blendIdx}` : `Feature Surface ${blendIdx}`;
      seg.subtitle = `${isBlend ? 'Edge transition' : 'Sculpted surface'} · ${seg.area.toFixed(0)} mm²`;
      seg.priority = 8;
      seg.editableParams = { area_mm2: round2(seg.area) };
    }
  }

  // Sort segments cleanly and assign stable IDs & colors
  segments.sort((a, b) => a.priority - b.priority || b.area - a.area);
  const faceToSegment = new Int32Array(numTris).fill(-1);

  segments.forEach((seg, i) => {
    seg.id = `seg_${i}`;
    seg.index = i;
    seg.color = LAYER_PALETTE[i % LAYER_PALETTE.length];
    for (let k = 0; k < seg.triIndices.length; k++) {
      faceToSegment[seg.triIndices[k]] = i;
    }
  });

  const treeLinks = linkTreeToSegments(segments, serverTree, axisIndex, topo);
  const overviewGroups = buildOverviewGroups(segments);
  return {
    axisIndex,
    otherAxes: other,
    bounds: [meshMin, meshMax],
    segments,
    overviewGroups,
    faceToSegment,
    treeLinks,
    maxOuterRadius,
  };
}

/**
 * Group repetitive small holes/surfaces into clean CAD pattern entries for the
 * Overview list while keeping every individual segment clickable in 3D.
 */
export function buildOverviewGroups(segments) {
  if (!segments || segments.length <= 10) {
    return segments.map((s) => ({
      id: s.id,
      name: s.name,
      subtitle: s.subtitle || s.kind,
      color: s.color,
      dimText: s.cylFit ? `Dia ${s.cylFit.diameter.toFixed(1)} mm` : s.isPlane && s.editableParams?.elevation != null ? `Z ${s.editableParams.elevation.toFixed(1)} mm` : `${Math.round(s.area)} mm²`,
      segIds: [s.id],
      segIndices: [s.index],
      primarySeg: s,
      count: 1,
    }));
  }

  const buckets = new Map();
  const singletons = [];
  for (const s of segments) {
    if (s.kind === 'hole' && s.cylFit) {
      const key = `hole_${Math.round(s.cylFit.diameter * 2) / 2}`;
      if (!buckets.has(key)) buckets.set(key, []);
      buckets.get(key).push(s);
    } else if (s.kind === 'boss' && s.cylFit) {
      const key = `boss_${Math.round(s.cylFit.diameter * 2) / 2}`;
      if (!buckets.has(key)) buckets.set(key, []);
      buckets.get(key).push(s);
    } else if (s.kind === 'surface' || s.kind === 'chamfer_fillet' || s.kind === 'side_face' || s.kind === 'slot_wall') {
      const key = `surf_${s.kind}`;
      if (!buckets.has(key)) buckets.set(key, []);
      buckets.get(key).push(s);
    } else {
      singletons.push(s);
    }
  }

  const groups = [];
  for (const s of singletons) {
    groups.push({
      id: s.id,
      name: s.name,
      subtitle: s.subtitle || s.kind,
      color: s.color,
      dimText: s.cylFit ? `Dia ${s.cylFit.diameter.toFixed(1)} mm` : s.isPlane && s.editableParams?.elevation != null ? `Z ${s.editableParams.elevation.toFixed(1)} mm` : `${Math.round(s.area)} mm²`,
      segIds: [s.id],
      segIndices: [s.index],
      primarySeg: s,
      count: 1,
    });
  }

  for (const [key, list] of buckets.entries()) {
    if (list.length <= 2) {
      for (const s of list) {
        groups.push({
          id: s.id,
          name: s.name,
          subtitle: s.subtitle || s.kind,
          color: s.color,
          dimText: s.cylFit ? `Dia ${s.cylFit.diameter.toFixed(1)} mm` : `${Math.round(s.area)} mm²`,
          segIds: [s.id],
          segIndices: [s.index],
          primarySeg: s,
          count: 1,
        });
      }
    } else {
      const first = list[0];
      const isHole = first.kind === 'hole';
      const isBoss = first.kind === 'boss';
      const label = isHole
        ? `Hole Pattern (${list.length}x)`
        : isBoss
        ? `Boss Pattern (${list.length}x)`
        : first.kind === 'chamfer_fillet'
        ? `Fillets / Blends (${list.length}x)`
        : first.kind === 'slot_wall'
        ? `Cavity Walls (${list.length}x)`
        : `Detail Surfaces (${list.length}x)`;
      const dimText = first.cylFit ? `Dia ${first.cylFit.diameter.toFixed(1)} mm` : `${list.length} items`;
      groups.push({
        id: `grp_${key}`,
        name: label,
        subtitle: `Hover to preview all ${list.length} · Click 3D for single`,
        color: first.color,
        dimText,
        segIds: list.map((x) => x.id),
        segIndices: list.map((x) => x.index),
        primarySeg: first,
        count: list.length,
      });
    }
  }
  return groups;
}

function round2(v) {
  return Math.round(Number(v) * 100) / 100;
}

/**
 * Map server S.tree features (gIdx:fIdx) -> matching 3D segment indices.
 */
export function linkTreeToSegments(segments, tree, axisIndex, topo) {
  const treeLinks = new Map();
  if (!tree || !Array.isArray(tree.groups) || !segments.length) return treeLinks;

  const meshCenter = new THREE.Vector3();
  topo.bounds.getCenter(meshCenter);

  tree.groups.forEach((g, gi) => {
    (g.features || []).forEach((f, fi) => {
      const key = `${gi}:${fi}`;
      const k = (f.kind || '').toLowerCase();
      const matched = [];

      if (k === 'hole' || k === 'cbore_hole') {
        for (const s of segments) {
          if (s.cylFit && s.cylFit.facing < 0) {
            const d = Math.hypot(s.cylFit.cx - (f.cx || 0), s.cylFit.cy - (f.cy || 0));
            if (d < Math.max(2.0, s.cylFit.radius * 0.6)) matched.push(s.index);
          }
        }
      } else if (k === 'boss') {
        for (const s of segments) {
          if (s.cylFit && s.cylFit.facing > 0) {
            const d = Math.hypot(s.cylFit.cx - (f.cx || 0), s.cylFit.cy - (f.cy || 0));
            if (d < Math.max(2.0, s.cylFit.radius * 0.6)) matched.push(s.index);
          }
        }
      } else if (k === 'pocket' || (g.op === 'cut' && k === 'prism')) {
        for (const s of segments) {
          if (s.kind === 'inner_layer' || s.kind === 'step_face' || s.kind === 'slot_wall' || s.kind === 'hole') {
            matched.push(s.index);
          }
        }
      } else if (k === 'plate' || k === 'prism' || k === 'revolve' || k.includes('extrude')) {
        for (const s of segments) {
          if (s.kind === 'outer_layer' || s.kind === 'top_face' || s.kind === 'bottom_face' || s.kind === 'side_face') {
            matched.push(s.index);
          }
        }
      } else if (k.includes('fillet') || k.includes('chamfer')) {
        for (const s of segments) {
          if (s.kind === 'chamfer_fillet') matched.push(s.index);
        }
      }

      if (matched.length) {
        treeLinks.set(key, matched);
        for (const si of matched) {
          if (!segments[si].treeRef) {
            segments[si].treeRef = { g: gi, f: fi, groupName: g.name, featKind: f.kind };
          }
        }
      }
    });
  });

  return treeLinks;
}

/**
 * Create and manage crisp 3D surface + boundary + X-ray highlights
 * for hovered and selected STL features/layers.
 */
export class FeatureHighlighter {
  constructor(scene) {
    this.scene = scene;
    this.group = new THREE.Group();
    this.group.renderOrder = 10;
    this.scene.add(this.group);

    this.hoverLayer = this._makeLayer(0x93c5fd, 0.14, 0xe0f2fe, 0.72, 0.04);
    this.selectLayer = this._makeLayer(0x3b82f6, 0.22, 0x93c5fd, 0.95, 0.06);
    this.group.add(this.hoverLayer.holder);
    this.group.add(this.selectLayer.holder);
  }

  _makeLayer(fillHex, fillOpacity, edgeHex, edgeOpacity, xrayOpacity) {
    const holder = new THREE.Group();

    const fillMat = new THREE.MeshBasicMaterial({
      color: fillHex,
      transparent: true,
      opacity: fillOpacity,
      side: THREE.DoubleSide,
      depthWrite: false,
      polygonOffset: true,
      polygonOffsetFactor: -2,
      polygonOffsetUnits: -2,
    });
    const fillMesh = new THREE.Mesh(new THREE.BufferGeometry(), fillMat);
    fillMesh.renderOrder = 11;

    const xrayMat = new THREE.MeshBasicMaterial({
      color: fillHex,
      transparent: true,
      opacity: xrayOpacity,
      side: THREE.DoubleSide,
      depthTest: false,
      depthWrite: false,
    });
    const xrayMesh = new THREE.Mesh(new THREE.BufferGeometry(), xrayMat);
    xrayMesh.renderOrder = 12;

    const edgeMat = new THREE.LineBasicMaterial({
      color: edgeHex,
      transparent: true,
      opacity: edgeOpacity,
      depthWrite: false,
    });
    const edgeLines = new THREE.LineSegments(new THREE.BufferGeometry(), edgeMat);
    edgeLines.renderOrder = 13;

    const xrayEdgeMat = new THREE.LineBasicMaterial({
      color: edgeHex,
      transparent: true,
      opacity: 0.42,
      depthTest: false,
      depthWrite: false,
    });
    const xrayEdgeLines = new THREE.LineSegments(new THREE.BufferGeometry(), xrayEdgeMat);
    xrayEdgeLines.renderOrder = 14;

    holder.add(fillMesh, xrayMesh, edgeLines, xrayEdgeLines);
    holder.visible = false;
    return { holder, fillMesh, xrayMesh, edgeLines, xrayEdgeLines };
  }

  _applySegments(layer, topo, segs) {
    if (!topo || !segs || !segs.length) {
      layer.holder.visible = false;
      return;
    }
    const posAttr = topo.geometry.getAttribute('position');
    let totalTris = 0;
    const triSet = new Set();
    for (const s of segs) totalTris += s.triIndices.length;

    const positions = new Float32Array(totalTris * 9);
    let ptr = 0;
    for (const s of segs) {
      for (let i = 0; i < s.triIndices.length; i++) {
        const t = s.triIndices[i];
        triSet.add(t);
        const r0 = topo.triRawIdx[t * 3];
        const r1 = topo.triRawIdx[t * 3 + 1];
        const r2 = topo.triRawIdx[t * 3 + 2];
        positions[ptr++] = posAttr.getX(r0);
        positions[ptr++] = posAttr.getY(r0);
        positions[ptr++] = posAttr.getZ(r0);
        positions[ptr++] = posAttr.getX(r1);
        positions[ptr++] = posAttr.getY(r1);
        positions[ptr++] = posAttr.getZ(r1);
        positions[ptr++] = posAttr.getX(r2);
        positions[ptr++] = posAttr.getY(r2);
        positions[ptr++] = posAttr.getZ(r2);
      }
    }

    // Build boundary perimeter edges of the selected segment(s)
    const edgeVerts = [];
    const segEdgeCount = new Map();
    for (const t of triSet) {
      const v0 = topo.cornerToVert[t * 3];
      const v1 = topo.cornerToVert[t * 3 + 1];
      const v2 = topo.cornerToVert[t * 3 + 2];
      const pairs = [[v0, v1], [v1, v2], [v2, v0]];
      for (const [u, v] of pairs) {
        const a = u < v ? u : v;
        const b = u < v ? v : u;
        const key = `${a}_${b}`;
        const prev = segEdgeCount.get(key);
        if (prev) prev.count++;
        else segEdgeCount.set(key, { a, b, count: 1 });
      }
    }
    for (const e of segEdgeCount.values()) {
      if (e.count === 1) {
        edgeVerts.push(
          topo.vertCoords[e.a * 3], topo.vertCoords[e.a * 3 + 1], topo.vertCoords[e.a * 3 + 2],
          topo.vertCoords[e.b * 3], topo.vertCoords[e.b * 3 + 1], topo.vertCoords[e.b * 3 + 2]
        );
      }
    }

    const fillGeo = new THREE.BufferGeometry();
    fillGeo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    layer.fillMesh.geometry.dispose();
    layer.fillMesh.geometry = fillGeo;
    layer.xrayMesh.geometry.dispose();
    layer.xrayMesh.geometry = fillGeo.clone();

    const edgeGeo = new THREE.BufferGeometry();
    edgeGeo.setAttribute('position', new THREE.Float32BufferAttribute(edgeVerts, 3));
    layer.edgeLines.geometry.dispose();
    layer.edgeLines.geometry = edgeGeo;
    layer.xrayEdgeLines.geometry.dispose();
    layer.xrayEdgeLines.geometry = edgeGeo.clone();

    layer.holder.visible = true;
  }

  setHover(topo, segs) {
    this._applySegments(this.hoverLayer, topo, segs);
  }

  setSelected(topo, segs) {
    this._applySegments(this.selectLayer, topo, segs);
  }

  clear() {
    this.hoverLayer.holder.visible = false;
    this.selectLayer.holder.visible = false;
  }
}

/**
 * Serialize a Three.js BufferGeometry into a standard Binary STL ArrayBuffer.
 */
export function geometryToBinarySTL(geometry) {
  const pos = geometry.getAttribute('position');
  const idx = geometry.getIndex();
  const numTris = idx ? Math.floor(idx.count / 3) : Math.floor(pos.count / 3);
  const buffer = new ArrayBuffer(84 + numTris * 50);
  const view = new DataView(buffer);

  const header = 'CadGen Browser CAD Binary STL';
  for (let i = 0; i < 80; i++) {
    view.setUint8(i, i < header.length ? header.charCodeAt(i) : 32);
  }
  view.setUint32(80, numTris, true);

  const pA = new THREE.Vector3(), pB = new THREE.Vector3(), pC = new THREE.Vector3();
  const ab = new THREE.Vector3(), ac = new THREE.Vector3(), n = new THREE.Vector3();

  let off = 84;
  for (let t = 0; t < numTris; t++) {
    const i0 = idx ? idx.getX(t * 3) : t * 3;
    const i1 = idx ? idx.getX(t * 3 + 1) : t * 3 + 1;
    const i2 = idx ? idx.getX(t * 3 + 2) : t * 3 + 2;
    pA.fromBufferAttribute(pos, i0);
    pB.fromBufferAttribute(pos, i1);
    pC.fromBufferAttribute(pos, i2);
    ab.subVectors(pB, pA);
    ac.subVectors(pC, pA);
    n.crossVectors(ab, ac).normalize();

    view.setFloat32(off, n.x, true);
    view.setFloat32(off + 4, n.y, true);
    view.setFloat32(off + 8, n.z, true);
    off += 12;

    for (const p of [pA, pB, pC]) {
      view.setFloat32(off, p.x, true);
      view.setFloat32(off + 4, p.y, true);
      view.setFloat32(off + 8, p.z, true);
      off += 12;
    }
    view.setUint16(off, 0, true);
    off += 2;
  }
  return buffer;
}
