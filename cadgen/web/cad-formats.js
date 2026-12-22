/**
 * cad-formats.js
 * ====================================================================
 * Unified browser-side & Node-compatible 3D + 2D CAD importer/exporter.
 *
 * Supported 3D formats:
 *   .stl, .obj, .ply, .glb, .gltf, .3mf, .amf, .off, .fbx, .dae,
 *   .wrl/.vrml, .step/.stp, .iges/.igs, .brep
 *
 * Supported 2D formats (automatically contoured, inner holes detected,
 * and extruded into editable 3D solid geometry):
 *   .dxf, .svg, .png, .jpg/.jpeg, .webp, .bmp
 *
 * Exporters:
 *   STL (binary), OBJ, GLB (binary glTF), PLY, DXF (2D section), SVG (2D section)
 */

import * as THREE from 'three';
import { STLLoader } from '/vendor/three/loaders/STLLoader.js';
import { OBJLoader } from '/vendor/three/loaders/OBJLoader.js';
import { PLYLoader } from '/vendor/three/loaders/PLYLoader.js';
import { GLTFLoader } from '/vendor/three/loaders/GLTFLoader.js';
import { ThreeMFLoader } from '/vendor/three/loaders/3MFLoader.js';
import { AMFLoader } from '/vendor/three/loaders/AMFLoader.js';
import { SVGLoader } from '/vendor/three/loaders/SVGLoader.js';
import { FBXLoader } from '/vendor/three/loaders/FBXLoader.js';
import { ColladaLoader } from '/vendor/three/loaders/ColladaLoader.js';
import { VRMLLoader } from '/vendor/three/loaders/VRMLLoader.js';
import { mergeGeometries } from '/vendor/three/utils/BufferGeometryUtils.js';
import { OBJExporter } from '/vendor/three/exporters/OBJExporter.js';
import { PLYExporter } from '/vendor/three/exporters/PLYExporter.js';
import { GLTFExporter } from '/vendor/three/exporters/GLTFExporter.js';
import { geometryToBinarySTL } from '/cad-engine.js';

export const FORMAT_GROUPS = {
  cad3d: ['step', 'stp', 'iges', 'igs', 'brep'],
  mesh3d: ['stl', 'obj', 'ply', 'gltf', 'glb', '3mf', 'amf', 'off', 'fbx', 'dae', 'wrl', 'vrml'],
  vector2d: ['dxf', 'svg'],
  raster2d: ['png', 'jpg', 'jpeg', 'webp', 'bmp'],
};

export const SUPPORTED_EXTENSIONS = [
  ...FORMAT_GROUPS.cad3d,
  ...FORMAT_GROUPS.mesh3d,
  ...FORMAT_GROUPS.vector2d,
  ...FORMAT_GROUPS.raster2d,
];

export const ACCEPT_ATTRIBUTE = SUPPORTED_EXTENSIONS.map((e) => '.' + e).join(',');

export function getExtension(filename = '') {
  const m = /\.([a-z0-9]+)$/i.exec(String(filename).trim());
  return m ? m[1].toLowerCase() : '';
}

export function isSupportedCadFile(filename = '') {
  return SUPPORTED_EXTENSIONS.includes(getExtension(filename));
}

/* ---------------- Lazy Script Loaders (Browser + Node fallback) ---------------- */
const loadedScripts = new Map();
function loadClassicScript(url) {
  if (loadedScripts.has(url)) return loadedScripts.get(url);
  const p = new Promise((resolve, reject) => {
    if (typeof document === 'undefined') {
      reject(new Error('Classic script loader unavailable outside browser'));
      return;
    }
    const script = document.createElement('script');
    script.src = url;
    script.async = true;
    script.onload = () => resolve();
    script.onerror = () => reject(new Error(`Failed to load ${url}`));
    document.head.appendChild(script);
  });
  loadedScripts.set(url, p);
  return p;
}

let occtInstancePromise = null;
async function getOCCT() {
  if (occtInstancePromise) return occtInstancePromise;
  occtInstancePromise = (async () => {
    let factory = globalThis.occtimportjs;
    if (!factory && typeof document !== 'undefined') {
      await loadClassicScript('/vendor/occt/occt-import-js.js');
      factory = globalThis.occtimportjs;
    }
    if (!factory && typeof process !== 'undefined' && process.versions?.node) {
      const { createRequire } = await import('node:module');
      const { fileURLToPath } = await import('node:url');
      const req = createRequire(import.meta.url);
      const jsPath = fileURLToPath(new URL('./vendor/occt/occt-import-js.js', import.meta.url));
      const wasmPath = fileURLToPath(new URL('./vendor/occt/occt-import-js.wasm', import.meta.url));
      factory = req(jsPath);
      if (typeof factory === 'function') {
        return factory({ locateFile: () => wasmPath });
      }
    }
    if (typeof factory !== 'function') {
      throw new Error('STEP/IGES importer is not available in this runtime.');
    }
    return factory({
      locateFile: (name) => `/vendor/occt/${name}`,
    });
  })();
  return occtInstancePromise;
}

async function getDxfParser() {
  let Cls = globalThis.DxfParser;
  if (!Cls && typeof document !== 'undefined') {
    await loadClassicScript('/vendor/dxf/dxf-parser.js');
    Cls = globalThis.DxfParser;
  }
  if (!Cls && typeof process !== 'undefined' && process.versions?.node) {
    const { createRequire } = await import('node:module');
    const { fileURLToPath } = await import('node:url');
    const req = createRequire(import.meta.url);
    const mod = req(fileURLToPath(new URL('./vendor/dxf/dxf-parser.js', import.meta.url)));
    Cls = mod?.DxfParser || mod?.default || mod;
  }
  if (typeof Cls !== 'function') {
    throw new Error('DXF parser unavailable.');
  }
  return new Cls();
}

/* ---------------- Geometry Normalization ---------------- */
function toNormalizedTriangleGeo(rawGeo) {
  if (!rawGeo || !rawGeo.getAttribute('position')) return null;
  let g = rawGeo.index ? rawGeo.toNonIndexed() : rawGeo.clone();
  const pos = g.getAttribute('position');
  if (!pos || pos.count < 3) {
    g.dispose();
    return null;
  }
  const clean = new THREE.BufferGeometry();
  const posCopy = new Float32Array(pos.count * 3);
  for (let i = 0; i < pos.count; i++) {
    posCopy[i * 3] = pos.getX(i);
    posCopy[i * 3 + 1] = pos.getY(i);
    posCopy[i * 3 + 2] = pos.getZ(i);
  }
  clean.setAttribute('position', new THREE.BufferAttribute(posCopy, 3));
  g.dispose();
  clean.computeVertexNormals();
  return clean;
}

function collectObjectGeometry(root) {
  const parts = [];
  root.updateMatrixWorld(true);
  root.traverse((obj) => {
    if (!obj.isMesh || !obj.geometry) return;
    const g = obj.geometry.clone();
    g.applyMatrix4(obj.matrixWorld);
    const norm = toNormalizedTriangleGeo(g);
    g.dispose();
    if (norm) parts.push(norm);
  });
  if (!parts.length) throw new Error('No 3D mesh geometry found in file.');
  if (parts.length === 1) return parts[0];
  const merged = mergeGeometries(parts, false);
  parts.forEach((p) => p.dispose());
  if (!merged) throw new Error('Could not combine sub-meshes in file.');
  merged.computeVertexNormals();
  return merged;
}

/* ---------------- 3D Loaders ---------------- */
function parseOFF(text) {
  const lines = text
    .split(/\r?\n/)
    .map((l) => l.replace(/#.*$/, '').trim())
    .filter(Boolean);
  if (!lines.length || !/OFF$/i.test(lines[0])) {
    throw new Error('Invalid OFF header.');
  }
  let ptr = lines[0].toUpperCase() === 'OFF' || lines[0].toUpperCase() === 'COFF' ? 1 : 0;
  let countsLine = lines[ptr++];
  if (/OFF/i.test(countsLine)) {
    const rest = countsLine.replace(/^[A-Z]*OFF\s*/i, '').trim();
    countsLine = rest || lines[ptr++];
  }
  const [nVerts, nFaces] = countsLine.split(/\s+/).map(Number);
  if (!nVerts || !nFaces) throw new Error('OFF file contains no faces.');
  const verts = new Float32Array(nVerts * 3);
  for (let i = 0; i < nVerts; i++) {
    const cols = lines[ptr++].split(/\s+/).map(Number);
    verts[i * 3] = cols[0];
    verts[i * 3 + 1] = cols[1];
    verts[i * 3 + 2] = cols[2];
  }
  const posList = [];
  for (let f = 0; f < nFaces && ptr < lines.length; f++) {
    const cols = lines[ptr++].split(/\s+/).map(Number);
    const k = cols[0];
    for (let i = 1; i + 1 < k; i++) {
      const a = cols[1], b = cols[1 + i], c = cols[2 + i];
      if (a >= nVerts || b >= nVerts || c >= nVerts) continue;
      posList.push(
        verts[a * 3], verts[a * 3 + 1], verts[a * 3 + 2],
        verts[b * 3], verts[b * 3 + 1], verts[b * 3 + 2],
        verts[c * 3], verts[c * 3 + 1], verts[c * 3 + 2]
      );
    }
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(posList, 3));
  geo.computeVertexNormals();
  return geo;
}

async function parseOCCTCad(buffer, ext) {
  const occt = await getOCCT();
  const bytes = new Uint8Array(buffer);
  const params = {
    linearUnit: 'millimeter',
    linearDeflectionType: 'bounding_box_ratio',
    linearDeflection: 0.0025,
    angularDeflection: 0.25,
  };
  let res;
  if (ext === 'step' || ext === 'stp') res = occt.ReadStepFile(bytes, params);
  else if (ext === 'iges' || ext === 'igs') res = occt.ReadIgesFile(bytes, params);
  else res = occt.ReadBrepFile(bytes, params);

  if (!res || !res.success || !Array.isArray(res.meshes) || !res.meshes.length) {
    throw new Error(`Could not tessellate ${ext.toUpperCase()} B-Rep model.`);
  }
  const geos = [];
  for (const m of res.meshes) {
    const pos = m.attributes?.position?.array;
    const idx = m.index?.array;
    if (!pos || !pos.length) continue;
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    if (idx && idx.length) {
      g.setIndex(Array.from(idx));
    }
    const clean = toNormalizedTriangleGeo(g);
    g.dispose();
    if (clean) geos.push(clean);
  }
  if (!geos.length) throw new Error('B-Rep model produced empty mesh.');
  const merged = geos.length === 1 ? geos[0] : mergeGeometries(geos, false);
  if (geos.length > 1) geos.forEach((g) => g.dispose());
  merged.computeVertexNormals();
  return merged;
}

/* ---------------- 2D Contour Helpers (Signed Area, Point-in-Poly, Stitching, Extrusion) ---------------- */
function polyArea2D(pts) {
  let sum = 0;
  for (let i = 0; i < pts.length; i++) {
    const a = pts[i];
    const b = pts[(i + 1) % pts.length];
    sum += a.x * b.y - b.x * a.y;
  }
  return sum * 0.5;
}

function pointInPoly2D(pt, poly) {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const xi = poly[i].x, yi = poly[i].y;
    const xj = poly[j].x, yj = poly[j].y;
    const intersect = (yi > pt.y) !== (yj > pt.y) &&
      pt.x < ((xj - xi) * (pt.y - yi)) / (yj - yi + 1e-12) + xi;
    if (intersect) inside = !inside;
  }
  return inside;
}

function ensureCleanLoop(rawPts, minArea = 0.01) {
  if (!rawPts || rawPts.length < 3) return null;
  const pts = [];
  for (let i = 0; i < rawPts.length; i++) {
    const p = rawPts[i];
    const prev = pts[pts.length - 1];
    if (!prev || Math.hypot(p.x - prev.x, p.y - prev.y) > 1e-5) {
      pts.push({ x: Number(p.x), y: Number(p.y) });
    }
  }
  if (pts.length >= 2 && Math.hypot(pts[0].x - pts[pts.length - 1].x, pts[0].y - pts[pts.length - 1].y) <= 1e-4) {
    pts.pop();
  }
  if (pts.length < 3) return null;
  if (Math.abs(polyArea2D(pts)) < minArea) return null;
  return pts;
}

function stitchSegmentsToLoops(segments, tol = 0.05) {
  const remaining = segments
    .filter((s) => s.length >= 2)
    .map((s) => s.map((p) => ({ x: p.x, y: p.y })));
  const loops = [];
  const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);

  while (remaining.length) {
    let chain = remaining.shift();
    let changed = true;
    while (changed) {
      changed = false;
      const head = chain[0];
      const tail = chain[chain.length - 1];
      if (chain.length >= 3 && dist(head, tail) <= tol) break;
      for (let i = 0; i < remaining.length; i++) {
        const cand = remaining[i];
        const cHead = cand[0];
        const cTail = cand[cand.length - 1];
        if (dist(tail, cHead) <= tol) {
          chain = chain.concat(cand.slice(1));
          remaining.splice(i, 1);
          changed = true;
          break;
        }
        if (dist(tail, cTail) <= tol) {
          chain = chain.concat(cand.slice(0, -1).reverse());
          remaining.splice(i, 1);
          changed = true;
          break;
        }
        if (dist(head, cTail) <= tol) {
          chain = cand.slice(0, -1).concat(chain);
          remaining.splice(i, 1);
          changed = true;
          break;
        }
        if (dist(head, cHead) <= tol) {
          chain = cand.slice(1).reverse().concat(chain);
          remaining.splice(i, 1);
          changed = true;
          break;
        }
      }
    }
    const clean = ensureCleanLoop(chain, 1e-3);
    if (clean) loops.push(clean);
  }
  return loops;
}

function buildShapesWithHoles(rawLoops) {
  const items = rawLoops
    .map((pts) => ensureCleanLoop(pts))
    .filter(Boolean)
    .map((pts) => ({ pts, area: Math.abs(polyArea2D(pts)) }))
    .sort((a, b) => b.area - a.area);

  if (!items.length) return [];

  // Compute nesting parent count (even = outer solid, odd = hole cutout)
  const depths = items.map((it, idx) => {
    let parent = -1;
    for (let j = idx - 1; j >= 0; j--) {
      if (pointInPoly2D(it.pts[0], items[j].pts)) {
        parent = j;
        break;
      }
    }
    return parent;
  });

  const depthLevel = items.map((_, i) => {
    let d = 0;
    let p = depths[i];
    while (p >= 0) { d++; p = depths[p]; }
    return d;
  });

  const shapeByIdx = new Map();
  const outShapes = [];

  for (let i = 0; i < items.length; i++) {
    if (depthLevel[i] % 2 === 0) {
      let pts = items[i].pts;
      if (polyArea2D(pts) < 0) pts = [...pts].reverse(); // CCW outer
      const shape = new THREE.Shape(pts.map((p) => new THREE.Vector2(p.x, p.y)));
      shapeByIdx.set(i, shape);
      outShapes.push(shape);
    } else {
      const parentIdx = depths[i];
      const parentShape = shapeByIdx.get(parentIdx);
      if (parentShape) {
        let hPts = items[i].pts;
        if (polyArea2D(hPts) > 0) hPts = [...hPts].reverse(); // CW hole
        parentShape.holes.push(new THREE.Path(hPts.map((p) => new THREE.Vector2(p.x, p.y))));
      }
    }
  }
  return outShapes;
}

function extrudeShapesToSolid(shapes, { depth = null, targetSpan = null } = {}) {
  if (!shapes || !shapes.length) throw new Error('No closed 2D contours found to extrude.');

  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (const s of shapes) {
    for (const p of s.getPoints(24)) {
      if (p.x < minX) minX = p.x;
      if (p.y < minY) minY = p.y;
      if (p.x > maxX) maxX = p.x;
      if (p.y > maxY) maxY = p.y;
    }
  }
  const span2d = Math.max(maxX - minX, maxY - minY) || 1;
  let scale = 1;
  if (targetSpan && span2d > 0) scale = targetSpan / span2d;
  else if (span2d < 2) scale = 40 / span2d;
  else if (span2d > 1000) scale = 120 / span2d;

  const finalSpan = span2d * scale;
  const extrudeDepth = depth ?? Math.max(4, Math.min(18, finalSpan * 0.14));

  const scaledShapes = shapes.map((s) => {
    const outer = s.getPoints(28).map((p) => new THREE.Vector2((p.x - (minX + maxX) * 0.5) * scale, (p.y - (minY + maxY) * 0.5) * scale));
    const ns = new THREE.Shape(outer);
    for (const h of s.holes || []) {
      const hp = h.getPoints(28).map((p) => new THREE.Vector2((p.x - (minX + maxX) * 0.5) * scale, (p.y - (minY + maxY) * 0.5) * scale));
      ns.holes.push(new THREE.Path(hp));
    }
    return ns;
  });

  const extGeo = new THREE.ExtrudeGeometry(scaledShapes, {
    depth: extrudeDepth,
    bevelEnabled: false,
    curveSegments: 32,
  });
  extGeo.translate(0, 0, -extrudeDepth * 0.5);
  const norm = toNormalizedTriangleGeo(extGeo);
  extGeo.dispose();
  return norm;
}

/* ---------------- 2D DXF Parser & Loop Reconstructor ---------------- */
function sampleBulgeArc(p1, p2, bulge, steps = 16) {
  const dx = p2.x - p1.x;
  const dy = p2.y - p1.y;
  const chord = Math.hypot(dx, dy);
  if (chord < 1e-6 || Math.abs(bulge) < 1e-5) return [p2];
  const theta = 4 * Math.atan(bulge);
  const radius = chord / (2 * Math.sin(Math.abs(theta) / 2));
  const nx = -dy / chord;
  const ny = dx / chord;
  const sign = bulge >= 0 ? 1 : -1;
  const mx = (p1.x + p2.x) * 0.5;
  const my = (p1.y + p2.y) * 0.5;
  const distToCenter = Math.sqrt(Math.max(0, radius * radius - (chord * 0.5) ** 2)) * (Math.abs(bulge) > 1 ? -sign : sign);
  const cx = mx + nx * distToCenter;
  const cy = my + ny * distToCenter;
  const a0 = Math.atan2(p1.y - cy, p1.x - cx);
  const pts = [];
  for (let i = 1; i <= steps; i++) {
    const a = a0 + (theta * i) / steps;
    pts.push({ x: cx + radius * Math.cos(a), y: cy + radius * Math.sin(a) });
  }
  return pts;
}

export async function parseDXFToGeometry(text, options = {}) {
  const parser = await getDxfParser();
  const dxf = parser.parseSync(text);
  if (!dxf || !Array.isArray(dxf.entities) || !dxf.entities.length) {
    throw new Error('DXF contains no entities.');
  }

  // If DXF has 3DFACE entities, build 3D mesh directly
  const faceCoords = [];
  const closedLoops = [];
  const openSegs = [];

  const handleEntity = (ent, offset = { x: 0, y: 0 }, scale = { x: 1, y: 1 }) => {
    const tr = (p) => ({ x: p.x * scale.x + offset.x, y: p.y * scale.y + offset.y });
    if (ent.type === '3DFACE' && Array.isArray(ent.vertices) && ent.vertices.length >= 3) {
      const v = ent.vertices;
      faceCoords.push(v[0].x, v[0].y, v[0].z || 0, v[1].x, v[1].y, v[1].z || 0, v[2].x, v[2].y, v[2].z || 0);
      if (v[3] && (v[3].x !== v[2].x || v[3].y !== v[2].y || (v[3].z || 0) !== (v[2].z || 0))) {
        faceCoords.push(v[0].x, v[0].y, v[0].z || 0, v[2].x, v[2].y, v[2].z || 0, v[3].x, v[3].y, v[3].z || 0);
      }
      return;
    }
    if (ent.type === 'CIRCLE' && ent.center && ent.radius > 0) {
      const pts = [];
      for (let i = 0; i < 64; i++) {
        const a = (i / 64) * Math.PI * 2;
        pts.push(tr({ x: ent.center.x + ent.radius * Math.cos(a), y: ent.center.y + ent.radius * Math.sin(a) }));
      }
      closedLoops.push(pts);
    } else if (ent.type === 'ARC' && ent.center && ent.radius > 0) {
      const start = ent.startAngle ?? 0;
      let end = ent.endAngle ?? Math.PI * 2;
      if (end <= start) end += Math.PI * 2;
      const steps = Math.max(8, Math.ceil(((end - start) / (Math.PI * 2)) * 48));
      const seg = [];
      for (let i = 0; i <= steps; i++) {
        const a = start + ((end - start) * i) / steps;
        seg.push(tr({ x: ent.center.x + ent.radius * Math.cos(a), y: ent.center.y + ent.radius * Math.sin(a) }));
      }
      openSegs.push(seg);
    } else if (ent.type === 'ELLIPSE' && ent.center && ent.majorAxisEndPoint) {
      const maj = ent.majorAxisEndPoint;
      const rx = Math.hypot(maj.x, maj.y);
      const ry = rx * (ent.axisRatio || 1);
      const rot = Math.atan2(maj.y, maj.x);
      const t0 = ent.startAngle ?? 0;
      let t1 = ent.endAngle ?? Math.PI * 2;
      if (t1 <= t0) t1 += Math.PI * 2;
      const isFull = Math.abs(t1 - t0 - Math.PI * 2) < 1e-3;
      const steps = 48;
      const pts = [];
      for (let i = 0; i < (isFull ? steps : steps + 1); i++) {
        const t = t0 + ((t1 - t0) * i) / steps;
        const lx = rx * Math.cos(t), ly = ry * Math.sin(t);
        pts.push(tr({
          x: ent.center.x + lx * Math.cos(rot) - ly * Math.sin(rot),
          y: ent.center.y + lx * Math.sin(rot) + ly * Math.cos(rot),
        }));
      }
      if (isFull) closedLoops.push(pts);
      else openSegs.push(pts);
    } else if ((ent.type === 'LWPOLYLINE' || ent.type === 'POLYLINE') && Array.isArray(ent.vertices) && ent.vertices.length >= 2) {
      const pts = [tr(ent.vertices[0])];
      const vLen = ent.vertices.length;
      const count = ent.shape ? vLen : vLen - 1;
      for (let i = 0; i < count; i++) {
        const curr = ent.vertices[i];
        const next = ent.vertices[(i + 1) % vLen];
        if (curr.bulge) {
          for (const bp of sampleBulgeArc(curr, next, curr.bulge, 12)) pts.push(tr(bp));
        } else {
          pts.push(tr(next));
        }
      }
      if (ent.shape) closedLoops.push(pts);
      else openSegs.push(pts);
    } else if (ent.type === 'LINE' && Array.isArray(ent.vertices) && ent.vertices.length >= 2) {
      openSegs.push([tr(ent.vertices[0]), tr(ent.vertices[1])]);
    } else if (ent.type === 'SPLINE' && Array.isArray(ent.controlPoints) && ent.controlPoints.length >= 2) {
      const curve = new THREE.SplineCurve(ent.controlPoints.map((p) => new THREE.Vector2(p.x, p.y)));
      const pts = curve.getPoints(Math.max(24, ent.controlPoints.length * 6)).map(tr);
      if (ent.closed) closedLoops.push(pts);
      else openSegs.push(pts);
    } else if (ent.type === 'INSERT' && ent.name && dxf.blocks?.[ent.name]?.entities) {
      const pos = ent.position || { x: 0, y: 0 };
      const sx = ent.xScale ?? 1, sy = ent.yScale ?? 1;
      for (const sub of dxf.blocks[ent.name].entities) {
        handleEntity(sub, { x: offset.x + pos.x, y: offset.y + pos.y }, { x: scale.x * sx, y: scale.y * sy });
      }
    }
  };

  for (const ent of dxf.entities) handleEntity(ent);

  if (faceCoords.length >= 9) {
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(faceCoords, 3));
    geo.computeVertexNormals();
    return { geometry: geo, kind: '3d' };
  }

  // Estimate drawing extent to set intelligent stitch tolerance
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (const arr of [...closedLoops, ...openSegs]) {
    for (const p of arr) {
      if (p.x < minX) minX = p.x; if (p.x > maxX) maxX = p.x;
      if (p.y < minY) minY = p.y; if (p.y > maxY) maxY = p.y;
    }
  }
  const extent = Math.max(maxX - minX, maxY - minY) || 50;
  const stitched = stitchSegmentsToLoops(openSegs, Math.max(0.02, extent * 1e-3));
  const shapes = buildShapesWithHoles([...closedLoops, ...stitched]);
  return { geometry: extrudeShapesToSolid(shapes, options), kind: '2d' };
}

/* ---------------- 2D SVG Parser & Extruder ---------------- */
export function parseSVGToGeometry(text, options = {}) {
  const loader = new SVGLoader();
  const data = loader.parse(text);
  const rawLoops = [];
  for (const path of data.paths || []) {
    const shapes = SVGLoader.createShapes(path);
    for (const s of shapes) {
      rawLoops.push(s.getPoints(32).map((p) => ({ x: p.x, y: -p.y })));
      for (const h of s.holes || []) {
        rawLoops.push(h.getPoints(32).map((p) => ({ x: p.x, y: -p.y })));
      }
    }
  }
  if (!rawLoops.length) throw new Error('SVG contains no closed vector shapes.');
  const shapes = buildShapesWithHoles(rawLoops);
  return extrudeShapesToSolid(shapes, { targetSpan: 60, ...options });
}

/* ---------------- 2D Raster Drawing / Image Tracer ---------------- */
function douglasPeucker(pts, eps) {
  if (pts.length <= 4) return pts;
  let maxDist = 0, idx = 0;
  const start = pts[0], end = pts[pts.length - 1];
  const dx = end.x - start.x, dy = end.y - start.y;
  const lenSq = dx * dx + dy * dy;
  for (let i = 1; i < pts.length - 1; i++) {
    const t = lenSq > 1e-8 ? Math.max(0, Math.min(1, ((pts[i].x - start.x) * dx + (pts[i].y - start.y) * dy) / lenSq)) : 0;
    const px = start.x + t * dx, py = start.y + t * dy;
    const d = Math.hypot(pts[i].x - px, pts[i].y - py);
    if (d > maxDist) { maxDist = d; idx = i; }
  }
  if (maxDist > eps) {
    const left = douglasPeucker(pts.slice(0, idx + 1), eps);
    const right = douglasPeucker(pts.slice(idx), eps);
    return left.slice(0, -1).concat(right);
  }
  return [start, end];
}

export function traceBinaryMaskToShapes(mask, width, height) {
  // Marching-squares contour extraction cleanly traces BOTH outer boundary and inner hole loops!
  const inside = (x, y) => (x >= 0 && y >= 0 && x < width && y < height ? mask[y * width + x] : 0);
  const edgeMap = new Map();
  const keyOf = (x, y) => `${Math.round(x * 2)},${Math.round(y * 2)}`;
  const addSeg = (ax, ay, bx, by) => {
    const k = keyOf(ax, ay);
    if (!edgeMap.has(k)) edgeMap.set(k, []);
    edgeMap.get(k).push({ ax, ay, bx, by });
  };

  // Marching squares lookup per 2x2 cell corners (tl, tr, br, bl)
  for (let y = -1; y < height; y++) {
    for (let x = -1; x < width; x++) {
      const tl = inside(x, y);
      const tr = inside(x + 1, y);
      const br = inside(x + 1, y + 1);
      const bl = inside(x, y + 1);
      const code = (tl ? 8 : 0) | (tr ? 4 : 0) | (br ? 2 : 0) | (bl ? 1 : 0);
      if (code === 0 || code === 15) continue;
      const top = [x + 0.5, y];
      const right = [x + 1, y + 0.5];
      const bottom = [x + 0.5, y + 1];
      const left = [x, y + 0.5];
      const emit = (p1, p2) => addSeg(p1[0], height - p1[1], p2[0], height - p2[1]);
      switch (code) {
        case 1: emit(left, bottom); break;
        case 2: emit(bottom, right); break;
        case 3: emit(left, right); break;
        case 4: emit(right, top); break;
        case 5: emit(left, top); emit(right, bottom); break;
        case 6: emit(bottom, top); break;
        case 7: emit(left, top); break;
        case 8: emit(top, left); break;
        case 9: emit(top, bottom); break;
        case 10: emit(top, right); emit(bottom, left); break;
        case 11: emit(top, right); break;
        case 12: emit(right, left); break;
        case 13: emit(right, bottom); break;
        case 14: emit(bottom, left); break;
      }
    }
  }

  const loops = [];
  for (const [startKey, list] of edgeMap.entries()) {
    while (list.length) {
      const seg = list.pop();
      const poly = [{ x: seg.ax, y: seg.ay }, { x: seg.bx, y: seg.by }];
      let curKey = keyOf(seg.bx, seg.by);
      let guard = 0;
      while (curKey !== startKey && guard++ < width * height) {
        const nextList = edgeMap.get(curKey);
        if (!nextList || !nextList.length) break;
        const nxt = nextList.pop();
        poly.push({ x: nxt.bx, y: nxt.by });
        curKey = keyOf(nxt.bx, nxt.by);
      }
      if (curKey === startKey && poly.length >= 8) {
        const simp = douglasPeucker(poly.slice(0, -1), 0.85);
        if (simp.length >= 4 && Math.abs(polyArea2D(simp)) >= 12) {
          loops.push(simp);
        }
      }
    }
  }
  return buildShapesWithHoles(loops);
}

async function parseImageToGeometry(buffer, ext) {
  if (typeof document === 'undefined' || typeof createImageBitmap === 'undefined') {
    throw new Error('2D image tracing requires a browser canvas context.');
  }
  const blob = new Blob([buffer], { type: `image/${ext === 'jpg' ? 'jpeg' : ext}` });
  const bmp = await createImageBitmap(blob);
  const maxDim = 220;
  const ratio = Math.min(1, maxDim / Math.max(bmp.width, bmp.height));
  const w = Math.max(16, Math.round(bmp.width * ratio));
  const h = Math.max(16, Math.round(bmp.height * ratio));

  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d');
  ctx.drawImage(bmp, 0, 0, w, h);
  bmp.close();

  const img = ctx.getImageData(0, 0, w, h).data;
  const hasTransparency = (() => {
    for (let i = 3; i < img.length; i += 4) if (img[i] < 245) return true;
    return false;
  })();

  const mask = new Uint8Array(w * h);
  if (hasTransparency) {
    for (let i = 0; i < w * h; i++) mask[i] = img[i * 4 + 3] > 110 ? 1 : 0;
  } else {
    // Compare luminance against background border median luminance
    let bgSum = 0, bgN = 0;
    const lum = (idx) => 0.299 * img[idx] + 0.587 * img[idx + 1] + 0.114 * img[idx + 2];
    for (let x = 0; x < w; x++) {
      bgSum += lum(x * 4) + lum(((h - 1) * w + x) * 4);
      bgN += 2;
    }
    const bgLum = bgSum / bgN;
    const darkBg = bgLum < 128;
    for (let i = 0; i < w * h; i++) {
      const l = lum(i * 4);
      mask[i] = darkBg ? (l > bgLum + 32 ? 1 : 0) : (l < bgLum - 32 ? 1 : 0);
    }
  }

  const shapes = traceBinaryMaskToShapes(mask, w, h);
  if (!shapes.length) throw new Error('Could not detect distinct 2D CAD shapes in image.');
  return extrudeShapesToSolid(shapes, { targetSpan: 60 });
}

/* ---------------- Unified Entrypoint ---------------- */
export async function loadAnyCadFile(fileOrBuffer, filename = 'model.stl') {
  const ext = getExtension(filename);
  const buffer = fileOrBuffer instanceof ArrayBuffer
    ? fileOrBuffer
    : await fileOrBuffer.arrayBuffer();

  let geometry = null;
  let sourceKind = '3d';

  if (ext === 'stl') {
    geometry = new STLLoader().parse(buffer);
    geometry = toNormalizedTriangleGeo(geometry) || geometry;
  } else if (ext === 'obj') {
    const text = new TextDecoder().decode(buffer);
    geometry = collectObjectGeometry(new OBJLoader().parse(text));
  } else if (ext === 'ply') {
    geometry = toNormalizedTriangleGeo(new PLYLoader().parse(buffer));
  } else if (ext === 'off') {
    const text = new TextDecoder().decode(buffer);
    geometry = parseOFF(text);
  } else if (ext === 'gltf' || ext === 'glb') {
    const loader = new GLTFLoader();
    const gltf = await new Promise((resolve, reject) => loader.parse(buffer, '', resolve, reject));
    geometry = collectObjectGeometry(gltf.scene);
  } else if (ext === '3mf') {
    const group = new ThreeMFLoader().parse(buffer);
    geometry = collectObjectGeometry(group);
  } else if (ext === 'amf') {
    const group = new AMFLoader().parse(buffer);
    geometry = collectObjectGeometry(group);
  } else if (ext === 'fbx') {
    const group = new FBXLoader().parse(buffer, '');
    geometry = collectObjectGeometry(group);
  } else if (ext === 'dae') {
    const text = new TextDecoder().decode(buffer);
    const res = new ColladaLoader().parse(text, '');
    geometry = collectObjectGeometry(res.scene);
  } else if (ext === 'wrl' || ext === 'vrml') {
    const text = new TextDecoder().decode(buffer);
    const res = new VRMLLoader().parse(text, '');
    geometry = collectObjectGeometry(res);
  } else if (FORMAT_GROUPS.cad3d.includes(ext)) {
    geometry = await parseOCCTCad(buffer, ext);
  } else if (ext === 'dxf') {
    const text = new TextDecoder().decode(buffer);
    const parsed = await parseDXFToGeometry(text);
    geometry = parsed.geometry;
    sourceKind = parsed.kind;
  } else if (ext === 'svg') {
    const text = new TextDecoder().decode(buffer);
    geometry = parseSVGToGeometry(text);
    sourceKind = '2d';
  } else if (FORMAT_GROUPS.raster2d.includes(ext)) {
    geometry = await parseImageToGeometry(buffer, ext);
    sourceKind = '2d';
  } else {
    throw new Error(`Unsupported CAD format: .${ext || 'unknown'}`);
  }

  if (!geometry || !geometry.getAttribute('position')?.count) {
    throw new Error(`Loaded .${ext} file produced empty geometry.`);
  }

  const stlBuffer = ext === 'stl' ? buffer : geometryToBinarySTL(geometry);
  return {
    geometry,
    stlBuffer,
    sourceKind,
    sourceFormat: ext.toUpperCase(),
    name: filename,
  };
}

/* ---------------- 3D & 2D Exporters ---------------- */
function extract2DSectionPolylines(geometry) {
  const edgesGeo = new THREE.EdgesGeometry(geometry, 26);
  const pos = edgesGeo.getAttribute('position');
  geometry.computeBoundingBox();
  const bb = geometry.boundingBox;
  const minX = bb.min.x, minY = bb.min.y, maxX = bb.max.x, maxY = bb.max.y;
  const seen = new Set();
  const lines2d = [];

  for (let i = 0; i < pos.count; i += 2) {
    const x1 = pos.getX(i), y1 = pos.getY(i);
    const x2 = pos.getX(i + 1), y2 = pos.getY(i + 1);
    if (Math.hypot(x2 - x1, y2 - y1) < 0.05) continue; // perpendicular to XY plane
    const q = (v) => Math.round(v * 20);
    const a = `${q(x1)},${q(y1)}`;
    const b = `${q(x2)},${q(y2)}`;
    const key = a < b ? `${a}|${b}` : `${b}|${a}`;
    if (seen.has(key)) continue;
    seen.add(key);
    lines2d.push([x1, y1, x2, y2]);
  }
  edgesGeo.dispose();
  return { lines2d, minX, minY, maxX, maxY };
}

export async function exportCadGeometry(geometry, format, partName = 'part') {
  const ext = String(format || 'stl').toLowerCase();
  const stem = (partName || 'part').replace(/\.[a-z0-9]+$/i, '');

  if (ext === 'stl') {
    const buf = geometryToBinarySTL(geometry);
    return { blob: new Blob([buf], { type: 'model/stl' }), filename: `${stem}.stl` };
  }
  if (ext === 'obj') {
    const m = new THREE.Mesh(geometry, new THREE.MeshStandardMaterial());
    const text = new OBJExporter().parse(m);
    return { blob: new Blob([text], { type: 'text/plain' }), filename: `${stem}.obj` };
  }
  if (ext === 'ply') {
    const m = new THREE.Mesh(geometry, new THREE.MeshStandardMaterial());
    const text = new PLYExporter().parse(m, undefined, { binary: false });
    return { blob: new Blob([text], { type: 'text/plain' }), filename: `${stem}.ply` };
  }
  if (ext === 'glb') {
    const m = new THREE.Mesh(geometry, new THREE.MeshStandardMaterial({ color: 0xdce0e8, metalness: 0.5, roughness: 0.35 }));
    const buf = await new Promise((resolve, reject) =>
      new GLTFExporter().parse(m, resolve, reject, { binary: true })
    );
    return { blob: new Blob([buf], { type: 'model/gltf-binary' }), filename: `${stem}.glb` };
  }
  if (ext === 'svg') {
    const { lines2d, minX, minY, maxX, maxY } = extract2DSectionPolylines(geometry);
    const pad = 4;
    const w = (maxX - minX) + pad * 2;
    const h = (maxY - minY) + pad * 2;
    const pathD = lines2d.map(([x1, y1, x2, y2]) => `M${(x1 - minX + pad).toFixed(3)} ${(maxY - y1 + pad).toFixed(3)} L${(x2 - minX + pad).toFixed(3)} ${(maxY - y2 + pad).toFixed(3)}`).join(' ');
    const svg = `<?xml version="1.0" encoding="UTF-8"?>\n<svg xmlns="http://www.w3.org/2000/svg" width="${w.toFixed(2)}mm" height="${h.toFixed(2)}mm" viewBox="0 0 ${w.toFixed(2)} ${h.toFixed(2)}">\n  <path d="${pathD}" fill="none" stroke="#111113" stroke-width="0.35" stroke-linecap="round"/>\n</svg>\n`;
    return { blob: new Blob([svg], { type: 'image/svg+xml' }), filename: `${stem}.svg` };
  }
  if (ext === 'dxf') {
    const { lines2d } = extract2DSectionPolylines(geometry);
    const out = ['0', 'SECTION', '2', 'HEADER', '0', 'ENDSEC', '0', 'SECTION', '2', 'ENTITIES'];
    for (const [x1, y1, x2, y2] of lines2d) {
      out.push('0', 'LINE', '8', '0', '10', x1.toFixed(4), '20', y1.toFixed(4), '30', '0.0', '11', x2.toFixed(4), '21', y2.toFixed(4), '31', '0.0');
    }
    out.push('0', 'ENDSEC', '0', 'EOF');
    return { blob: new Blob([out.join('\n') + '\n'], { type: 'application/dxf' }), filename: `${stem}.dxf` };
  }
  throw new Error(`Unsupported export format: ${ext}`);
}
