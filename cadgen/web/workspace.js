import * as THREE from 'three';
import { STLLoader } from '/vendor/three/loaders/STLLoader.js';
import { OrbitControls } from '/vendor/three/controls/OrbitControls.js';
import {
  ensureBVHPatched,
  buildMeshTopology,
  segmentSTLFeatures,
  linkTreeToSegments,
  FeatureHighlighter,
  geometryToBinarySTL,
} from '/cad-engine.js';
import {
  getQuickPromptsForSegment,
  parseLocalChatCommand,
  executeOperations,
  syncTreeWithChanges,
  generateBrowserVBA,
} from '/cad-editor.js';

ensureBVHPatched();

const $ = s => document.querySelector(s);
const viewEl = $('#view');

/* ---------------- viewer ---------------- */
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x101011);
const camera = new THREE.PerspectiveCamera(45, 1, 0.1, 100000);
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
viewEl.appendChild(renderer.domElement);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.minPolarAngle = -Infinity;
controls.maxPolarAngle = Infinity;
controls.minAzimuthAngle = -Infinity;
controls.maxAzimuthAngle = Infinity;
controls.enablePan = true;
controls.enableZoom = true;
controls.autoRotateSpeed = 2.0;

scene.add(new THREE.HemisphereLight(0xffffff, 0x303038, 1.6));
const key = new THREE.DirectionalLight(0xffffff, 1.6);
key.position.set(1.2, 1.6, 1.4); scene.add(key);
const fill = new THREE.DirectionalLight(0xcfd8e3, 0.8);
fill.position.set(-1.2, -0.6, -0.8); scene.add(fill);
const rim = new THREE.DirectionalLight(0xeef6ff, 1.0);
rim.position.set(-1.4, 1.8, -1.4); scene.add(rim);

const highlighter = new FeatureHighlighter(scene);
const raycaster = new THREE.Raycaster();
const mouseNDC = new THREE.Vector2();

let mesh = null, grid = null, marker = null, wire = false, xray = false, meshCentre = null;
let lastSpan = 0;

function resize(){
  const w = viewEl.clientWidth, h = viewEl.clientHeight;
  if (!w || !h) return;
  renderer.setSize(w, h, false);
  const changed = Math.abs(camera.aspect - w / h) > .01;
  camera.aspect = w / h; camera.updateProjectionMatrix();
  if (changed && lastSpan) fitView(lastSpan);
}
new ResizeObserver(resize).observe(viewEl);

function applyMeshMaterialState(){
  if (!mesh) return;
  mesh.material.wireframe = wire;
  mesh.material.transparent = xray;
  mesh.material.opacity = xray ? 0.34 : 1.0;
  mesh.material.depthWrite = !xray;
  mesh.material.needsUpdate = true;
}

function frame(geo, { keepView = false, resetOriginal = true } = {}){
  viewEl.classList.add('has-model');
  ['fit','wire','rotate','cameraView','gridToggle','xrayToggle'].forEach(id => {
    if ($('#' + id)) $('#' + id).disabled = false;
  });
  if (mesh){
    if (mesh.geometry.disposeBoundsTree) mesh.geometry.disposeBoundsTree();
    scene.remove(mesh); mesh.geometry.dispose(); mesh.material.dispose();
  }
  if (grid && !keepView) { scene.remove(grid); grid = null; }
  if (marker){ scene.remove(marker); marker = null; }

  geo.computeVertexNormals();
  geo.computeBoundingBox();
  const bb = geo.boundingBox;
  const size = new THREE.Vector3(); bb.getSize(size);
  const ctr = new THREE.Vector3(); bb.getCenter(ctr);

  if (resetOriginal) {
    meshCentre = ctr.clone();
    geo.translate(-ctr.x, -ctr.y, -ctr.z);
    geo.computeBoundingBox();
    S.originalGeo = geo.clone();
    S.undoStack = [];
    S.redoStack = [];
    S.editCount = 0;
    S.meshEdited = false;
  }

  if (geo.computeBoundsTree) geo.computeBoundsTree();

  mesh = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({
    color: 0xe6ebf2,
    metalness: 0.88,
    roughness: 0.22,
    wireframe: wire,
    side: THREE.DoubleSide,
  }));
  applyMeshMaterialState();
  scene.add(mesh);

  const curSize = new THREE.Vector3();
  geo.boundingBox.getSize(curSize);
  const span = Math.max(curSize.x, curSize.y, curSize.z) || 1;
  if (!keepView) {
    grid = new THREE.GridHelper(span * 2.4, 24, 0x2c2c2c, 0x202020);
    grid.position.y = geo.boundingBox.min.y;
    grid.visible = gridVisible;
    scene.add(grid);
    lastSpan = span;
    fitView(span);
  } else {
    lastSpan = span;
  }

  const dimLabel = `${curSize.x.toFixed(1)} × ${curSize.y.toFixed(1)} × ${curSize.z.toFixed(1)} mm`;
  $('#viewNote').textContent = S.editCount ? `${dimLabel} · ${S.editCount} edit${S.editCount===1?'':'s'}` : dimLabel;
  $('#overviewSize').textContent = dimLabel;

  // Build topology + segment features
  S.topo = buildMeshTopology(geo);
  S.analysis = segmentSTLFeatures(S.topo, S.tree);

  updateEditorControls();
  renderOverviewLayers();
  renderLayerTree();
  refreshSelectionVisuals();
  resize();
}

function showMarker(box){
  if (marker){ scene.remove(marker); marker = null; }
  if (!box || !meshCentre) return;
  const [x0,y0,z0,x1,y1,z1] = box;
  const g = new THREE.BoxGeometry(Math.max(x1-x0,.2), Math.max(y1-y0,.2), Math.max(z1-z0,.2));
  const e = new THREE.LineSegments(new THREE.EdgesGeometry(g),
            new THREE.LineBasicMaterial({ color: 0xd8b26a }));
  e.position.set((x0+x1)/2 - meshCentre.x, (y0+y1)/2 - meshCentre.y, (z0+z1)/2 - meshCentre.z);
  marker = e; scene.add(e);
}

(function loop(){
  requestAnimationFrame(loop);
  controls.update();
  renderer.render(scene, camera);
})();

$('#wire').onclick = () => {
  wire = !wire; applyMeshMaterialState();
  $('#wire').setAttribute('aria-pressed', String(wire));
};
$('#xrayToggle').onclick = () => {
  xray = !xray; applyMeshMaterialState();
  $('#xrayToggle').setAttribute('aria-pressed', String(xray));
};
$('#fit').onclick = () => { if (lastSpan) fitView(lastSpan); };
$('#rotate').onclick = () => {
  controls.autoRotate = !controls.autoRotate;
  $('#rotate').setAttribute('aria-pressed', String(controls.autoRotate));
};

function fitView(span){
  const vertical = THREE.MathUtils.degToRad(camera.fov) / 2;
  const horizontal = Math.atan(Math.tan(vertical) * camera.aspect);
  if (mesh) mesh.geometry.computeBoundingSphere();
  const radius = mesh?.geometry.boundingSphere?.radius || span * .75;
  const distance = radius / Math.sin(Math.min(vertical, horizontal)) * 1.18;
  const named = {iso:[1.1,.95,1.4],front:[0,0,1],top:[0,1,0],right:[1,0,0]};
  const view = $('#cameraView').value;
  camera.up.set(0, view === 'top' ? 0 : 1, view === 'top' ? -1 : 0);
  camera.position.copy(new THREE.Vector3(...(named[view] || named.iso)).normalize().multiplyScalar(distance));
  camera.near = span / 500; camera.far = span * 60;
  camera.updateProjectionMatrix();
  controls.target.set(0, 0, 0); controls.update();
}

const loader = new STLLoader();
function showSTL(buf){ frame(loader.parse(buf)); }

/* ---------------- state ---------------- */
let S = {
  partId: null, tree: null, vba: '', checks: [], metrics: {}, verdict: '',
  inventor: false, sel: null, dirty: false,
  topo: null, analysis: null,
  hoveredSegId: null, selectedSegId: null,
  originalGeo: null, undoStack: [], redoStack: [],
  meshEdited: false, editCount: 0, serverOnline: false,
};

function esc(s){ return String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c])); }

function getSeg(id){
  if (!id || !S.analysis) return null;
  return S.analysis.segments.find(s => s.id === id) || null;
}

/* ---------------- Hover & Selection Synchronization ---------------- */
function setHoveredSeg(segId, cursor = null){
  const changed = S.hoveredSegId !== segId;
  S.hoveredSegId = segId;
  const seg = getSeg(segId);

  if (changed) {
    highlighter.setHover(S.topo, seg ? [seg] : []);
    viewEl.classList.toggle('hovering-part', !!seg);
    syncHoverClasses(segId);
  }

  const tip = $('#hoverTooltip');
  if (seg && cursor && cursor.fromCanvas) {
    const rect = viewEl.getBoundingClientRect();
    const x = Math.min(rect.width - 210, Math.max(12, cursor.clientX - rect.left + 14));
    const y = Math.min(rect.height - 70, Math.max(12, cursor.clientY - rect.top + 14));
    tip.style.left = `${x}px`;
    tip.style.top = `${y}px`;
    tip.innerHTML = `<strong>${esc(seg.name)}</strong><span>${esc(seg.subtitle || seg.kind)}</span><small>Click to select &amp; edit in chat</small>`;
    tip.hidden = false;
  } else if (seg && !cursor) {
    // Hovered from overview list: show centered top-right callout on canvas
    tip.style.left = 'auto';
    tip.style.right = '14px';
    tip.style.top = '12px';
    tip.innerHTML = `<strong>${esc(seg.name)}</strong><span>${esc(seg.subtitle || seg.kind)}</span><small>Click overview chip to lock &amp; edit</small>`;
    tip.hidden = false;
  } else if (!seg) {
    tip.hidden = true;
    tip.style.right = '';
  }
}

function syncHoverClasses(segId){
  document.querySelectorAll('#overviewLayers .layer-chip').forEach(el => {
    el.classList.toggle('hovered', el.dataset.seg === segId);
  });
  document.querySelectorAll('#segTree .layer-row').forEach(el => {
    el.classList.toggle('hovered', el.dataset.seg === segId);
  });
  const seg = getSeg(segId);
  document.querySelectorAll('#tree .feat').forEach(el => {
    const key = `${el.dataset.g}:${el.dataset.f}`;
    const linked = S.analysis?.treeLinks?.get(key) || [];
    const hit = !!(seg && linked.includes(seg.index));
    el.classList.toggle('hovered', hit);
  });
}

function refreshSelectionVisuals(){
  const seg = getSeg(S.selectedSegId);
  highlighter.setSelected(S.topo, seg ? [seg] : []);
  if (!seg && S.sel && S.tree) {
    const f = S.tree.groups?.[S.sel.g]?.features?.[S.sel.f];
    showMarker(f ? featureBox(f) : null);
  } else {
    showMarker(null);
  }

  document.querySelectorAll('#overviewLayers .layer-chip').forEach(el => {
    el.classList.toggle('selected', el.dataset.seg === S.selectedSegId);
  });
  document.querySelectorAll('#segTree .layer-row').forEach(el => {
    el.classList.toggle('sel', el.dataset.seg === S.selectedSegId);
  });

  const hud = $('#selectedHud');
  if (seg) {
    hud.innerHTML = `<strong>${esc(seg.name)}</strong> <span>${esc(seg.subtitle || '')}</span> <button type="button" id="hudClearSel" title="Clear selection">×</button>`;
    hud.hidden = false;
    $('#hudClearSel').onclick = (e) => { e.stopPropagation(); selectSegment(null); };
  } else {
    hud.hidden = true;
  }

  $('#overviewSelected').textContent = seg ? seg.name : 'None (hover to inspect)';
  updateChatContext();
}

function selectSegment(segId, { focusChat = false } = {}){
  S.selectedSegId = segId;
  const seg = getSeg(segId);
  if (seg?.treeRef) {
    S.sel = { g: seg.treeRef.g, f: seg.treeRef.f };
  } else if (!segId) {
    S.sel = null;
  }
  refreshSelectionVisuals();
  renderInspector();
  renderTreeSelectionOnly();
  if (focusChat && $('#chatInput') && !$('#chatInput').disabled) {
    $('#chatInput').focus();
  }
}

function renderTreeSelectionOnly(){
  document.querySelectorAll('#tree .feat').forEach(el => {
    const isSel = !!(S.sel && +el.dataset.g === S.sel.g && +el.dataset.f === S.sel.f);
    el.classList.toggle('sel', isSel);
  });
}

/* ---------------- Canvas BVH Raycasting ---------------- */
let pointerDownPos = null;
let pointerButtons = 0;

renderer.domElement.addEventListener('pointerdown', (e) => {
  pointerDownPos = { x: e.clientX, y: e.clientY };
  pointerButtons = e.buttons;
});

renderer.domElement.addEventListener('pointermove', (e) => {
  if (!mesh || !S.analysis || e.buttons !== 0) {
    if (e.buttons !== 0) setHoveredSeg(null);
    return;
  }
  const rect = renderer.domElement.getBoundingClientRect();
  mouseNDC.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
  mouseNDC.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;

  raycaster.setFromCamera(mouseNDC, camera);
  raycaster.firstHitOnly = true;
  const hits = raycaster.intersectObject(mesh, false);
  if (hits.length > 0 && hits[0].faceIndex != null) {
    const segIdx = S.analysis.faceToSegment[hits[0].faceIndex];
    const seg = S.analysis.segments[segIdx];
    setHoveredSeg(seg ? seg.id : null, { clientX: e.clientX, clientY: e.clientY, fromCanvas: true });
  } else {
    setHoveredSeg(null);
  }
});

renderer.domElement.addEventListener('pointerleave', () => setHoveredSeg(null));

renderer.domElement.addEventListener('pointerup', (e) => {
  if (!pointerDownPos || e.button !== 0 || !mesh || !S.analysis) return;
  const moved = Math.hypot(e.clientX - pointerDownPos.x, e.clientY - pointerDownPos.y);
  pointerDownPos = null;
  if (moved > 5) return; // Orbit drag, not click

  const rect = renderer.domElement.getBoundingClientRect();
  mouseNDC.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
  mouseNDC.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
  raycaster.setFromCamera(mouseNDC, camera);
  raycaster.firstHitOnly = true;
  const hits = raycaster.intersectObject(mesh, false);
  if (hits.length > 0 && hits[0].faceIndex != null) {
    const segIdx = S.analysis.faceToSegment[hits[0].faceIndex];
    const seg = S.analysis.segments[segIdx];
    selectSegment(seg ? seg.id : null, { focusChat: true });
  } else {
    selectSegment(null);
  }
});

/* ---------------- Overview & Layer UI ---------------- */
function shortDimForSeg(seg){
  if (seg.cylFit) return `Ø ${seg.cylFit.diameter.toFixed(1)} mm`;
  if (seg.isPlane && seg.editableParams?.elevation != null) return `Z ${seg.editableParams.elevation.toFixed(1)} mm`;
  return `${Math.round(seg.area)} mm²`;
}

function renderOverviewLayers(){
  const wrap = $('#overviewLayersWrap');
  const container = $('#overviewLayers');
  const segs = S.analysis?.segments || [];
  if (!segs.length) {
    wrap.hidden = true;
    container.innerHTML = '';
    return;
  }
  wrap.hidden = false;
  container.innerHTML = segs.map(seg => `
    <button type="button" class="layer-chip${S.selectedSegId === seg.id ? ' selected' : ''}${S.hoveredSegId === seg.id ? ' hovered' : ''}"
            data-seg="${esc(seg.id)}" title="${esc(seg.name)} — ${esc(seg.subtitle || '')}">
      <span class="swatch" style="background:${seg.color}"></span>
      <span>${esc(seg.name)}</span>
      <span class="dim">${esc(shortDimForSeg(seg))}</span>
    </button>
  `).join('');

  container.querySelectorAll('.layer-chip').forEach(el => {
    const id = el.dataset.seg;
    el.onpointerenter = () => setHoveredSeg(id, null);
    el.onpointerleave = () => setHoveredSeg(null);
    el.onclick = () => selectSegment(id, { focusChat: true });
  });
}

function renderLayerTree(){
  const el = $('#segTree');
  const meta = $('#segMeta');
  const segs = S.analysis?.segments || [];
  meta.textContent = segs.length ? `${segs.length} surface${segs.length===1?'':'s'}` : '';
  if (!segs.length) {
    el.innerHTML = '<div class="empty" style="padding:14px 4px;">Load an STL to automatically detect editable layers (inner bore, outer walls, holes, faces).</div>';
    return;
  }
  el.innerHTML = segs.map(seg => `
    <button type="button" class="layer-row${S.selectedSegId === seg.id ? ' sel' : ''}${S.hoveredSegId === seg.id ? ' hovered' : ''}" data-seg="${esc(seg.id)}">
      <span class="swatch" style="background:${seg.color}"></span>
      <span class="info">
        <strong>${esc(seg.name)}</strong>
        <small>${esc(seg.subtitle || '')}</small>
      </span>
      <span class="edit-pill">${S.selectedSegId === seg.id ? 'Selected' : 'Edit'}</span>
    </button>
  `).join('');

  el.querySelectorAll('.layer-row').forEach(row => {
    const id = row.dataset.seg;
    row.onpointerenter = () => setHoveredSeg(id, null);
    row.onpointerleave = () => setHoveredSeg(null);
    row.onclick = () => selectSegment(id, { focusChat: true });
  });
}

/* ---------------- Chat Box & Editing ---------------- */
function updateEditorControls(){
  const hasMesh = !!mesh;
  $('#chatInput').disabled = !hasMesh;
  $('#chatSend').disabled = !hasMesh;
  $('#dlStl').disabled = !hasMesh;
  $('#hdrDlStl').disabled = !hasMesh;
  $('#undoBtn').disabled = !S.undoStack.length;
  $('#redoBtn').disabled = !S.redoStack.length;
  $('#resetMeshBtn').disabled = !hasMesh || !S.editCount;
  $('#editBadge').hidden = !S.editCount;
  if (S.editCount) $('#editBadge').textContent = `${S.editCount} edit${S.editCount===1?'':'s'}`;
}

function updateChatContext(){
  const seg = getSeg(S.selectedSegId);
  const pill = $('#chatTargetPill');
  const clearBtn = $('#chatClearTarget');
  if (seg) {
    pill.textContent = `${seg.name} · ${shortDimForSeg(seg)}`;
    pill.classList.add('has-target');
    clearBtn.hidden = false;
    $('#chatInput').placeholder = `Edit ${seg.name} (e.g. "set diameter to 14 mm", "extrude +4 mm", "remove")…`;
  } else {
    pill.textContent = mesh ? 'Whole Part' : 'No STL loaded';
    pill.classList.remove('has-target');
    clearBtn.hidden = true;
    $('#chatInput').placeholder = mesh
      ? 'Hover & click any feature, or edit whole part (e.g. "cut 8 mm center hole", "scale 1.2x")…'
      : 'Import an STL or load a sample ring to start editing…';
  }

  const chipsEl = $('#chatChips');
  const chips = mesh ? getQuickPromptsForSegment(seg, S.analysis) : [];
  chipsEl.innerHTML = chips.map(c => `<button type="button" class="chat-chip" data-prompt="${esc(c.prompt)}">${esc(c.label)}</button>`).join('');
  chipsEl.querySelectorAll('.chat-chip').forEach(btn => {
    btn.onclick = () => {
      $('#chatInput').value = btn.dataset.prompt;
      handleChatSubmit(btn.dataset.prompt);
    };
  });
}

function appendChatMessage(role, text, badge = null){
  const log = $('#chatLog');
  const div = document.createElement('div');
  div.className = `chat-msg ${role}`;
  const bLabel = badge || (role === 'user' ? 'You' : role === 'error' ? 'Error' : 'CAD Engine');
  div.innerHTML = `<span class="msg-badge">${esc(bLabel)}</span><p>${esc(text)}</p>`;
  log.appendChild(div);
  log.scrollTop = log.scrollHeight;
}

function pushUndoSnapshot(){
  if (!mesh) return;
  S.undoStack.push({
    geo: mesh.geometry.clone(),
    tree: S.tree ? JSON.parse(JSON.stringify(S.tree)) : null,
    vba: S.vba,
    selectedSegId: S.selectedSegId,
    editCount: S.editCount,
  });
  if (S.undoStack.length > 30) S.undoStack.shift();
  S.redoStack = [];
}

function applyUndo(){
  if (!S.undoStack.length) return;
  S.redoStack.push({
    geo: mesh.geometry.clone(),
    tree: S.tree ? JSON.parse(JSON.stringify(S.tree)) : null,
    vba: S.vba,
    selectedSegId: S.selectedSegId,
    editCount: S.editCount,
  });
  const prev = S.undoStack.pop();
  S.tree = prev.tree;
  S.vba = prev.vba;
  S.selectedSegId = prev.selectedSegId;
  S.editCount = prev.editCount;
  S.meshEdited = S.editCount > 0;
  renderedCode = null;
  frame(prev.geo, { keepView: true, resetOriginal: false });
  render();
  appendChatMessage('assistant', 'Reverted to previous geometry state.', 'Undo');
}

function applyRedo(){
  if (!S.redoStack.length) return;
  S.undoStack.push({
    geo: mesh.geometry.clone(),
    tree: S.tree ? JSON.parse(JSON.stringify(S.tree)) : null,
    vba: S.vba,
    selectedSegId: S.selectedSegId,
    editCount: S.editCount,
  });
  const nxt = S.redoStack.pop();
  S.tree = nxt.tree;
  S.vba = nxt.vba;
  S.selectedSegId = nxt.selectedSegId;
  S.editCount = nxt.editCount;
  S.meshEdited = S.editCount > 0;
  renderedCode = null;
  frame(nxt.geo, { keepView: true, resetOriginal: false });
  render();
  appendChatMessage('assistant', 'Restored redone geometry state.', 'Redo');
}

function resetToOriginal(){
  if (!S.originalGeo) return;
  pushUndoSnapshot();
  S.editCount = 0;
  S.meshEdited = false;
  frame(S.originalGeo.clone(), { keepView: true, resetOriginal: false });
  render();
  appendChatMessage('assistant', 'Restored original imported STL geometry.', 'Reset');
}

async function handleChatSubmit(rawText){
  const text = (rawText ?? $('#chatInput').value).trim();
  if (!text || !mesh) return;
  $('#chatInput').value = '';
  appendChatMessage('user', text);

  const selectedSeg = getSeg(S.selectedSegId);
  let parsed = parseLocalChatCommand(text, selectedSeg, S.analysis);

  if (parsed.ok && parsed.clientAction) {
    if (parsed.clientAction === 'undo') applyUndo();
    else if (parsed.clientAction === 'redo') applyRedo();
    else if (parsed.clientAction === 'reset') resetToOriginal();
    else if (parsed.clientAction === 'export_stl') downloadCurrentSTL();
    return;
  }

  // Try backend /api/chat (LLM-assisted) when local parser didn't match or when online
  let serverReply = null;
  let serverVba = null;
  if (!parsed.ok && S.serverOnline) {
    try {
      const res = await fetch('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          part_id: S.partId || 'part',
          message: text,
          selected_feature: selectedSeg ? {
            id: selectedSeg.id, name: selectedSeg.name, kind: selectedSeg.kind,
            subtitle: selectedSeg.subtitle, editableParams: selectedSeg.editableParams,
          } : null,
          features: (S.analysis?.segments || []).map(s => ({
            id: s.id, name: s.name, kind: s.kind, subtitle: s.subtitle, editableParams: s.editableParams,
          })),
          tree: S.tree,
        }),
      });
      if (res.ok) {
        const data = await res.json();
        if (data.ok && Array.isArray(data.operations) && data.operations.length) {
          parsed = { ok: true, operations: data.operations, reply: data.reply };
          serverReply = data.reply;
          serverVba = data.vba || null;
        }
      }
    } catch (_) {}
  }

  if (!parsed.ok) {
    appendChatMessage('error', parsed.error || 'Could not understand that edit command.');
    return;
  }

  const prevKind = selectedSeg?.kind;
  const prevName = selectedSeg?.name;
  pushUndoSnapshot();

  try {
    const result = await executeOperations(parsed.operations, {
      geometry: mesh.geometry,
      topo: S.topo,
      analysis: S.analysis,
      selectedSeg,
      tree: S.tree,
    });

    if (!result.ok) {
      S.undoStack.pop();
      updateEditorControls();
      appendChatMessage('error', result.error || 'Geometry edit failed.');
      return;
    }

    S.editCount++;
    S.meshEdited = true;
    const treeTouched = syncTreeWithChanges(S.tree, result.changedParams || [], S.analysis);
    if (treeTouched) { S.dirty = true; S.checks = []; }

    frame(result.geometry, { keepView: true, resetOriginal: false });

    // Re-match previously selected feature after re-segmentation
    if (prevName || prevKind) {
      const rematch = S.analysis.segments.find(s => s.name === prevName) ||
                      S.analysis.segments.find(s => s.kind === prevKind);
      if (rematch) {
        S.selectedSegId = rematch.id;
        refreshSelectionVisuals();
      }
    }

    // Update Inventor VBA macro live
    if (serverVba) {
      S.vba = serverVba;
    } else if (S.serverOnline && treeTouched && S.tree && S.partId) {
      try {
        const vr = await (await fetch('/api/validate', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ part_id: S.partId, tree: S.tree }),
        })).json();
        if (vr && !vr.error && vr.vba) {
          S.tree = vr.tree || S.tree;
          S.vba = vr.vba;
          S.checks = vr.checks || [];
          S.metrics = vr.metrics || S.metrics;
          S.verdict = vr.verdict || S.verdict;
          S.dirty = false;
        } else {
          S.vba = generateBrowserVBA(S.partId, S.analysis, S.topo);
        }
      } catch (_) {
        S.vba = generateBrowserVBA(S.partId, S.analysis, S.topo);
      }
    } else {
      S.vba = generateBrowserVBA(S.partId, S.analysis, S.topo);
    }

    renderedCode = null;
    renderInspector();
    render();

    const msg = result.summaryLines.length
      ? result.summaryLines.join(' · ')
      : (serverReply || 'Applied geometry edit.');
    appendChatMessage('success', msg, 'Applied');
    notify(msg);
  } catch (err) {
    S.undoStack.pop();
    updateEditorControls();
    appendChatMessage('error', `Edit error: ${err.message || err}`);
  }
}

$('#chatForm').addEventListener('submit', (e) => {
  e.preventDefault();
  handleChatSubmit();
});
$('#chatClearTarget').onclick = () => selectSegment(null);
$('#chatToggleBtn').onclick = () => {
  const collapsed = $('#chatDock').classList.toggle('collapsed');
  $('#chatToggleBtn').textContent = collapsed ? 'Show' : 'Hide';
  $('#chatToggleBtn').setAttribute('aria-expanded', String(!collapsed));
};
$('#undoBtn').onclick = applyUndo;
$('#redoBtn').onclick = applyRedo;
$('#resetMeshBtn').onclick = resetToOriginal;

function downloadCurrentSTL(){
  if (!mesh) return;
  const buf = geometryToBinarySTL(mesh.geometry);
  const blob = new Blob([buf], { type: 'model/stl' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  const base = (S.partId || 'part').replace(/\.stl$/i, '');
  a.download = `${base}${S.editCount ? '_edited' : ''}.stl`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  notify('Downloaded binary STL');
}
$('#dlStl').onclick = downloadCurrentSTL;
$('#hdrDlStl').onclick = downloadCurrentSTL;

/* ---------------- Highlighting VBA & Metrics ---------------- */
function highlight(vba){
  return vba.split('\n').map(line => {
    const q = line.indexOf("'");
    let code = q >= 0 ? line.slice(0, q) : line;
    const cmt = q >= 0 ? line.slice(q) : '';
    const strings = [];
    code = code.replace(/"([^"]*)"/g, (m, s) => {
      strings.push(s);
      return `\x00STR${strings.length - 1}\x00`;
    });
    code = esc(code)
      .replace(/\b(\d+\.?\d*)\b/g, '<span class="n">$1</span>')
      .replace(/\b(Sub|End|Dim|Set|Call|Const|As|Public|Private|If|Then|For|Next|To|Step|Exit|On|Error|GoTo|New|ByVal|Double|Long|String|Boolean)\b/g,
               '<span class="k">$1</span>');
    code = code.replace(/\x00STR(\d+)\x00/g, (m, idx) => '<span class="s">&quot;' + esc(strings[idx]) + '&quot;</span>');
    return code + (cmt ? '<span class="c">' + esc(cmt) + '</span>' : '');
  }).join('\n');
}

function checkFor(gname, idx){
  return S.checks.find(c => c.group === gname && c.index === idx) || null;
}

let hudVisible = true;
function renderMetricsHud(m, vText) {
  const hud = $('#metricsHud');
  if (!hud) return;
  if (!hudVisible || (!S.tree && !m.iou && !m.iou_global)) {
    hud.style.display = 'none';
    return;
  }
  const measured = value => value == null || !Number.isFinite(Number(value)) ? null : Number(value);
  const iouG = measured(m.iou_global ?? m.iou);
  const iouD = measured(m.iou_detail);
  const sil = measured(m.silhouette_iou);
  const fine = measured(m.fine_iou);
  const pat = measured(m.pattern_consistency);
  let volume = measured(m.volume_error_pct);
  if (volume == null && m.mesh_volume_mm3 > 0 && m.recon_volume_mm3 != null)
    volume = Math.abs(m.recon_volume_mm3 - m.mesh_volume_mm3) / m.mesh_volume_mm3 * 100;
  const metric = (name, target, value, threshold, lower = false) => ({
    name, target, val: value == null ? '—' : lower ? Math.abs(value).toFixed(1) + '%' : value.toFixed(4),
    status: value == null ? 'N/A' : (lower ? Math.abs(value) < threshold : value >= threshold) ? 'PASS' : 'FAIL'
  });
  const rows = [
    metric('Global shape IoU', '≥ 0.90', iouG, .90),
    metric('Fine / edge IoU', '≥ 0.70', fine, .70),
    metric('Silhouette overlap', '≥ 0.85', sil, .85),
    metric('Cavity / detail IoU', '≥ 0.65', iouD, .65),
    metric('Pattern consistency', '≥ 0.85', pat, .85),
    metric('Volume deviation', '< 5%', volume, 5, true),
  ];

  const vt = vText || 'AUDIT';
  const badgeCls = vt.includes('PASS') ? 'pass' : (vt.includes('REJECT') || vt.includes('FAIL') || vt.includes('ERROR')) ? 'fail' : 'warn';

  hud.innerHTML = `
    <div class="hud-header">
      <span class="hud-title">Reconstruction Audit</span>
      <span class="hud-badge ${badgeCls}">${esc(vt)}</span>
    </div>
    <table class="hud-table">
      <thead>
        <tr>
          <th>Metric</th>
          <th style="text-align:right">Target</th>
          <th style="text-align:right">Measured</th>
          <th style="text-align:right">Status</th>
        </tr>
      </thead>
      <tbody>
        ${rows.map(r => `
          <tr>
            <td class="name">${esc(r.name)}</td>
            <td style="text-align:right;color:var(--fg-faint)">${esc(r.target)}</td>
            <td class="val">${esc(r.val)}</td>
            <td class="st ${r.status}">${r.status}</td>
          </tr>
        `).join('')}
      </tbody>
    </table>
  `;
  hud.style.display = 'block';
}

function render(){
  $('#hdrPart').textContent = S.partId || 'Untitled workspace';
  if ($('#dl')) $('#dl').disabled = !S.vba;
  if ($('#copy')) $('#copy').disabled = !S.vba;
  if ($('#btnCheck')) $('#btnCheck').disabled = !S.tree || !S.serverOnline;
  if ($('#btnRefine')) $('#btnRefine').disabled = !S.tree || !S.serverOnline;
  if ($('#btnBuild')) $('#btnBuild').disabled = (!S.tree && !S.vba) || !S.partId;

  const m = S.metrics || {};
  const qg = (S.tree && S.tree.measurements && S.tree.measurements.quality_gate) || {};
  const vText = qg.verdict || S.verdict || '';
  const iouG = m.iou_global != null ? Number(m.iou_global) : (m.iou != null ? Number(m.iou) : null);
  const iouD = m.iou_detail != null ? Number(m.iou_detail) : null;
  const sil = m.silhouette_iou != null ? Number(m.silhouette_iou) : null;

  if (vText) {
    const isPass = vText.includes('PASS');
    const isFail = vText.includes('REJECT') || vText.includes('FAIL') || vText.includes('ERROR');
    const vColor = isPass ? 'var(--ok)' : isFail ? 'var(--bad)' : 'var(--warn)';
    let stats = '';
    if (iouG != null) stats += ` · Global ${iouG.toFixed(3)}`;
    if (iouD != null) stats += ` · Detail ${iouD.toFixed(3)}`;
    if (sil != null) stats += ` · Sil ${sil.toFixed(3)}`;
    $('#geoMeta').innerHTML = `<b style="color:${vColor}">${esc(vText)}</b>${stats}${S.editCount ? ` · ${S.editCount} browser edit(s)` : ''}`;
  } else if (mesh) {
    const nSegs = S.analysis?.segments?.length || 0;
    $('#geoMeta').textContent = `${S.partId || 'STL loaded'} · ${nSegs} editable layers detected`;
  } else {
    $('#geoMeta').textContent = 'Ready when you are';
  }
  renderMetricsHud(m, vText);

  const groups = (S.tree && S.tree.groups) || [];
  const nf = groups.reduce((a,g)=>a+(g.features||[]).length,0);
  const segCount = S.analysis?.segments?.length || 0;
  const meas = (S.tree && S.tree.measurements) || {};
  const nfail = S.checks.filter(c=>c.status==='FAIL').length;
  const axisStr = meas.base_axis ? ` · Axis ${meas.base_axis}` : '';
  const failStr = (S.checks.length && nfail) ? ` · ${nfail} failing` : '';
  $('#treeMeta').textContent = groups.length ? `${nf} feature${nf === 1 ? '' : 's'}${axisStr}${failStr}` : '';
  $('#qualityEmpty').hidden = !!S.tree;
  $('#overviewFeatures').textContent = mesh ? `${segCount} layers${nf ? ` · ${nf} CAD` : ''}` : '—';
  $('#overviewFit').textContent = S.meshEdited ? 'Browser edited' : iouG == null ? (mesh ? 'Browser CAD' : '—') : (iouG * 100).toFixed(1) + '% IoU';
  $('#reportDownload').disabled = !S.tree && !S.analysis;
  $('.validation-scope').hidden = !S.tree;
  if (S.tree) {
    $('.validation-scope strong').textContent = S.dirty ? 'Unvalidated edits' : 'Estimated reconstruction';
    $('.validation-scope p').textContent = S.dirty ? 'Feature parameters changed. Re-validate on server when ready.' : 'These checks evaluate the internal feature model.';
  }
  if (S.dirty) $('#metricsHud').style.display = 'none';

  $('#tree').innerHTML = groups.length ? groups.map((g,gi)=>{
    const rows = (g.features||[]).map((f,fi)=>{
      const c = checkFor(g.name, fi);
      const st = c ? c.status : '';
      const detail = c
        ? (c.check === 'geometric'
            ? (c.iou == null ? '' : 'IoU ' + c.iou)
            : (c.measured == null ? '' : `${c.expected} vs ${c.measured}`))
        : '';
      return `<div class="feat${S.sel && S.sel.g===gi && S.sel.f===fi ? ' sel':''}"
                   data-g="${gi}" data-f="${fi}" role="button" tabindex="0" aria-label="Inspect ${esc(f.kind)}">
        <span class="dot ${st||'UNKNOWN'}" style="${st?'':'opacity:.25'}"></span>
        <span class="k">${esc(f.kind)}</span>
        <span class="v">${esc(detail)}</span></div>`;
    }).join('');
    return `<div class="grp-card${g.confidence<0.7?' low':''}">
        <div class="grp-hdr">
          <span class="nm">${esc(g.name)}</span>
          <span class="op-badge ${esc(g.op || 'feat').toLowerCase()}">${esc(g.op || 'feat')}</span>
          <span class="cf">${(g.features||[]).length} · ${Number(g.confidence ?? 1).toFixed(2)}</span>
        </div>
        ${g.note?`<span class="note">${esc(g.note)}</span>`:''}
        <div class="feat-list">${rows}</div>
      </div>`;
  }).join('') : '<div class="inspector-empty"><span aria-hidden="true">◇</span><h3>Interactive Layers Ready</h3><p>Use the STL Geometry Layers above (or hover directly in 3D) to select and edit any part in chat.</p></div>';

  $('#tree').querySelectorAll('.feat').forEach(el=>{
    const gi = +el.dataset.g, fi = +el.dataset.f;
    const key = `${gi}:${fi}`;
    el.onkeydown = e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); el.click(); } };
    el.onpointerenter = () => {
      const segIds = S.analysis?.treeLinks?.get(key) || [];
      if (segIds.length) {
        setHoveredSeg(S.analysis.segments[segIds[0]]?.id || null, null);
      } else {
        const f = S.tree?.groups?.[gi]?.features?.[fi];
        showMarker(f ? featureBox(f) : null);
      }
    };
    el.onpointerleave = () => {
      setHoveredSeg(null);
      if (!S.selectedSegId) showMarker(null);
    };
    el.onclick = () => {
      S.sel = { g: gi, f: fi };
      const segIds = S.analysis?.treeLinks?.get(key) || [];
      if (segIds.length) {
        selectSegment(S.analysis.segments[segIds[0]]?.id || null, { focusChat: true });
      } else {
        S.selectedSegId = null;
        refreshSelectionVisuals();
        renderInspector();
        renderTreeSelectionOnly();
      }
    };
  });

  renderCode();
  updateEditorControls();
  updateChatContext();
}

let renderedCode = null;
function renderCode(){
  $('#codeFilename').textContent = S.vba ? (S.partId || 'part') + '.vba' : 'Inventor macro';
  $('#codeMeta').textContent = S.vba ? `${S.vba.split('\n').length} lines · VBA` : 'VBA · Read only';
  $('#codeState').textContent = S.dirty ? 'Updated in browser' : S.vba ? 'Generated macro' : 'Waiting for a part';
  if (renderedCode === S.vba) return;
  renderedCode = S.vba;
  $('#code').innerHTML = S.vba
    ? highlight(S.vba).split('\n').map((line,i) => `<div class="code-line"><span class="line-number" aria-hidden="true">${i+1}</span><code>${line || ' '}</code></div>`).join('')
    : '<div class="code-empty"><span aria-hidden="true">{ }</span><h3>Your code, in plain sight.</h3><p>Import or edit an STL to inspect its Inventor VBA macro.</p></div>';
  $('#code').scrollTop = 0; $('#code').scrollLeft = 0;
}

const NUMERIC = ['thickness','width','depth','radius','diameter','height',
  'sweep_deg','start_deg','angle','r_inner','r_outer','tilt_deg','azimuth_deg',
  'z_from','z_to','z_base','z_top','z_bottom','cx','cy','cz','x1','y1','x2','y2',
  'inner_diameter','length'];

function renderInspector(){
  const el = $('#insp');
  const seg = getSeg(S.selectedSegId);
  const f = (S.sel && S.tree) ? S.tree.groups?.[S.sel.g]?.features?.[S.sel.f] : null;
  const g = (S.sel && S.tree) ? S.tree.groups?.[S.sel.g] : null;

  if (!seg && !f) { el.innerHTML = ''; return; }

  // If a segmented STL layer is selected, show its live dimensions + quick edit input
  if (seg) {
    const c = seg.cylFit;
    const ep = seg.editableParams || {};
    const paramRows = Object.entries(ep).map(([k, v]) => `
      <div class="kv"><label for="seg-param-${esc(k)}">${esc(k)}</label>
      <input id="seg-param-${esc(k)}" data-segk="${esc(k)}" value="${Number(v).toFixed(2)}" ${k === 'area_mm2' || k === 'elevation' ? 'readonly style="opacity:.65"' : ''}></div>
    `).join('');

    el.innerHTML = `
      <div class="verdictline">
        <div><strong>${esc(seg.name)}</strong><br><span style="color:var(--fg-faint);font-size:10px">${esc(seg.subtitle || '')}</span></div>
        <button class="sm" id="iEditChat">Edit in chat →</button>
      </div>
      <div class="body">${paramRows || '<span style="color:var(--fg-faint)">Use the chat box below to extrude, offset, or cut features.</span>'}</div>
      <div class="actions">
        ${c ? `<button class="sm primary" id="iSegApply">Apply dimensions</button>` : ''}
        <button class="sm" id="iSegExtrude">+2 mm</button>
        <button class="sm" id="iSegPush">-2 mm</button>
        <button class="sm" id="iSegClear" style="margin-left:auto">Deselect</button>
      </div>
    `;
    $('#iEditChat').onclick = () => $('#chatInput')?.focus();
    $('#iSegClear').onclick = () => selectSegment(null);
    $('#iSegExtrude').onclick = () => handleChatSubmit(c ? 'increase diameter by 2 mm' : 'extrude +2 mm');
    $('#iSegPush').onclick = () => handleChatSubmit(c ? 'decrease diameter by 2 mm' : 'push -2 mm');
    if ($('#iSegApply')) {
      $('#iSegApply').onclick = () => {
        const diaIn = el.querySelector('input[data-segk="diameter"]');
        const radIn = el.querySelector('input[data-segk="radius"]');
        const hIn = el.querySelector('input[data-segk="height"], input[data-segk="length"]');
        const cmds = [];
        if (diaIn && Number.isFinite(parseFloat(diaIn.value)) && Math.abs(parseFloat(diaIn.value) - ep.diameter) > 1e-3) {
          cmds.push(`set diameter to ${parseFloat(diaIn.value)} mm`);
        } else if (radIn && Number.isFinite(parseFloat(radIn.value)) && Math.abs(parseFloat(radIn.value) - ep.radius) > 1e-3) {
          cmds.push(`set radius to ${parseFloat(radIn.value)} mm`);
        } else if (hIn && Number.isFinite(parseFloat(hIn.value))) {
          cmds.push(`set height to ${parseFloat(hIn.value)} mm`);
        }
        if (cmds.length) handleChatSubmit(cmds[0]);
      };
    }
    return;
  }

  // Fallback: tree feature inspector
  const c = checkFor(g.name, S.sel.f);
  let vline = '<span style="color:var(--fg-faint)">not checked yet</span>';
  if (c){
    const col = c.status==='PASS'?'var(--ok)':c.status==='FAIL'?'var(--bad)':'var(--unk)';
    if (c.check === 'geometric')
      vline = `<b style="color:${col}">${c.status}</b> · local IoU ${c.iou ?? '-'}`;
    else if (c.check === 'parametric')
      vline = `<b style="color:${col}">${c.status}</b> · expected ${c.expected} · measured ${c.measured ?? '-'}`;
    else
      vline = `<b style="color:${col}">${c.status}</b> · ${esc(c.reason||'')}`;
  }

  const fields = Object.keys(f).filter(k => k!=='kind' && NUMERIC.includes(k));
  el.innerHTML = `
    <div class="verdictline">${esc(g.name)} / ${esc(f.kind)} &nbsp; ${vline}</div>
    <div class="body">${fields.map(k=>`
      <div class="kv"><label for="parameter-${esc(k)}">${esc(k)}</label>
      <input id="parameter-${esc(k)}" data-k="${esc(k)}" value="${Number(f[k]).toFixed(4)}"></div>`).join('')
      || '<span style="color:var(--fg-faint)">no editable parameters</span>'}</div>
    <div class="actions">
      <button class="sm" id="iAccept">Accept</button>
      <button class="sm" id="iApply">Apply edits</button>
      <button class="sm" id="iReject">Reject feature</button>
      <span style="margin-left:auto"><button class="sm primary" id="iRerun">Re-validate</button></span>
    </div>`;

  showMarker(featureBox(f));
  $('#iAccept').onclick = () => { S.sel = null; renderInspector(); render(); };
  $('#iReject').onclick = () => {
    S.tree.groups[S.sel.g].features.splice(S.sel.f, 1);
    if (!S.tree.groups[S.sel.g].features.length) S.tree.groups.splice(S.sel.g,1);
    S.sel = null; S.dirty = true; S.checks = [];
    renderInspector(); render();
  };
  $('#iApply').onclick = () => {
    el.querySelectorAll('input[data-k]').forEach(inp=>{
      const v = parseFloat(inp.value);
      if (Number.isFinite(v)) f[inp.dataset.k] = v;
    });
    S.dirty = true; S.checks = [];
    renderInspector(); render();
  };
  $('#iRerun').onclick = () => revalidate();
}

function featureBox(f){
  const B = 1e9;
  switch(f.kind){
    case 'pocket': case 'prism': {
      if (!f.outline || !f.outline.length) return null;
      const xs=f.outline.map(p=>p[0]), ys=f.outline.map(p=>p[1]);
      return [Math.min(...xs),Math.min(...ys),Math.min(f.z_from,f.z_to),
              Math.max(...xs),Math.max(...ys),Math.max(f.z_from,f.z_to)]; }
    case 'plate': {
      if (f.outline && f.outline.length){
        const xs=f.outline.map(p=>p[0]), ys=f.outline.map(p=>p[1]);
        return [Math.min(...xs),Math.min(...ys),f.cz-f.thickness/2,
                Math.max(...xs),Math.max(...ys),f.cz+f.thickness/2]; }
      return [f.cx-f.width/2,f.cy-f.depth/2,f.cz-f.thickness/2,
              f.cx+f.width/2,f.cy+f.depth/2,f.cz+f.thickness/2]; }
    case 'hole':
      return [f.cx-f.radius,f.cy-f.radius,-B,f.cx+f.radius,f.cy+f.radius,B];
    case 'boss':
      return [f.cx-f.diameter/2,f.cy-f.diameter/2,f.z_base,
              f.cx+f.diameter/2,f.cy+f.diameter/2,f.z_base+f.height];
    case 'straight_slot': {
      const h=f.width/2;
      return [Math.min(f.x1,f.x2)-h,Math.min(f.y1,f.y2)-h,-B,
              Math.max(f.x1,f.x2)+h,Math.max(f.y1,f.y2)+h,B]; }
    case 'arc_slot': {
      const h=f.width/2, cx=f.cx||0, cy=f.cy||0, out=[];
      for(let i=0;i<24;i++){
        const a=(f.start_deg+f.sweep_deg*i/23)*Math.PI/180;
        out.push([cx+f.radius*Math.cos(a), cy+f.radius*Math.sin(a)]);
      }
      const xs=out.map(p=>p[0]), ys=out.map(p=>p[1]);
      return [Math.min(...xs)-h,Math.min(...ys)-h,-B,
              Math.max(...xs)+h,Math.max(...ys)+h,B]; }
    case 'tilted_tube':
      return [f.cx-f.r_outer*2,f.cy-f.r_outer*2,f.z_bottom,
              f.cx+f.r_outer*2,f.cy+f.r_outer*2,f.z_top];
    default: return null;
  }
}

/* ---------------- server calls ---------------- */
function busy(on, msg){
  if ($('#btnCheck')) $('#btnCheck').disabled = on || !S.tree || !S.serverOnline;
  if ($('#btnRefine')) $('#btnRefine').disabled = on || !S.tree || !S.serverOnline;
  if ($('#btnBuild')) $('#btnBuild').disabled = on || !S.partId || (!S.tree && !S.vba);
  if (msg) $('#geoMeta').textContent = msg;
}

async function checkInventor(){
  try{
    const r = await (await fetch('/api/build/status')).json();
    S.inventor = !!r.available;
    $('#inventorStatus').textContent = r.available
      ? `Inventor connected (${r.version || 'Ready'})`
      : 'Export Edited STL or VBA to run in Inventor.';
  }catch(_){
    S.inventor = false;
    $('#inventorStatus').textContent = 'Browser CAD ready · Export STL or VBA.';
  }
}

async function copyToClipboard(text) {
  try { await navigator.clipboard.writeText(text); return true; }
  catch (_) {
    try {
      const ta = document.createElement('textarea');
      ta.value = text; ta.style.position = 'fixed'; ta.style.opacity = '0';
      document.body.appendChild(ta); ta.select(); document.execCommand('copy'); ta.remove();
      return true;
    } catch (_) { return false; }
  }
}

let modalTrigger = null;
function showBuildModal({ title, html }) {
  modalTrigger = document.activeElement;
  $('#modalTitle').textContent = title || 'Build in Inventor';
  $('#modalBody').innerHTML = html || '';
  $('#buildModal').classList.add('open');
  $('#modalClose').focus();
}

function hideBuildModal() {
  $('#buildModal').classList.remove('open');
  modalTrigger?.focus();
}

function showInventorInstructions(reason = ''){
  showBuildModal({title:'Continue in Inventor', html:`
    <p class="dialog-intro">Your macro is ready. Open it in Autodesk Inventor on Windows to create the part.</p>
    <ol class="build-steps"><li><strong>Download the VBA macro</strong><span>Save the generated code using the button below.</span></li><li><strong>Open the VBA editor</strong><span>In Inventor, press <kbd>Alt + F11</kbd> and insert a standard module.</span></li><li><strong>Build and review</strong><span>Paste the macro into the module, run Main, then inspect the resulting part before saving.</span></li></ol>
    ${reason ? `<p class="dialog-note">${esc(reason)}</p>` : ''}`});
}

async function buildLive(){
  if (!S.partId) { notify('Please load or upload a model first.'); return; }
  if (!S.inventor) {
    await checkInventor();
    if (!S.inventor) {
      showInventorInstructions('A live Autodesk Inventor connection is not available on this server.');
      return;
    }
  }
  busy(true, 'Building in Autodesk Inventor…');
  try {
    const response = await fetch('/api/build/' + encodeURIComponent(S.partId), {
      method:'POST', headers:{'Content-Type':'application/json'},
      body:JSON.stringify({time_budget_s:240,tree:S.tree})
    });
    const r = await response.json();
    if (!response.ok || (!r.ok && (r.built || 0) === 0)) {
      showInventorInstructions(r.reason || r.error || 'The live build could not be completed.');
      return;
    }
    if (r.ipt_url) {
      S.iptUrl = r.ipt_url;
      $('#dlIpt').style.display = 'inline-block';
      $('#dlIpt').disabled = false;
      $('#modalDlIpt').style.display = 'inline-block';
    }
    $('#geoMeta').textContent = `Built ${r.built} features · ${r.failed || 0} failed`;
    showBuildModal({
      title: 'Inventor Build Complete',
      html: `<p class="dialog-intro">Built <strong>${esc(r.built)}</strong> native Inventor features.</p>`,
    });
  } catch (error) { showInventorInstructions('The live build request failed: ' + error.message); }
  finally { busy(false); }
}
$('#btnBuild').onclick = buildLive;

async function revalidate(){
  if (!S.tree || !S.partId) return;
  busy(true, 'checking features…');
  try{
    const r = await (await fetch('/api/validate', {
      method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({ part_id:S.partId, tree:S.tree })})).json();
    if (r.error){ $('#geoMeta').textContent = 'error: ' + r.error; return; }
    S.tree = r.tree; S.vba = r.vba; S.checks = r.checks || [];
    S.metrics = r.metrics || {}; S.verdict = r.verdict; S.dirty = false;
  } catch (error) { notify('Validation failed: ' + error.message); return; } finally { busy(false); }
  renderInspector(); render();
}

async function autofix(){
  if (!S.tree || !S.partId) return;
  busy(true, 'running correction loop…');
  let note = '';
  try{
    const r = await (await fetch('/api/refine', {
      method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({ part_id:S.partId, tree:S.tree })})).json();
    if (r.error){ $('#geoMeta').textContent = 'error: ' + r.error; return; }
    S.tree = r.tree; S.vba = r.vba; S.checks = r.checks || [];
    S.metrics = r.metrics || {}; S.verdict = r.verdict; S.dirty = false;
    note = r.repairs && r.repairs.length
      ? `  ·  ${r.repairs.length} repair(s), ${r.start_iou} → ${r.final_iou}`
      : '  ·  no repair improved it';
  } catch (error) { notify('Refinement failed: ' + error.message); return; } finally { busy(false); }
  S.sel = null; renderInspector(); render();
  $('#geoMeta').textContent += note;
}
$('#btnCheck').onclick = revalidate;
$('#btnRefine').onclick = autofix;

function adopt(r){
  S.partId = r.part_id; S.tree = r.tree; S.vba = r.vba || '';
  S.iptUrl = r.ipt_url || null;
  if ($('#dlIpt')) {
    $('#dlIpt').style.display = r.ipt_url ? 'inline-block' : 'none';
    $('#dlIpt').disabled = !r.ipt_url;
  }
  checkInventor();
  S.checks = r.checks || []; S.metrics = r.metrics || {};
  S.verdict = r.verdict || ''; S.sel = null; S.dirty = false;
  if (S.analysis && S.topo) {
    S.analysis.treeLinks = linkTreeToSegments(S.analysis.segments, S.tree, S.analysis.axisIndex, S.topo);
  }
  if (!S.vba && S.analysis && S.topo) {
    S.vba = generateBrowserVBA(S.partId, S.analysis, S.topo);
  }
  renderedCode = null;
  renderOverviewLayers();
  renderLayerTree();
  renderInspector();
  render();
}
window.adopt = adopt;
window.showSTL = showSTL;
window.S = S;
window.loadPart = async (id) => {
  const r = await (await fetch('/api/parts/' + encodeURIComponent(id))).json();
  if (r && !r.error) {
    adopt(r);
    try { showSTL(await (await fetch('/api/parts/' + encodeURIComponent(id) + '/stl')).arrayBuffer()); } catch(_){}
    return true;
  }
  return false;
};

/* ---- processing status ---- */
const STAGE_LABEL = {
  uploaded:'STL uploaded', mesh_validated:'Mesh validated',
  geometry_analyzed:'Geometry analyzed', features_detected:'Features detected',
  cad_ir_built:'CAD-IR built', cad_generated:'CAD generated',
  validated:'Validation'
};
let STAGES = Object.keys(STAGE_LABEL);

function showStages(current, state){
  const el = $('#stages');
  if (!current && state !== 'failed'){ el.classList.remove('on'); return; }
  el.classList.add('on');
  const at = STAGES.indexOf(current);
  el.innerHTML = STAGES.map((s,i)=>{
    const done = at > i || state === 'done';
    const now  = at === i && state !== 'done';
    const fail = state === 'failed' && at === i;
    const mark = fail ? '×' : done ? '✓' : now ? '●' : '○';
    const cls  = fail ? 'fail' : done ? 'done' : now ? 'now' : '';
    return `<div class="st ${cls}"><span class="mark">${mark}</span>${STAGE_LABEL[s]}</div>`;
  }).join('');
}

const Q = []; // {job_id, part_id, filename, state, stage, progress, result, localBuffer?}

function verdictDot(st){
  if (!st) return 'UNKNOWN';
  if (st.includes('PASS')) return 'PASS';
  if (st.includes('WARN')) return 'WARN';
  if (st.includes('FAIL') || st.includes('REJECT') || st.includes('ERROR')) return 'FAIL';
  return 'UNKNOWN';
}

function renderQueue(){
  try {
    localStorage.setItem('cadgen.workspace.jobs', JSON.stringify(
      Q.filter(q => q.job_id).map(q => ({job_id:q.job_id,part_id:q.part_id,filename:q.filename,events_url:q.events_url}))
    ));
  } catch (_) {}
  const el = $('#list');
  $('#queueCount').textContent = String(Q.length);
  if (!Q.length){
    el.innerHTML = '<div class="files-empty"><span aria-hidden="true">▱</span><strong>A place for your parts</strong><p>Imported STLs and samples appear here.</p></div>';
    return;
  }
  el.innerHTML = Q.map((q,i)=>{
    const stRaw = q.state === 'done'
      ? (q.result && q.result.verdict) || 'PASS'
      : q.state === 'failed' ? 'ERROR' : 'UNKNOWN';
    const st = verdictDot(stRaw);
    const m = (q.result && q.result.metrics) || {};
    const iouVal = m.iou_global != null ? m.iou_global : (m.iou != null ? m.iou : null);
    const right = q.state === 'done'
      ? (iouVal != null ? Number(iouVal).toFixed(3) : 'STL')
      : q.state === 'failed' ? 'fail'
      : `${Math.round((q.progress||0)*100)}%`;
    return `<button class="row${q.sel?' sel':''}" data-i="${i}" aria-pressed="${!!q.sel}">
      <span class="dot ${st}"></span>
      <span class="id" title="${esc(q.filename)}">${esc(q.filename || q.part_id)}<small>${q.state === 'done' ? 'Ready to inspect & edit' : q.state === 'failed' ? 'Browser CAD mode' : esc(STAGE_LABEL[q.stage] || 'Queued')}</small></span>
      <span class="iou">${right}</span></button>`;
  }).join('');
  filterParts();
  el.querySelectorAll('.row').forEach(row=>{
    row.onclick = () => selectQueued(+row.dataset.i);
  });
}

async function selectQueued(i){
  const q = Q[i];
  if (!q) return;
  Q.forEach(x => x.sel = false); q.sel = true;
  renderQueue();
  clearActive();
  $('#hdrPart').textContent = q.filename || q.part_id;
  S.partId = q.part_id || q.filename;

  if (q.localBuffer) {
    showSTL(q.localBuffer);
    if (!S.vba && S.analysis && S.topo) S.vba = generateBrowserVBA(S.partId, S.analysis, S.topo);
    render();
    return;
  }

  if (!q.result && q.job_id){
    try {
      const res = await (await fetch(`/api/jobs/${q.job_id}`)).json();
      if (res && res.result) q.result = res.result;
    } catch(_){}
  }
  if (!q.result && q.part_id){
    try {
      const res = await (await fetch(`/api/parts/${encodeURIComponent(q.part_id)}`)).json();
      if (res && !res.error) q.result = res;
    } catch(_){}
  }
  if (q.result) {
    showStages(null);
    adopt(q.result);
  }
  try{
    const buf = await (await fetch(`/api/parts/${encodeURIComponent(q.part_id)}/stl`)).arrayBuffer();
    showSTL(buf);
    if (S.tree && S.analysis && S.topo) {
      S.analysis.treeLinks = linkTreeToSegments(S.analysis.segments, S.tree, S.analysis.axisIndex, S.topo);
      renderOverviewLayers(); renderLayerTree(); render();
    }
  } catch(_){}
}

function track(entry){
  const q = { ...entry, state:'queued', stage:'uploaded', progress:0, result:null, sel:false };
  Q.unshift(q);
  renderQueue();

  const es = new EventSource(entry.events_url);
  const t0 = performance.now();
  es.onmessage = e => {
    const d = JSON.parse(e.data);
    q.state = d.state; q.stage = d.stage; q.progress = d.progress || 0;
    renderQueue();
    if (q.sel || Q.filter(x=>x.state!=='done'&&x.state!=='failed').length === 1)
      showStages(d.stage, d.state);
  };
  es.addEventListener('complete', e => {
    es.close();
    const d = JSON.parse(e.data);
    q.state = d.state;
    q.elapsed = (performance.now()-t0)/1000;
    if (d.state === 'failed'){ q.error = d.error; }
    else {
      q.result = d.result || {};
      if (q.sel || !Q.some(x=>x.sel)) selectQueued(Q.indexOf(q));
    }
    renderQueue();
    if (!Q.some(x => x.state === 'queued' || x.state === 'running')){
      showStages(null); busy(false); render();
    }
  });
  es.onerror = async () => {
    try {
      const res = await (await fetch(`/api/jobs/${entry.job_id}`)).json();
      if (res) {
        q.state = res.state; q.stage = res.stage; q.progress = res.progress || q.progress;
        if (res.state === 'done') {
          es.close(); q.result = res.result || {}; renderQueue();
          if (q.sel || !Q.some(x => x.sel)) selectQueued(Q.indexOf(q));
          return;
        } else if (res.state === 'failed') {
          es.close(); q.error = res.error || 'reconstruction failed'; renderQueue(); return;
        }
      }
    } catch (_) {}
    renderQueue();
  };
}

async function analyze(files, buffers = []){
  const list = Array.from(files || []).filter(f => f.name.toLowerCase().endsWith('.stl'));
  if (!list.length) return;

  if (!S.serverOnline) {
    // Offline / standalone browser mode: queue locally so switching works seamlessly
    list.forEach((f, idx) => {
      const partId = f.name.replace(/\.stl$/i, '');
      Q.unshift({ part_id: partId, filename: f.name, state: 'done', sel: idx === 0, localBuffer: buffers[idx] });
    });
    renderQueue();
    S.partId = list[0].name.replace(/\.stl$/i, '');
    if (S.analysis && S.topo) S.vba = generateBrowserVBA(S.partId, S.analysis, S.topo);
    render();
    return;
  }

  const hasActive = Q.some(x => x.state === 'queued' || x.state === 'running');
  if (!hasActive && Q.length > 50) Q.length = 0;
  renderQueue();

  busy(true, `analyzing ${list.length} file${list.length>1?'s':''}…`);
  showStages('uploaded', 'running');

  const fd = new FormData();
  list.forEach(f => fd.append('file', f));
  if (window.__projectId) fd.append('project_id', window.__projectId);

  try{
    const res = await fetch('/api/models/upload', { method:'POST', body: fd });
    const raw = await res.text();
    let up;
    try { up = JSON.parse(raw); }
    catch(_) { throw new Error(`server returned ${res.status}`); }
    if (!res.ok) throw new Error(up.error || `HTTP ${res.status}`);
    if (Array.isArray(up.stages) && up.stages.length) STAGES = up.stages;
    (up.queued || [up]).forEach(track);
  } catch(_){
    showStages(null); busy(false);
    // Graceful browser-only fallback if backend upload failed
    list.forEach((f, idx) => {
      const partId = f.name.replace(/\.stl$/i, '');
      Q.unshift({ part_id: partId, filename: f.name, state: 'done', sel: idx === 0, localBuffer: buffers[idx] });
    });
    renderQueue();
    S.partId = list[0].name.replace(/\.stl$/i, '');
    if (S.analysis && S.topo) S.vba = generateBrowserVBA(S.partId, S.analysis, S.topo);
    render();
  }
}

function filterParts(){
  const term = $('#partSearch').value.trim().toLowerCase();
  $('#list').querySelectorAll('.row').forEach(row => { row.hidden = !row.textContent.toLowerCase().includes(term); });
}
$('#partSearch').addEventListener('input', filterParts);
document.querySelectorAll('[data-upload]').forEach(button => button.addEventListener('click', () => $('#file').click()));

const resultTabs = [...document.querySelectorAll('[role="tab"]')];
function selectTab(tab){
  const codeView = tab.id === 'code-tab';
  $('.app-shell').classList.toggle('code-view',codeView);
  if (!codeView) { $('.app-shell').classList.remove('code-expanded'); $('#expandCode').textContent='Expand'; $('#expandCode').setAttribute('aria-pressed','false'); }

  resultTabs.forEach(item => {
    const selected = item === tab;
    item.setAttribute('aria-selected', String(selected)); item.tabIndex = selected ? 0 : -1;
    $('#'+item.getAttribute('aria-controls')).hidden = !selected;
  });
}
resultTabs.forEach((tab,index) => {
  tab.addEventListener('click', () => selectTab(tab));
  tab.addEventListener('keydown', event => {
    const offset = event.key === 'ArrowRight' ? 1 : event.key === 'ArrowLeft' ? -1 : 0;
    if (!offset && !['Home','End'].includes(event.key)) return;
    event.preventDefault();
    const next = resultTabs[event.key === 'Home' ? 0 : event.key === 'End' ? resultTabs.length-1 : (index+offset+resultTabs.length)%resultTabs.length];
    selectTab(next); next.focus();
  });
});

let toastTimer;
function notify(message){ $('#toast').textContent = message; $('#toast').classList.add('visible'); clearTimeout(toastTimer); toastTimer = setTimeout(() => $('#toast').classList.remove('visible'), 4000); }

function clearActive(){
  S.partId = null; S.tree = null; S.vba = ''; S.checks = []; S.metrics = {}; S.verdict = '';
  S.sel = null; S.dirty = false; S.hoveredSegId = null; S.selectedSegId = null;
  highlighter.clear();
  renderInspector(); render();
}

async function loadBuiltInSample(url, filename) {
  try {
    const response = await fetch(url);
    if (!response.ok) throw new Error('Sample unavailable');
    const buf = await response.arrayBuffer();
    await importFiles([new File([buf], filename, { type: 'application/octet-stream' })], [buf]);
    appendChatMessage('assistant', `Loaded ${filename}. Hover over "Inner Layer" in the STL Overview (or inside the 3D bore) to highlight it, click to select, then type an edit!`);
  } catch (e) {
    notify('Could not load sample STL: ' + e.message);
  }
}

$('#sample').onclick = () => loadBuiltInSample('/assets/ring-sample.stl', 'ring-sample.stl');
$('#sampleRingSide').onclick = () => loadBuiltInSample('/assets/ring-sample.stl', 'ring-sample.stl');
$('#sampleFlange').onclick = () => loadBuiltInSample('/assets/cylinder-example.stl', 'cylinder-example.stl');
$('#sampleFlangeSide').onclick = () => loadBuiltInSample('/assets/cylinder-example.stl', 'cylinder-example.stl');

async function importFiles(files, preloadedBuffers = null){
  const valid = Array.from(files).filter(file => file.name.toLowerCase().endsWith('.stl'));
  if (!valid.length) { notify('Choose an STL file to get started.'); return; }
  if (valid.length !== files.length) notify('Only STL files were added.');
  Q.forEach(q => q.sel = false);
  clearActive();

  const buffers = preloadedBuffers || await Promise.all(valid.map(f => f.arrayBuffer()));
  S.partId = valid[0].name.replace(/\.stl$/i, '');
  try {
    showSTL(buffers[0]);
    S.vba = generateBrowserVBA(S.partId, S.analysis, S.topo);
  } catch (_) {
    notify('This mesh could not be previewed.');
  }
  $('#hdrPart').textContent = valid[0].name;
  render();
  analyze(valid, buffers);
}

$('#file').onclick = e => { e.target.value = ''; };
$('#file').onchange = e => {
  const fs = Array.from(e.target.files || []);
  if (fs.length) importFiles(fs);
};

const drop = $('#drop'); let dragDepth = 0;
addEventListener('dragenter', e=>{e.preventDefault(); if(++dragDepth) drop.classList.add('on');});
addEventListener('dragleave', e=>{e.preventDefault(); if(--dragDepth<=0){dragDepth=0;drop.classList.remove('on');}});
addEventListener('dragover', e=>e.preventDefault());
addEventListener('drop', e=>{
  e.preventDefault(); dragDepth=0; drop.classList.remove('on');
  const fs = Array.from(e.dataTransfer.files||[]).filter(f=>f.name.toLowerCase().endsWith('.stl'));
  if (fs.length) importFiles(fs);
});

$('#copy').onclick = async () => {
  if (!S.vba) return;
  const btn = $('#copy');
  await copyToClipboard(S.vba);
  const old = btn.textContent;
  btn.textContent = '✓ Copied';
  setTimeout(()=>{ btn.textContent = old; }, 1200);
};

$('#dl').onclick = () => {
  if (!S.vba) return;
  const b = new Blob([S.vba], { type: 'text/plain' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(b);
  a.download = (S.partId || 'part') + '.vba';
  a.click();
  URL.revokeObjectURL(a.href);
};

if ($('#modalClose')) $('#modalClose').onclick = hideBuildModal;
if ($('#modalOk')) $('#modalOk').onclick = hideBuildModal;
if ($('#modalCopy')) $('#modalCopy').onclick = async () => {
  if (S.vba) {
    await copyToClipboard(S.vba);
    const btn = $('#modalCopy'); const old = btn.textContent;
    btn.textContent = '✓ Copied!'; setTimeout(() => { btn.textContent = old; }, 1200);
  }
};
if ($('#modalDl')) $('#modalDl').onclick = () => $('#dl')?.click();
if ($('#modalDlIpt')) $('#modalDlIpt').onclick = () => { if (S.partId) window.location.href = `/api/parts/${encodeURIComponent(S.partId)}/ipt`; };
if ($('#dlIpt')) $('#dlIpt').onclick = () => { if (S.partId) window.location.href = `/api/parts/${encodeURIComponent(S.partId)}/ipt`; };
if ($('#buildModal')) $('#buildModal').onclick = e => { if (e.target === $('#buildModal')) hideBuildModal(); };

async function loadHealth(){
  try {
    const response = await fetch('/api/health');
    if (!response.ok) throw new Error('Server unavailable');
    const h = await response.json();
    if (!h.ok) throw new Error('Server unavailable');
    S.serverOnline = true;
    $('#connection').textContent = 'Connected';
    $('#connection').classList.add('online');
  } catch (_) {
    S.serverOnline = false;
    $('#connection').textContent = 'Browser CAD mode';
  }
}

window.Q = Q;
window.renderQueue = renderQueue;

async function restoreSession(){
  const urlParams = new URLSearchParams(window.location.search);
  const targetModel = urlParams.get('model') || urlParams.get('part');

  try {
    const partsRes = await fetch('/api/parts');
    if (partsRes.ok) {
      const partsData = await partsRes.json();
      for (const p of (partsData.parts || [])) {
        if (p.part_id && !Q.some(x => x.part_id === p.part_id)) {
          Q.push({ part_id: p.part_id, filename: p.part_id + '.stl', state: 'done', sel: false, result: null });
        }
      }
    }
  } catch (_) {}

  renderQueue();
  let targetIdx = -1;
  if (targetModel) targetIdx = Q.findIndex(q => q.part_id === targetModel || (q.filename && q.filename.includes(targetModel)));
  if (targetIdx < 0) targetIdx = Q.findIndex(q => q.part_id === 'complex_hydraulic_valve_manifold');
  if (targetIdx < 0) targetIdx = Q.findIndex(q => q.state === 'done');
  if (targetIdx >= 0) {
    await selectQueued(targetIdx);
  }
}

$('#buildModal').addEventListener('keydown', e => {
  if (e.key === 'Escape') hideBuildModal();
});

let gridVisible = true;
$('#gridToggle').onclick = () => {
  gridVisible = !gridVisible;
  if (grid) grid.visible = gridVisible;
  $('#gridToggle').setAttribute('aria-pressed', String(gridVisible));
};
$('#cameraView').onchange = () => {
  controls.autoRotate = false; $('#rotate').setAttribute('aria-pressed','false');
  if (lastSpan) fitView(lastSpan);
};

const shell = $('.app-shell');
let layout = {};
try { layout = JSON.parse(localStorage.getItem('cadgen.workspace.layout') || '{}') || {}; } catch (_) {}
if (typeof layout !== 'object') layout = {};
function saveLayout(){ try { localStorage.setItem('cadgen.workspace.layout',JSON.stringify(layout)); } catch (_) {} }
function setFocus(value){
  shell.classList.toggle('focus-mode',value);
  $('#focusMode').setAttribute('aria-pressed',String(value));
  $('#focusMode').textContent = value ? 'Exit focus' : 'Focus view';
  layout.focus = value; saveLayout();
}
$('#focusMode').onclick = () => setFocus(!shell.classList.contains('focus-mode'));

function setInspectorWidth(value){
  const maxWidth = Math.max(340, Math.min(1000, innerWidth - 520));
  const width = Math.min(maxWidth, Math.max(340, Number(value) || 390));
  const codeView = shell.classList.contains('code-view');
  shell.style.setProperty(codeView ? '--code-width' : '--inspector-width', width + 'px');
  $('#inspectorResize').setAttribute('aria-valuenow', String(width));
  if (codeView) layout.codeWidth = width; else layout.width = width;
}
setInspectorWidth(layout.width); setFocus(layout.focus === true);

const separator = $('#inspectorResize');
separator.addEventListener('pointerdown',event => {
  if (event.button !== 0) return;
  event.preventDefault(); separator.setPointerCapture(event.pointerId);
  separator.classList.add('dragging');
});
separator.addEventListener('pointermove',event => {
  if (separator.hasPointerCapture(event.pointerId)) setInspectorWidth(shell.getBoundingClientRect().right-event.clientX);
});
separator.addEventListener('pointerup',event => {
  if (separator.hasPointerCapture(event.pointerId)) separator.releasePointerCapture(event.pointerId);
  separator.classList.remove('dragging'); saveLayout();
});
separator.addEventListener('lostpointercapture',() => separator.classList.remove('dragging'));
separator.addEventListener('keydown',event => {
  if (!['ArrowLeft','ArrowRight','Home','End'].includes(event.key)) return;
  event.preventDefault();
  setInspectorWidth(event.key === 'Home' ? 340 : event.key === 'End' ? Math.min(innerWidth * .6,1000) : $('#right').getBoundingClientRect().width + (event.key === 'ArrowLeft' ? 20 : -20));
  saveLayout();
});

$('#reportDownload').onclick = () => {
  if (!S.tree && !S.analysis) return;
  const report = {
    schema_version: 2, part_id: S.partId, exported_at: new Date().toISOString(),
    edit_count: S.editCount,
    detected_layers: (S.analysis?.segments || []).map(s => ({
      id: s.id, name: s.name, kind: s.kind, subtitle: s.subtitle, editableParams: s.editableParams,
    })),
    tree: S.tree, metrics: S.metrics, checks: S.checks,
  };
  const url = URL.createObjectURL(new Blob([JSON.stringify(report,null,2)],{type:'application/json'}));
  const link = document.createElement('a'); link.href = url; link.download = (S.partId || 'part')+'.review.json'; link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000); notify('Review report downloaded');
};

const palette = $('#commandPalette');
let paletteTrigger;
const commands = [
  {label:'Import STL files',detail:'Add one or several parts',run:() => $('#file').click()},
  {label:'Load sample Ring STL',detail:'Stepped ring with inner bore & outer flange',run:() => $('#sample').click()},
  {label:'Load sample Collar STL',detail:'Concentric ring collar',run:() => $('#sampleFlange').click()},
  {label:'Export Edited STL',detail:'Download current 3D mesh as binary STL',enabled:() => !!mesh,run:downloadCurrentSTL},
  {label:'Undo geometry edit',detail:'Ctrl+Z',enabled:() => S.undoStack.length > 0,run:applyUndo},
  {label:'Redo geometry edit',detail:'Ctrl+Y',enabled:() => S.redoStack.length > 0,run:applyRedo},
  {label:'Toggle X-Ray view',detail:'See inner layers through outer walls',enabled:() => !!mesh,run:() => $('#xrayToggle').click()},
  {label:'Fit model to view',detail:'Viewer',enabled:() => !!mesh,run:() => $('#fit').click()},
  ...[['iso','Isometric'],['front','Front'],['top','Top'],['right','Right']].map(([value,label]) => ({label:label+' view',detail:'Camera',enabled:() => !!mesh,run:() => { $('#cameraView').value=value; $('#cameraView').onchange(); }})),
  {label:'Toggle wireframe',detail:'Viewer',enabled:() => !!mesh,run:() => $('#wire').click()},
  {label:'Toggle grid',detail:'Viewer',enabled:() => !!mesh,run:() => $('#gridToggle').click()},
  {label:'Toggle focus mode',detail:'Layout',run:() => $('#focusMode').click()},
  ...['features','quality','code'].map(name => ({label:'Show '+name,detail:'Inspector',run:() => {setFocus(false);selectTab($('#'+name+'-tab'));$('#'+name+'-tab').focus();}})),
  {label:'Download VBA',detail:'Inventor macro',enabled:() => !$('#dl').disabled,run:() => $('#dl').click()},
  {label:'Reset workspace layout',detail:'Restore panel width and exit focus',run:() => {setInspectorWidth(390);shell.style.removeProperty('--code-width');setFocus(false);}}
];

function renderCommands(){
  const term = $('#commandSearch').value.toLowerCase().trim();
  const found = commands.filter(command => (command.label+' '+command.detail).toLowerCase().includes(term));
  $('#commandResults').innerHTML = found.map(command => `<button class="command-result" ${command.enabled && !command.enabled() ? 'disabled' : ''} data-command="${commands.indexOf(command)}"><span>${esc(command.label)}<small>${esc(command.detail)}</small></span><span aria-hidden="true">↗</span></button>`).join('') || '<p class="empty">No matching commands.</p>';
  $('#commandResults').querySelectorAll('button').forEach(button => button.onclick = () => {palette.close(); commands[+button.dataset.command].run();});
}
function openCommands(){
  if (palette.open || $('#buildModal').classList.contains('open')) return;
  paletteTrigger = document.activeElement; $('#commandSearch').value=''; renderCommands(); palette.showModal(); $('#commandSearch').focus();
}
$('#commands').onclick = openCommands;
$('#commands kbd').textContent = /Mac|iPhone|iPad/.test(navigator.platform) ? '⌘ K' : 'Ctrl K';
$('#closeCommands').onclick = () => palette.close();
$('#commandSearch').oninput = renderCommands;
palette.addEventListener('close',() => paletteTrigger?.focus());
palette.addEventListener('click',event => { if (event.target === palette) {const r=palette.getBoundingClientRect();if(event.clientX<r.left||event.clientX>r.right||event.clientY<r.top||event.clientY>r.bottom) palette.close();} });
palette.addEventListener('keydown',event => {
  const options = [...$('#commandResults').querySelectorAll('button:not(:disabled)')];
  if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
    event.preventDefault(); if (!options.length) return;
    const current = options.indexOf(document.activeElement);
    options[(current+(event.key==='ArrowDown'?1:-1)+options.length)%options.length].focus();
  } else if (event.key === 'Enter' && document.activeElement === $('#commandSearch')) {event.preventDefault(); options[0]?.click();}
});

document.addEventListener('keydown',event => {
  if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase()==='k') {
    event.preventDefault(); palette.open ? palette.close() : openCommands();
  } else if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase()==='z' && !['INPUT','TEXTAREA'].includes(document.activeElement?.tagName)) {
    event.preventDefault(); event.shiftKey ? applyRedo() : applyUndo();
  } else if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase()==='y' && !['INPUT','TEXTAREA'].includes(document.activeElement?.tagName)) {
    event.preventDefault(); applyRedo();
  } else if (event.key === 'Escape' && S.selectedSegId && !palette.open) {
    selectSegment(null);
  }
});

let codeSize = 13;
$('#codeSmaller').onclick = () => changeCodeSize(-1);
$('#codeLarger').onclick = () => changeCodeSize(1);
function changeCodeSize(delta){
  codeSize = Math.min(20,Math.max(11,codeSize+delta));
  $('#code').style.setProperty('--code-size',codeSize+'px'); $('#codeFontSize').textContent=String(codeSize);
  $('#codeSmaller').disabled=codeSize===11; $('#codeLarger').disabled=codeSize===20;
}
$('#wrapCode').onclick = () => { const wrapped=$('#code').classList.toggle('wrap-lines'); $('#wrapCode').setAttribute('aria-pressed',String(wrapped)); };
$('#expandCode').onclick = () => {
  const expanded=shell.classList.toggle('code-expanded');
  $('#expandCode').textContent=expanded ? 'Back to split view' : 'Expand';
  $('#expandCode').setAttribute('aria-pressed',String(expanded));
};
document.addEventListener('keydown',event => {if(event.key==='Escape' && shell.classList.contains('code-expanded') && !palette.open) $('#expandCode').click();});

// Start on Features tab so STL layers, hover selection, and parameters are front and center!
setFocus(false); selectTab($('#features-tab'));
if (layout.width) setInspectorWidth(layout.width);
changeCodeSize(0);
loadHealth().then(() => { restoreSession(); });
resize(); render(); checkInventor();
