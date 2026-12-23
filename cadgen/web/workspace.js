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
import {
  isSupportedCadFile,
  loadAnyCadFile,
  exportCadGeometry,
} from '/cad-formats.js';

ensureBVHPatched();

const $ = s => document.querySelector(s);
const viewEl = $('#view');
const shell = $('.app-shell');

const ui = $('#workspaceUI');
const loading = $('#workspaceLoad');
let isLoading = false;
const nextPaint = () => new Promise(resolve => requestAnimationFrame(resolve));

// Keep the current screen intact until the next model can be drawn.
async function withLoading(task) {
  if (isLoading) return task(); // Startup and sample links can also call importFiles.
  isLoading = true;
  const startup = !loading.classList.contains('ready');
  ui.inert = true;
  ui.setAttribute('aria-busy', 'true');
  const indicator = setTimeout(() => {
    if (!startup) document.body.classList.add('opening-part');
  }, 140);
  try {
    await nextPaint();
    await task();
  } catch (error) {
    notify(error.message || 'Could not open this part.');
  } finally {
    clearTimeout(indicator);
    document.body.classList.remove('opening-part');
    isLoading = false;
    ui.inert = false;
    ui.setAttribute('aria-busy', 'false');
    loading.classList.add('ready');
  }
}

function icon(name) {
  return `<svg class="ui-icon" aria-hidden="true"><use href="#${name}-icon"/></svg>`;
}

/* ---------------- viewer ---------------- */
const scene = new THREE.Scene();
scene.background = new THREE.Color(0xf9f9f9);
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

// A small, shared studio reflection gives curved faces definition without an HDR download.
function studioReflection() {
  const canvas = document.createElement('canvas');
  canvas.width = 256;
  canvas.height = 128;
  const ctx = canvas.getContext('2d');
  const light = ctx.createLinearGradient(0, 0, 0, canvas.height);
  for (const [stop, color] of [[0,'#eeeeee'], [.32,'#777777'], [.45,'#fff'], [.52,'#444'], [.72,'#bbb'], [1,'#555']]) {
    light.addColorStop(stop, color);
  }
  ctx.fillStyle = light;
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = '#fff';
  ctx.fillRect(32, 26, 26, 66);
  ctx.fillRect(160, 24, 17, 76);
  ctx.fillRect(196, 54, 22, 58);
  const texture = new THREE.CanvasTexture(canvas);
  texture.mapping = THREE.EquirectangularReflectionMapping;
  texture.colorSpace = THREE.SRGBColorSpace;
  return texture;
}
const reflection = studioReflection();
scene.add(new THREE.HemisphereLight(0xffffff, 0x55565a, 1.25));
const key = new THREE.DirectionalLight(0xffffff, 1.4);
key.position.set(1.2, 1.6, 1.4); scene.add(key);
const rim = new THREE.DirectionalLight(0xf2f6ff, 1.2);
rim.position.set(-1.4, 1.8, -1.4); scene.add(rim);

const highlighter = new FeatureHighlighter(scene);
const raycaster = new THREE.Raycaster();
const mouseNDC = new THREE.Vector2();

let mesh = null, edgeOverlay = null, grid = null, marker = null;
let wire = false, xray = false, showEdges = true, meshCentre = null;
let lastSpan = 0;

function resize(){
  const w = viewEl.clientWidth, h = viewEl.clientHeight;
  if (!w || !h) return;
  const aspect = w / h;
  if (renderer.domElement.width !== Math.floor(w * renderer.getPixelRatio()) ||
      renderer.domElement.height !== Math.floor(h * renderer.getPixelRatio())) {
    renderer.setSize(w, h, false);
  }
  // Preserve the user's orbit, pan and relative zoom when a panel changes size.
  if (mesh && camera.aspect !== aspect) {
    const scale = a => Math.sin(Math.atan(Math.tan(THREE.MathUtils.degToRad(camera.fov) / 2) * Math.min(1, a)));
    camera.position.sub(controls.target).multiplyScalar(scale(camera.aspect) / scale(aspect)).add(controls.target);
  }
  camera.aspect = aspect;
  camera.updateProjectionMatrix();
  if (mesh) renderer.render(scene, camera);
}
new ResizeObserver(resize).observe(viewEl);

function applyMeshMaterialState(){
  if (!mesh) return;
  mesh.material.wireframe = wire;
  mesh.material.transparent = xray;
  mesh.material.opacity = xray ? 0.34 : 1.0;
  mesh.material.depthWrite = !xray;
  mesh.material.needsUpdate = true;
  if (edgeOverlay) edgeOverlay.visible = showEdges && !wire;
}

const sampleNames = new Map([['ring-sample','Flanged ring'], ['cylinder-example','Shaft collar'], ['flange-gasket-2d','Flange gasket']]);
const modelName = () => sampleNames.get(S.partId) || S.partId || 'Workspace';
const welcomeVisible = () => document.body.classList.contains('welcome');

function showStartScreen(welcome) {
  document.body.classList.toggle('welcome', welcome);
  $('#resume').hidden = $('#menuResume').hidden = !welcome || !mesh;
  $('#mainMenu').hidden = welcome;
  $('#hdrPart').textContent = welcome ? 'Workspace' : modelName();
  if (welcome) {
    if (isCompactViewport()) backdrop.click();
    $('#viewEmpty').scrollTop = 0;
    $('#resume').focus();
  } else {
    resize();
  }
}

// One history entry per screen. Opening another part or editing stays in the editor.
function enterEditor() {
  if (welcomeVisible() && history.state?.cadgenView !== 'editor') {
    const url = location.href;
    history.replaceState({cadgenView:'start'}, '', location.pathname);
    history.pushState({cadgenView:'editor'}, '', url);
  }
  if (welcomeVisible()) showStartScreen(false);
}
window.addEventListener('popstate', event => {
  document.querySelectorAll(':popover-open').forEach(el => el.hidePopover());
  document.querySelectorAll('dialog[open]').forEach(el => el.close());
  showStartScreen(!mesh || event.state?.cadgenView !== 'editor');
});
$('#mainMenu').onclick = () => history.back();
$('#resume').onclick = $('#menuResume').onclick = () => {
  enterEditor();
  $('.brand-home').focus();
};
$('#mainMenu').hidden = true;
$('#menuCommands').onclick = () => $('#commands').click();

for (const menu of document.querySelectorAll('.action-menu')) {
  const trigger = document.querySelector(`[popovertarget="${menu.id}"]`);
  menu.addEventListener('beforetoggle', event => {
    if (event.newState === 'open') {
      const bounds = trigger.getBoundingClientRect();
      if (menu.id === 'chatChips') {
        menu.style.right = Math.max(12, innerWidth - bounds.right) + 'px';
        menu.style.bottom = innerHeight - bounds.top + 8 + 'px';
        menu.style.maxHeight = Math.max(80, bounds.top - 22) + 'px';
      } else {
        menu.style.setProperty('--menu-top', bounds.bottom + 8 + 'px');
      }
    }
  });
  menu.addEventListener('click', event => {
    if (event.target.closest('button,a') && !event.target.closest('.font-tools')) menu.hidePopover();
  });
}

const logoutDialog = $('#logoutDialog');
$('#logout').onclick = () => {
  logoutDialog.returnValue = '';
  logoutDialog.showModal();
};
let lastLogout;
try { lastLogout = sessionStorage.getItem('cadgen.logout'); } catch {}
logoutDialog.addEventListener('close', async () => {
  if (logoutDialog.returnValue !== 'logout') return;
  try {
    await window.Clerk.signOut({ redirectUrl: '/' });
  } catch {
    notify('Could not log out. Check your connection and try again.');
    return;
  }
  try { sessionStorage.setItem('cadgen.logout', String(Date.now())); } catch {}
  location.replace('/');
});
window.addEventListener('pageshow', event => {
  if (!event.persisted) return;
  try {
    if (sessionStorage.getItem('cadgen.logout') !== lastLogout) location.replace('/');
  } catch {}
});

function frame(geo, { keepView = false, resetOriginal = true } = {}){
  viewEl.classList.add('has-model');
  // A generated Inventor file only describes the mesh it was built from.
  setInventorDownload(null);
  ['fit','wire','cameraViewBtn','gridToggle','xrayToggle','edgesToggle'].forEach(id => {
    if ($('#' + id)) $('#' + id).disabled = false;
  });
  if (mesh){
    if (mesh.geometry.disposeBoundsTree) mesh.geometry.disposeBoundsTree();
    scene.remove(mesh); mesh.geometry.dispose(); mesh.material.dispose();
  }
  if (edgeOverlay){
    scene.remove(edgeOverlay); edgeOverlay.geometry.dispose(); edgeOverlay.material.dispose(); edgeOverlay = null;
  }
  if (grid && !keepView) { scene.remove(grid); grid = null; }
  if (marker){ scene.remove(marker); marker = null; }

  geo.computeVertexNormals();
  geo.computeBoundingBox();
  const bb = geo.boundingBox;
  const ctr = new THREE.Vector3(); bb.getCenter(ctr);

  if (resetOriginal) {
    meshCentre = ctr.clone();
    geo.translate(-ctr.x, -ctr.y, -ctr.z);
    geo.computeBoundingBox();
    S.originalGeo = geo.clone();
    S.originalState = null;
    S.undoStack = [];
    S.redoStack = [];
    S.editCount = 0;
    S.editOps = [];
    S.meshEdited = false;
    S.selectedSegId = null;
    S.selectedGroupId = null;
    S.selectedSegObj = null;
    S.selectedSegs = [];
  }

  if (geo.computeBoundsTree) geo.computeBoundsTree();

  mesh = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({
    color: 0xc7cacf,
    metalness: 0.76,
    roughness: 0.38,
    envMap: reflection,
    wireframe: wire,
    side: THREE.DoubleSide,
  }));
  scene.add(mesh);

  // Subtle machined CAD crease edges
  const edgesGeo = new THREE.EdgesGeometry(geo, 24);
  edgeOverlay = new THREE.LineSegments(
    edgesGeo,
    new THREE.LineBasicMaterial({ color: 0x090a0d, transparent: true, opacity: 0.28 })
  );
  scene.add(edgeOverlay);
  applyMeshMaterialState();

  const curSize = new THREE.Vector3();
  geo.boundingBox.getSize(curSize);
  const span = Math.max(curSize.x, curSize.y, curSize.z) || 1;
  if (!keepView) {
    grid = new THREE.GridHelper(span * 2.4, 24, 0xdedede, 0xeeeeee);
    grid.position.y = geo.boundingBox.min.y;
    grid.visible = gridVisible;
    scene.add(grid);
    lastSpan = span;
    fitView(span);
  } else {
    lastSpan = span;
  }

  const dimLabel = `${curSize.x.toFixed(1)} × ${curSize.y.toFixed(1)} × ${curSize.z.toFixed(1)} mm`;
  if ($('#hdrDims')) {
    $('#hdrDims').textContent = S.editCount ? `${dimLabel} · ${S.editCount} edit${S.editCount===1?'':'s'}` : dimLabel;
    $('#hdrDims').hidden = false;
  }


  setHoveredSegs([]);
  S.topo = buildMeshTopology(geo);
  S.analysis = segmentSTLFeatures(S.topo, S.tree);

  updateEditorControls();
  renderOverviewLayers();
  refreshSelectionVisuals();
  if (resetOriginal && welcomeVisible()) enterEditor();
  else resize();
}

function showMarker(box){
  if (marker){ scene.remove(marker); marker = null; }
  if (!box || !meshCentre) return;
  const [x0,y0,z0,x1,y1,z1] = box;
  const g = new THREE.BoxGeometry(Math.max(x1-x0,.2), Math.max(y1-y0,.2), Math.max(z1-z0,.2));
  const e = new THREE.LineSegments(new THREE.EdgesGeometry(g),
            new THREE.LineBasicMaterial({ color: 0x454545 }));
  e.position.set((x0+x1)/2 - meshCentre.x, (y0+y1)/2 - meshCentre.y, (z0+z1)/2 - meshCentre.z);
  marker = e; scene.add(e);
}

(function loop(){
  requestAnimationFrame(loop);
  if (!mesh || document.body.classList.contains('welcome')) return;
  controls.update();
  renderer.render(scene, camera);
})();

$('#edgesToggle').onclick = () => {
  showEdges = !showEdges; applyMeshMaterialState();
  $('#edgesToggle').setAttribute('aria-pressed', String(showEdges));
};
$('#wire').onclick = () => {
  wire = !wire; applyMeshMaterialState();
  $('#wire').setAttribute('aria-pressed', String(wire));
};
$('#xrayToggle').onclick = () => {
  xray = !xray; applyMeshMaterialState();
  $('#xrayToggle').setAttribute('aria-pressed', String(xray));
};
$('#fit').onclick = () => { if (lastSpan) fitView(lastSpan); };

const CAMERA_VIEWS = [['iso', 'Iso'], ['front', 'Front'], ['top', 'Top'], ['right', 'Right']];
let cameraView = 'iso';

function setCameraView(view){
  cameraView = view;
  const entry = CAMERA_VIEWS.find(([v]) => v === view) || CAMERA_VIEWS[0];
  $('#cameraViewBtn span').textContent = entry[1];
  controls.autoRotate = false;
  if (lastSpan) fitView(lastSpan);
}

function fitView(span){
  const vertical = THREE.MathUtils.degToRad(camera.fov) / 2;
  const horizontal = Math.atan(Math.tan(vertical) * camera.aspect);
  if (mesh) mesh.geometry.computeBoundingSphere();
  const radius = mesh?.geometry.boundingSphere?.radius || span * .75;
  // Leave space around the model when the canvas changes aspect ratio.
  const distance = radius / Math.sin(Math.min(vertical, horizontal)) * 1.15;
  const named = {iso:[1.1,.95,1.4],front:[0,0,1],top:[0,1,0],right:[1,0,0]};
  const view = cameraView;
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
  hoveredGroupId: null, selectedGroupId: null,
  hoveredSegObj: null, selectedSegObj: null,
  selectedSegs: [],
  pickMode: 'feature',
  originalGeo: null, originalState: null, undoStack: [], redoStack: [],
  meshEdited: false, editCount: 0, editOps: [], serverOnline: false, inventorBaseUrl: '',
  chatLogOpen: false, lastChangeSummary: '',
};

function esc(s){ return String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c])); }

function getSeg(id){
  if (!id || !S.analysis) return null;
  if (S.selectedSegObj && S.selectedSegObj.id === id) return S.selectedSegObj;
  if (S.hoveredSegObj && S.hoveredSegObj.id === id) return S.hoveredSegObj;
  return S.analysis.segments.find(s => s.id === id) || null;
}

function getGroup(gid){
  if (!gid || !S.analysis?.overviewGroups) return null;
  return S.analysis.overviewGroups.find(g => g.id === gid) || null;
}

function resolvePickForFace(faceIndex){
  if (!S.analysis || faceIndex == null) return null;
  const segIdx = S.analysis.faceToSegment[faceIndex];
  return S.analysis.segments[segIdx] || null;
}

/* ---------------- Hover & Selection Synchronization ---------------- */
function setHoveredSegs(segs, cursor = null, groupId = null){
  const list = (segs || []).filter(Boolean);
  const first = list[0] || null;
  const segId = first ? first.id : null;
  const changed = S.hoveredSegId !== segId || S.hoveredGroupId !== groupId;
  S.hoveredSegId = segId;
  S.hoveredGroupId = groupId;
  S.hoveredSegObj = first;

  if (changed) {
    highlighter.setHover(S.topo, list);
    viewEl.classList.toggle('hovering-part', list.length > 0);
    syncHoverClasses(groupId || first?.parentSegId || segId, first);
  }

  const tip = $('#hoverTooltip');
  const grp = groupId ? getGroup(groupId) : null;
  const title = grp ? grp.name : first?.name;
  const sub = grp ? grp.subtitle : (first?.subtitle || first?.kind);
  if ((first || grp) && cursor && cursor.fromCanvas) {
    const rect = viewEl.getBoundingClientRect();
    const x = Math.min(rect.width - 210, Math.max(10, cursor.clientX - rect.left + 14));
    const y = Math.min(rect.height - 76, Math.max(46, cursor.clientY - rect.top + 14));
    tip.style.left = `${x}px`;
    tip.style.top = `${y}px`;
    tip.style.right = '';
    tip.innerHTML = `<strong>${esc(title)}</strong><span>${esc(sub || '')}</span><small>Click to select &amp; edit below</small>`;
    tip.hidden = false;
  } else {
    tip.hidden = true;
    tip.style.right = '';
  }
}

function syncHoverClasses(activeId, segObj){
  document.querySelectorAll('#overviewLayers .ov-row').forEach(el => {
    const match = el.dataset.group === activeId || (el.dataset.seg && el.dataset.seg.split(',').includes(activeId));
    el.classList.toggle('hovered', !!match);
  });
  document.querySelectorAll('#tree .feat').forEach(el => {
    const key = `${el.dataset.g}:${el.dataset.f}`;
    const linked = S.analysis?.treeLinks?.get(key) || [];
    const hit = !!(segObj && segObj.index != null && linked.includes(segObj.index));
    el.classList.toggle('hovered', hit);
  });
}

function refreshSelectionVisuals(){
  const list = S.selectedSegs?.length ? S.selectedSegs : (S.selectedSegObj ? [S.selectedSegObj] : (getSeg(S.selectedSegId) ? [getSeg(S.selectedSegId)] : []));
  highlighter.setSelected(S.topo, list);
  if (!list.length && S.sel && S.tree) {
    const f = S.tree.groups?.[S.sel.g]?.features?.[S.sel.f];
    showMarker(f ? featureBox(f) : null);
  } else {
    showMarker(null);
  }

  const activeGroupId = S.selectedGroupId || S.selectedSegObj?.parentSegId || S.selectedSegId;
  document.querySelectorAll('#overviewLayers .ov-row').forEach(el => {
    const match = el.dataset.group === activeGroupId || (el.dataset.seg && el.dataset.seg.split(',').includes(S.selectedSegId));
    el.classList.toggle('selected', !!match);
  });

  updateChatContext();
}

function selectSegment(segOrId, { focusChat = false, groupId = null, segsList = null } = {}){
  if (Array.isArray(segsList) && segsList.length) {
    S.selectedSegs = segsList;
    S.selectedSegObj = segsList[0];
    S.selectedSegId = segsList[0].id;
    S.selectedGroupId = groupId;
  } else {
    const seg = typeof segOrId === 'string' ? getSeg(segOrId) : segOrId;
    S.selectedSegId = seg ? seg.id : null;
    S.selectedSegObj = seg || null;
    S.selectedSegs = seg ? [seg] : [];
    S.selectedGroupId = groupId || (seg ? seg.id : null);
  }

  const first = S.selectedSegObj;
  if (first?.treeRef) {
    S.sel = { g: first.treeRef.g, f: first.treeRef.f };
  } else if (!first) {
    S.sel = null;
  }
  refreshSelectionVisuals();
  renderInspector();
  renderTreeSelectionOnly();
  if (focusChat && $('#chatInput') && !$('#chatInput').disabled) {
    shell.classList.remove('hide-chat');
    if (isCompactViewport()) shell.classList.add('hide-left', 'hide-right');
    $('#chatDock').classList.remove('minimized');
    updateChatToggle(false);
    syncPanelButtons();
    if (matchMedia('(pointer: fine)').matches) $('#chatInput').focus({ preventScroll: true });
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

renderer.domElement.addEventListener('pointerdown', (e) => {
  pointerDownPos = { x: e.clientX, y: e.clientY };
});

renderer.domElement.addEventListener('pointermove', (e) => {
  if (!mesh || !S.analysis || e.buttons !== 0) {
    if (e.buttons !== 0) setHoveredSegs([]);
    return;
  }
  const rect = renderer.domElement.getBoundingClientRect();
  mouseNDC.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
  mouseNDC.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;

  raycaster.setFromCamera(mouseNDC, camera);
  raycaster.firstHitOnly = true;
  const hits = raycaster.intersectObject(mesh, false);
  if (hits.length > 0 && hits[0].faceIndex != null) {
    const seg = resolvePickForFace(hits[0].faceIndex);
    setHoveredSegs(seg ? [seg] : [], { clientX: e.clientX, clientY: e.clientY, fromCanvas: true });
  } else {
    setHoveredSegs([]);
  }
});

renderer.domElement.addEventListener('pointerleave', () => setHoveredSegs([]));

renderer.domElement.addEventListener('pointerup', (e) => {
  if (!pointerDownPos || e.button !== 0 || !mesh || !S.analysis) return;
  const moved = Math.hypot(e.clientX - pointerDownPos.x, e.clientY - pointerDownPos.y);
  pointerDownPos = null;
  if (moved > 5) return;

  const rect = renderer.domElement.getBoundingClientRect();
  mouseNDC.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
  mouseNDC.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
  raycaster.setFromCamera(mouseNDC, camera);
  raycaster.firstHitOnly = true;
  const hits = raycaster.intersectObject(mesh, false);
  if (hits.length > 0 && hits[0].faceIndex != null) {
    const seg = resolvePickForFace(hits[0].faceIndex);
    selectSegment(seg, { focusChat: true });
  } else {
    selectSegment(null);
  }
});

/* ---------------- Left Sidebar STL Overview ---------------- */
function shortDimForSeg(seg){
  if (seg.cylFit) return `Dia ${seg.cylFit.diameter.toFixed(1)} mm`;
  if (seg.isPlane && seg.editableParams?.elevation != null) return `Z ${seg.editableParams.elevation.toFixed(1)} mm`;
  return `${Math.round(seg.area)} mm²`;
}

function renderOverviewLayers(){
  const container = $('#overviewLayers');
  const groups = S.analysis?.overviewGroups || [];
  $('#overviewStats').textContent = String(groups.length);
  if (!groups.length) {
    container.innerHTML = '<div class="side-empty">Import an STL to inspect its layers.</div>';
    return;
  }
  const activeGroupId = S.selectedGroupId || S.selectedSegObj?.parentSegId || S.selectedSegId;
  container.innerHTML = groups.map(grp => `
    <button type="button" class="ov-row${activeGroupId === grp.id ? ' selected' : ''}${S.hoveredGroupId === grp.id ? ' hovered' : ''}"
            data-group="${esc(grp.id)}" data-seg="${esc(grp.segIds.join(','))}" title="${esc(grp.name)} — ${esc(grp.subtitle || '')}">
      ${icon(/face|plane|shoulder/i.test(grp.name) ? 'plane' : /inner|bore|hole/i.test(grp.name) ? 'ring' : 'cylinder')}
      <span class="ov-name">${esc(grp.name)}</span>
      <span class="ov-dim">${esc(grp.dimText)}</span>
    </button>
  `).join('');

  container.querySelectorAll('.ov-row').forEach(el => {
    const gid = el.dataset.group;
    const segIds = el.dataset.seg.split(',').filter(Boolean);
    const list = segIds.map(id => S.analysis.segments.find(s => s.id === id)).filter(Boolean);
    el.onpointerenter = () => setHoveredSegs(list, null, gid);
    el.onpointerleave = () => setHoveredSegs([]);
    el.onclick = () => selectSegment(list[0], { focusChat: true, groupId: gid, segsList: list });
  });
}

/* ---------------- Chat Box & Editing ---------------- */
function updateSendButton() {
  $('#chatSend').disabled = !mesh || !$('#chatInput').value.trim();
}
$('#chatInput').addEventListener('input', updateSendButton);

function updateEditorControls(){
  const hasMesh = !!mesh;
  $('#chatInput').disabled = !hasMesh;
  updateSendButton();
  ['dlStl','dlObj','dlGlb','dlDxf','dlSvg'].forEach(id => {
    if ($('#' + id)) $('#' + id).disabled = !hasMesh;
  });
  $('#undoBtn').disabled = !S.undoStack.length;
  $('#redoBtn').disabled = !S.redoStack.length;
  $('#resetMeshBtn').disabled = !hasMesh || !S.editCount;
}

function updateChatContext(){
  const seg = S.selectedSegObj || getSeg(S.selectedSegId);
  const grp = S.selectedGroupId ? getGroup(S.selectedGroupId) : null;
  const pill = $('#chatTargetPill');
  const clearBtn = $('#chatClearTarget');
  const wrap = pill?.closest('.chat-target-wrap');
  if (seg || grp) {
    const label = (grp && (grp.count > 1 || !seg))
      ? `${grp.name}`
      : `${seg.name} · ${shortDimForSeg(seg)}`;
    pill.textContent = grp?.name || seg.name;
    pill.title = label;
    pill.classList.add('has-target');
    wrap?.classList.add('active');
    clearBtn.hidden = false;
    $('#chatInput').placeholder = `Edit ${grp ? grp.name : seg.name}…`;
  } else {
    pill.textContent = mesh ? 'Whole part' : '';
    pill.removeAttribute('title');
    pill.classList.remove('has-target');
    wrap?.classList.remove('active');
    clearBtn.hidden = true;
    $('#chatInput').placeholder = mesh
      ? 'Describe an edit…'
      : 'Open a part to edit…';
  }

  const chipsEl = $('#chatChips');
  const chips = mesh ? getQuickPromptsForSegment(seg, S.analysis) : [];
  $('#quickEdits').hidden = !chips.length;
  chipsEl.innerHTML = chips.map(c => `<button type="button" class="chat-chip" data-prompt="${esc(c.prompt)}">${esc(c.label)}</button>`).join('');
  chipsEl.querySelectorAll('.chat-chip').forEach(btn => {
    btn.onclick = () => {
      $('#chatInput').value = btn.dataset.prompt;
      handleChatSubmit(btn.dataset.prompt);
    };
  });
}

function updateLastChangePill(text = S.lastChangeSummary){
  if (text !== undefined && text !== S.lastChangeSummary) S.lastChangeSummary = text;
  const el = $('#lastChangePill');
  if (!el) return;
  const isDockCollapsed = $('#chatDock')?.classList.contains('minimized');
  const show = !!S.lastChangeSummary && (!S.chatLogOpen || isDockCollapsed);
  if (show) {
    el.textContent = S.lastChangeSummary;
    el.title = S.lastChangeSummary;
    el.hidden = false;
  } else {
    el.textContent = '';
    el.hidden = true;
  }
}

function appendChatMessage(role, text, badge = null){
  const log = $('#chatLog');
  const div = document.createElement('div');
  div.className = `chat-msg ${role}`;
  const bLabel = badge || (role === 'user' ? 'You' : role === 'error' ? 'Error' : 'CadGen');
  div.innerHTML = `<span class="msg-badge">${esc(bLabel)}</span><p>${esc(text)}</p>`;
  log.appendChild(div);
  S.chatLogOpen = true;
  log.hidden = false;
  $('#chatHistoryBtn').hidden = false;
  updateHistoryToggle();
  log.scrollTop = log.scrollHeight;
  if (role === 'success') { S.lastChangeSummary = text; }
  updateLastChangePill(S.lastChangeSummary);
}

function updateHistoryToggle() {
  const button = $('#chatHistoryBtn');
  button.title = S.chatLogOpen ? 'Hide changes' : 'Show changes';
  button.setAttribute('aria-label', button.title);
  button.setAttribute('aria-expanded', String(S.chatLogOpen));
}

$('#chatHistoryBtn').onclick = () => {
  S.chatLogOpen = !S.chatLogOpen;
  $('#chatLog').hidden = !S.chatLogOpen;
  updateHistoryToggle();
  updateLastChangePill(S.lastChangeSummary);
};

function updateChatToggle(min) {
  const btn = $('#chatMinBtn');
  btn.setAttribute('aria-expanded', String(!min));
  btn.title = min ? 'Expand edit bar' : 'Collapse edit bar';
  btn.setAttribute('aria-label', btn.title);
}
$('#chatMinBtn').onclick = () => {
  const min = $('#chatDock').classList.toggle('minimized');
  updateChatToggle(min);
  updateLastChangePill(S.lastChangeSummary);
};

// Operations run on a copy, so history can retain the previous geometry's CPU buffers.
// Keep the inspector, exported code and quality results with the geometry they describe.
function snapshot() {
  const { tree, vba, checks, metrics, verdict, dirty, sel, selectedSegId, selectedGroupId,
          editCount, editOps, meshEdited } = S;
  return {
    geo: mesh.geometry,
    state: structuredClone({ tree, vba, checks, metrics, verdict, dirty, sel,
      selectedSegId, selectedGroupId, editCount, editOps, meshEdited }),
  };
}

function recordEdit(previous) {
  if (!previous.state.editCount) S.originalState = previous.state;
  S.undoStack.push(previous);
  if (S.undoStack.length > 30) S.undoStack.shift();
  S.redoStack = [];
}

function restoreSnapshot({ geo, state }) {
  Object.assign(S, structuredClone(state));
  S.selectedSegObj = null;
  S.selectedSegs = [];
  frame(geo, { keepView: true, resetOriginal: false });
  // Rebind selections to the rebuilt topology, including groups with multiple faces.
  const group = getGroup(S.selectedGroupId);
  const ids = group?.segIds || [S.selectedSegId];
  S.selectedSegs = ids.map(getSeg).filter(Boolean);
  S.selectedSegObj = S.selectedSegs[0] || null;
  refreshSelectionVisuals();
  renderInspector();
  render();
}

function applyUndo(){
  if (!S.undoStack.length) return;
  S.redoStack.push(snapshot());
  restoreSnapshot(S.undoStack.pop());
  updateLastChangePill('Undid edit');
  appendChatMessage('assistant', 'Undid the last edit.', 'Undo');
}

function applyRedo(){
  if (!S.redoStack.length) return;
  S.undoStack.push(snapshot());
  restoreSnapshot(S.redoStack.pop());
  updateLastChangePill('Restored edit');
  appendChatMessage('assistant', 'Reapplied the last edit.', 'Redo');
}

function resetToOriginal(){
  if (!S.originalGeo || !S.originalState || !S.editCount) return;
  recordEdit(snapshot());
  restoreSnapshot({ geo: S.originalGeo.clone(), state: S.originalState });
  updateLastChangePill('');
  appendChatMessage('assistant', 'Restored original imported model.', 'Reset');
}

function getCameraViewContext(){
  return {
    camRight: new THREE.Vector3(1, 0, 0).applyQuaternion(camera.quaternion).toArray(),
    camUp: new THREE.Vector3(0, 1, 0).applyQuaternion(camera.quaternion).toArray(),
    camForward: new THREE.Vector3(0, 0, -1).applyQuaternion(camera.quaternion).toArray(),
  };
}

async function handleChatSubmit(rawText){
  const text = (rawText ?? $('#chatInput').value).trim();
  if (!text || !mesh) return;
  $('#chatInput').value = '';
  updateSendButton();
  appendChatMessage('user', text);

  const selectedSeg = S.selectedSegObj || getSeg(S.selectedSegId);
  const selectedSegs = S.selectedSegs;
  const prevGrpId = S.selectedGroupId;
  // Each part switch, undo, redo and committed geometry change creates a new mesh.
  const sourceMesh = mesh;
  const viewContext = getCameraViewContext();
  let parsed = parseLocalChatCommand(text, selectedSeg, S.analysis, viewContext);

  if (parsed.ok && parsed.clientAction) {
    if (parsed.clientAction === 'undo') applyUndo();
    else if (parsed.clientAction === 'redo') applyRedo();
    else if (parsed.clientAction === 'reset') resetToOriginal();
    else if (parsed.clientAction === 'export_stl') downloadCurrentSTL();
    else if (parsed.clientAction === 'toggle_xray') { $('#xrayToggle').click(); appendChatMessage('success', `X-Ray ${xray ? 'enabled' : 'disabled'}.`, 'View'); }
    else if (parsed.clientAction === 'toggle_wire') { $('#wire').click(); appendChatMessage('success', `Wireframe ${wire ? 'enabled' : 'disabled'}.`, 'View'); }
    else if (parsed.clientAction === 'fit_view') { $('#fit').click(); appendChatMessage('success', 'Fitted model to view.', 'View'); }
    else if (parsed.clientAction === 'select_by_name') {
      const q = parsed.query || '';
      const found = (S.analysis?.segments || []).find(s => s.name.toLowerCase().includes(q) || s.kind.toLowerCase().includes(q));
      if (found) {
        selectSegment(found.id, { focusChat: true });
        appendChatMessage('success', `Selected ${found.name} (${found.subtitle || ''}).`, 'Select');
      } else {
        appendChatMessage('error', `No feature matching "${q}" found.`);
      }
    } else if (parsed.clientAction === 'measure') {
      const sz = new THREE.Vector3(); mesh.geometry.boundingBox.getSize(sz);
      const partTxt = `Part bounds: ${sz.x.toFixed(2)} × ${sz.y.toFixed(2)} × ${sz.z.toFixed(2)} mm.`;
      const selTxt = selectedSeg ? ` Selected ${selectedSeg.name}: ${selectedSeg.subtitle || ''}.` : '';
      appendChatMessage('success', partTxt + selTxt, 'Measure');
    }
    return;
  }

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
          features: (S.analysis?.segments || []).slice(0, 40).map(s => ({
            id: s.id, name: s.name, kind: s.kind, subtitle: s.subtitle, editableParams: s.editableParams, bounds: s.bounds, center: s.center,
          })),
          bounds: S.analysis?.bounds || null,
          axis_index: S.analysis?.axisIndex ?? 2,
          view_context: viewContext,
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

  if (mesh !== sourceMesh) return;
  if (!parsed.ok) {
    appendChatMessage('error', parsed.error || 'Could not understand that edit command.');
    return;
  }

  const prevKind = selectedSeg?.kind;
  const prevName = selectedSeg?.name;
  let previous;
  try {
    // The editor mutates vertex data as it goes. A later operation can still fail.
    const geometry = sourceMesh.geometry.clone();
    const topo = { ...S.topo, geometry, vertCoords: S.topo.vertCoords.slice() };
    const result = await executeOperations(parsed.operations, {
      geometry, topo, analysis: S.analysis, selectedSeg, selectedSegs, tree: S.tree,
    });

    if (mesh !== sourceMesh) return;
    if (!result.ok) {
      updateEditorControls();
      appendChatMessage('error', result.error || 'Geometry edit failed.');
      return;
    }

    previous = snapshot();
    S.editCount++;
    S.meshEdited = true;
    S.editOps = [...(S.editOps || []), ...(result.changedParams?.length ? result.changedParams : parsed.operations)];
    S.selectedSegObj = null;
    S.selectedSegs = [];
    const treeTouched = syncTreeWithChanges(S.tree, result.changedParams || [], S.analysis);
    if (treeTouched) { S.dirty = true; S.checks = []; }

    frame(result.geometry, { keepView: true, resetOriginal: false });

    if (prevGrpId && prevGrpId.startsWith('grp_')) {
      const remGrp = getGroup(prevGrpId);
      if (remGrp) {
        const list = remGrp.segIds.map(id => getSeg(id)).filter(Boolean);
        S.selectedSegs = list; S.selectedSegObj = list[0]; S.selectedSegId = list[0]?.id; S.selectedGroupId = remGrp.id;
        refreshSelectionVisuals();
      }
    } else if (prevName || prevKind) {
      const rematch = S.analysis.segments.find(s => s.name === prevName) ||
                      S.analysis.segments.find(s => s.kind === prevKind);
      if (rematch) {
        S.selectedSegId = rematch.id; S.selectedSegObj = rematch; S.selectedSegs = [rematch]; S.selectedGroupId = rematch.id;
        refreshSelectionVisuals();
      }
    }

    S.vba = serverVba || generateBrowserVBA(S.partId, S.analysis, S.topo);
    renderInspector();
    render();
    recordEdit(previous);
    previous = null;
    updateEditorControls();

    if (!serverVba && S.serverOnline && treeTouched && S.tree && S.partId) {
      const editedMesh = mesh;
      const tree = S.tree;
      const vr = await fetch('/api/validate', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ part_id: S.partId, tree }),
      }).then(response => response.ok ? response.json() : null).catch(() => null);
      if (mesh !== editedMesh || S.tree !== tree) return;
      if (vr && !vr.error && vr.vba) {
        S.tree = vr.tree || tree; S.vba = vr.vba; S.checks = vr.checks || [];
        S.metrics = vr.metrics || S.metrics; S.verdict = vr.verdict || S.verdict; S.dirty = false;
        renderInspector();
        render();
      }
    }

    const msg = result.summaryLines.length ? result.summaryLines.join(' · ') : (serverReply || 'Applied geometry edit.');
    appendChatMessage('success', msg, 'Applied');
    if (shell.classList.contains('hide-chat') || $('#chatDock').classList.contains('minimized')) notify(msg);
  } catch (err) {
    if (previous) restoreSnapshot(previous);
    else if (mesh !== sourceMesh) return;
    updateEditorControls();
    appendChatMessage('error', `Edit error: ${err.message || err}`);
  }
}

$('#chatForm').addEventListener('submit', (e) => {
  e.preventDefault();
  handleChatSubmit();
});
$('#chatClearTarget').onclick = () => selectSegment(null);
$('#undoBtn').onclick = applyUndo;
$('#redoBtn').onclick = applyRedo;
$('#resetMeshBtn').onclick = resetToOriginal;

async function exportAs(format = 'stl'){
  if (!mesh) return;
  try {
    const { blob, filename } = await exportCadGeometry(mesh.geometry, format, S.partId || 'part');
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    const base = filename.replace(/\.[a-z0-9]+$/i, '');
    const ext = filename.split('.').pop();
    a.download = `${base}${S.editCount ? '_edited' : ''}.${ext}`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
    notify(`Exported ${ext.toUpperCase()}`);
  } catch (err) {
    notify(`Export failed: ${err.message || err}`);
  }
}
function downloadCurrentSTL(){ return exportAs('stl'); }
$('#dlStl').onclick = () => exportAs('stl');
$('#dlObj').onclick = () => exportAs('obj');
$('#dlGlb').onclick = () => exportAs('glb');
$('#dlDxf').onclick = () => exportAs('dxf');
$('#dlSvg').onclick = () => exportAs('svg');

/* ---------------- Highlighting VBA & Metrics ---------------- */
function highlight(vba){
  return vba.split('\n').map(line => {
    const q = line.indexOf("'");
    let code = q >= 0 ? line.slice(0, q) : line;
    const cmt = q >= 0 ? line.slice(q) : '';
    const strings = [];
    code = code.replace(/"([^"]*)"/g, (m, s) => { strings.push(s); return `\x00STR${strings.length - 1}\x00`; });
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

function renderMetricsHud(m, vText) {
  const hud = $('#metricsHud');
  if (!hud) return;
  if (!S.tree && !m.iou && !m.iou_global) { hud.style.display = 'none'; return; }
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
    metric('Global shape IoU', '>= 0.90', iouG, .90),
    metric('Fine / edge IoU', '>= 0.70', fine, .70),
    metric('Silhouette overlap', '>= 0.85', sil, .85),
    metric('Cavity / detail IoU', '>= 0.65', iouD, .65),
    metric('Pattern consistency', '>= 0.85', pat, .85),
    metric('Volume deviation', '< 5%', volume, 5, true),
  ];

  const vt = vText || 'AUDIT';
  const badgeCls = vt.includes('PASS') ? 'pass' : (vt.includes('REJECT') || vt.includes('FAIL') || vt.includes('ERROR')) ? 'fail' : 'warn';
  hud.innerHTML = `
    <div class="hud-header"><span class="hud-title">Reconstruction Audit</span><span class="hud-badge ${badgeCls}">${esc(vt)}</span></div>
    <table class="hud-table"><thead><tr><th>Metric</th><th style="text-align:right">Target</th><th style="text-align:right">Measured</th><th style="text-align:right">Status</th></tr></thead>
    <tbody>${rows.map(r => `<tr><td>${esc(r.name)}</td><td style="text-align:right;color:var(--fg-faint)">${esc(r.target)}</td><td class="val">${esc(r.val)}</td><td class="st ${r.status}">${r.status}</td></tr>`).join('')}</tbody></table>
  `;
  hud.style.display = 'block';
}

function partSummary() {
  const size = mesh.geometry.boundingBox.getSize(new THREE.Vector3());
  const triangles = (mesh.geometry.index || mesh.geometry.attributes.position).count / 3;
  const measurements = ['Width', 'Depth', 'Height'].map((label, i) =>
    `<div><dt>${label}</dt><dd>${size.getComponent(i).toFixed(2)} mm</dd></div>`
  ).join('');
  return `<dl class="part-info">${measurements}
    <div><dt>Triangles</dt><dd>${triangles.toLocaleString()}</dd></div>
    </dl><p class="inspector-tip">Select a feature on the model to inspect or edit its dimensions.</p>`;
}

function render(){
  $('#hdrPart').textContent = welcomeVisible() ? 'Workspace' : modelName();
  if ($('#dl')) $('#dl').disabled = !S.vba;
  if ($('#copy')) $('#copy').disabled = !S.vba;
  if ($('#btnCheck')) $('#btnCheck').disabled = !S.tree || !S.serverOnline;
  if ($('#btnRefine')) $('#btnRefine').disabled = !S.tree || !S.serverOnline;
  if ($('#btnBuild')) $('#btnBuild').disabled = (!S.tree && !S.vba) || !S.partId;

  const m = S.metrics || {};
  const qg = (S.tree && S.tree.measurements && S.tree.measurements.quality_gate) || {};
  const vText = qg.verdict || S.verdict || '';
  renderMetricsHud(m, vText);

  const groups = (S.tree && S.tree.groups) || [];
  const nf = groups.reduce((a,g)=>a+(g.features||[]).length,0);
  const meas = (S.tree && S.tree.measurements) || {};
  const nfail = S.checks.filter(c=>c.status==='FAIL').length;
  const axisStr = meas.base_axis ? ` · Axis ${meas.base_axis}` : '';
  const failStr = (S.checks.length && nfail) ? ` · ${nfail} failing` : '';
  $('#treeMeta').textContent = groups.length ? `${nf} feature${nf === 1 ? '' : 's'}${axisStr}${failStr}` : '';
  $('#treeTitle').textContent = groups.length ? 'CAD feature tree' : 'Part information';
  $('#qualityEmpty').hidden = !!S.tree;
  $('.quality-actions').hidden = !S.tree;
  $('#reportDownload').disabled = !S.tree && !S.analysis;
  $('.validation-scope').hidden = !S.tree;
  if (S.dirty) $('#metricsHud').style.display = 'none';

  $('#tree').innerHTML = groups.length ? groups.map((g,gi)=>{
    const rows = (g.features||[]).map((f,fi)=>{
      const c = checkFor(g.name, fi);
      const st = c ? c.status : '';
      const detail = c ? (c.check === 'geometric' ? (c.iou == null ? '' : 'IoU ' + c.iou) : (c.measured == null ? '' : `${c.expected} vs ${c.measured}`)) : '';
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
  }).join('') : mesh ? partSummary() : '';

  $('#tree').querySelectorAll('.feat').forEach(el=>{
    const gi = +el.dataset.g, fi = +el.dataset.f;
    const key = `${gi}:${fi}`;
    el.onkeydown = e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); el.click(); } };
    el.onpointerenter = () => {
      const segIds = S.analysis?.treeLinks?.get(key) || [];
      if (segIds.length) {
        setHoveredSegs(segIds.map(idx => S.analysis.segments[idx]).filter(Boolean), null);
      } else {
        const f = S.tree?.groups?.[gi]?.features?.[fi];
        showMarker(f ? featureBox(f) : null);
      }
    };
    el.onpointerleave = () => {
      setHoveredSegs([]);
      if (!S.selectedSegId) showMarker(null);
    };
    el.onclick = () => {
      S.sel = { g: gi, f: fi };
      const segIds = S.analysis?.treeLinks?.get(key) || [];
      if (segIds.length) {
        selectSegment(S.analysis.segments[segIds[0]]?.id || null, { focusChat: true });
      } else {
        S.selectedSegId = null; S.selectedSegObj = null; S.selectedSegs = [];
        refreshSelectionVisuals(); renderInspector(); renderTreeSelectionOnly();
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
  $('#codeMeta').textContent = S.vba ? `${S.vba.split('\n').length} lines` : 'VBA';
  $('#saveMacro').disabled = !S.vba;
  if (renderedCode === S.vba) return;
  renderedCode = S.vba;
  const lines = highlight(S.vba || '').split('\n').map((line, i) =>
    `<div class="code-line"><span class="line-number" aria-hidden="true">${i+1}</span><code>${line || ' '}</code></div>`);
  // Fold only a generated comment banner. Downloads and clipboard always use the source.
  const banner = S.vba?.match(/^' ={10,}\r?\n(?:'[^\n]*\n)+' ={10,}/m);
  if (banner) {
    const start = S.vba.slice(0, banner.index).split('\n').length - 1;
    const comments = lines.splice(start, banner[0].split('\n').length);
    lines.splice(start, 0, `<details class="macro-header"><summary>Macro details</summary>${comments.join('')}</details>`);
  }
  $('#code').innerHTML = S.vba ? lines.join('') : '<div class="code-empty">No VBA available for this part.</div>';
  $('#code').scrollTop = 0; $('#code').scrollLeft = 0;
}

const NUMERIC = ['thickness','width','depth','radius','diameter','height',
  'sweep_deg','start_deg','angle','r_inner','r_outer','tilt_deg','azimuth_deg',
  'z_from','z_to','z_base','z_top','z_bottom','cx','cy','cz','x1','y1','x2','y2',
  'inner_diameter','length'];

function parameterName(key) {
  const name = key.replaceAll('_', ' ').replace('mm2', 'mm²');
  return esc(name.charAt(0).toUpperCase() + name.slice(1));
}

function renderInspector(){
  const el = $('#insp');
  const seg = S.selectedSegObj || getSeg(S.selectedSegId);
  const grp = S.selectedGroupId ? getGroup(S.selectedGroupId) : null;
  const f = (S.sel && S.tree) ? S.tree.groups?.[S.sel.g]?.features?.[S.sel.f] : null;
  const g = (S.sel && S.tree) ? S.tree.groups?.[S.sel.g] : null;

  if (!seg && !f) { el.innerHTML = ''; return; }

  if (seg) {
    const c = seg.cylFit;
    const ep = seg.editableParams || {};
    const paramRows = Object.entries(ep).map(([k, v]) => `
      <div class="kv"><label for="seg-param-${esc(k)}">${parameterName(k)}</label>
      <input id="seg-param-${esc(k)}" data-segk="${esc(k)}" value="${Number(v).toFixed(2)}" ${k === 'area_mm2' || k === 'elevation' ? 'readonly style="opacity:.65"' : ''}></div>
    `).join('');

    const title = grp && grp.count > 1 ? grp.name : seg.name;
    const sub = grp && grp.count > 1 ? `${grp.count} matching features` : (seg.subtitle || '');

    el.innerHTML = `
      <div class="verdictline">
        <div><strong>${esc(title)}</strong><br><span style="color:var(--fg-faint);font-size:13px">${esc(sub)}</span></div>
        <button class="sm ghost" id="iSegClear" title="Clear selection">×</button>
      </div>
      <div class="body">${paramRows || '<span style="color:var(--fg-faint);font-size:14px">Use the chat bar below to extrude, offset, or cut features.</span>'}</div>
      <div class="actions">
        ${c ? `<button class="sm primary" id="iSegApply">Apply</button>` : ''}
        <button class="sm" id="iSegExtrude">+2 mm</button>
        <button class="sm" id="iSegPush">-2 mm</button>
        <button class="sm danger-btn" id="iSegRemove">${grp && grp.count > 1 ? `Delete (${grp.count})` : 'Delete'}</button>
      </div>
    `;
    $('#iSegClear').onclick = () => selectSegment(null);
    $('#iSegExtrude').onclick = () => handleChatSubmit(c ? 'increase diameter by 2 mm' : 'extrude +2 mm');
    $('#iSegPush').onclick = () => handleChatSubmit(c ? 'decrease diameter by 2 mm' : 'push -2 mm');
    $('#iSegRemove').onclick = () => handleChatSubmit('delete selected feature');
    if ($('#iSegApply')) {
      $('#iSegApply').onclick = () => {
        const diaIn = el.querySelector('input[data-segk="diameter"]');
        const radIn = el.querySelector('input[data-segk="radius"]');
        const hIn = el.querySelector('input[data-segk="height"], input[data-segk="length"]');
        if (diaIn && Number.isFinite(parseFloat(diaIn.value)) && Math.abs(parseFloat(diaIn.value) - ep.diameter) > 1e-3) {
          handleChatSubmit(`set diameter to ${parseFloat(diaIn.value)} mm`);
        } else if (radIn && Number.isFinite(parseFloat(radIn.value)) && Math.abs(parseFloat(radIn.value) - ep.radius) > 1e-3) {
          handleChatSubmit(`set radius to ${parseFloat(radIn.value)} mm`);
        } else if (hIn && Number.isFinite(parseFloat(hIn.value))) {
          handleChatSubmit(`set height to ${parseFloat(hIn.value)} mm`);
        }
      };
    }
    return;
  }

  const c = checkFor(g.name, S.sel.f);
  let vline = '<span style="color:var(--fg-faint)">not checked</span>';
  if (c){
    const col = c.status==='PASS'?'var(--ok)':c.status==='FAIL'?'var(--bad)':'var(--unk)';
    vline = c.check === 'geometric' ? `<b style="color:${col}">${c.status}</b> · IoU ${c.iou ?? '-'}` : `<b style="color:${col}">${c.status}</b>`;
  }
  const fields = Object.keys(f).filter(k => k!=='kind' && NUMERIC.includes(k));
  el.innerHTML = `
    <div class="verdictline"><span>${esc(g.name)} / ${esc(f.kind)}</span> ${vline}</div>
    <div class="body">${fields.map(k=>`<div class="kv"><label for="parameter-${esc(k)}">${parameterName(k)}</label><input id="parameter-${esc(k)}" data-k="${esc(k)}" value="${Number(f[k]).toFixed(4)}"></div>`).join('') || '<span style="color:var(--fg-faint)">no numeric parameters</span>'}</div>
    <div class="actions"><button class="sm" id="iApply">Apply</button><button class="sm" id="iReject">Remove</button><button class="sm primary" id="iRerun">Validate</button></div>`;

  showMarker(featureBox(f));
  $('#iReject').onclick = () => {
    S.tree.groups[S.sel.g].features.splice(S.sel.f, 1);
    if (!S.tree.groups[S.sel.g].features.length) S.tree.groups.splice(S.sel.g,1);
    S.sel = null; S.dirty = true; S.checks = [];
    renderInspector(); render();
  };
  $('#iApply').onclick = () => {
    el.querySelectorAll('input[data-k]').forEach(inp=>{ const v = parseFloat(inp.value); if (Number.isFinite(v)) f[inp.dataset.k] = v; });
    S.dirty = true; S.checks = []; renderInspector(); render();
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
    case 'hole': return [f.cx-f.radius,f.cy-f.radius,-B,f.cx+f.radius,f.cy+f.radius,B];
    case 'boss': return [f.cx-f.diameter/2,f.cy-f.diameter/2,f.z_base,f.cx+f.diameter/2,f.cy+f.diameter/2,f.z_base+f.height];
    default: return null;
  }
}

/* ---------------- server calls ---------------- */
function busy(on){
  if ($('#btnCheck')) $('#btnCheck').disabled = on || !S.tree || !S.serverOnline;
  if ($('#btnRefine')) $('#btnRefine').disabled = on || !S.tree || !S.serverOnline;
  if ($('#btnBuild')) $('#btnBuild').disabled = on || !S.partId || (!S.tree && !S.vba && !mesh);
}

function arrayBufferToBase64(buf){
  const bytes = new Uint8Array(buf);
  const chunks = [];
  for (let i = 0; i < bytes.length; i += 0x8000) {
    chunks.push(String.fromCharCode(...bytes.subarray(i, i + 0x8000)));
  }
  return btoa(chunks.join(''));
}

async function probeInventorBase(base, timeoutMs = 4500){
  try {
    const ctrl = new AbortController();
    const t = setTimeout(() => ctrl.abort(), timeoutMs);
    const res = await fetch(`${base}/api/build/status`, { signal: ctrl.signal });
    clearTimeout(t);
    if (!res.ok) return null;
    const r = await res.json();
    if (r && r.available) return { base, status: r };
  } catch (_) {}
  return null;
}

async function checkInventor(){
  const same = await probeInventorBase('', 2500);
  let hit = same;
  if (!hit) {
    const candidates = ['http://127.0.0.1:8001', 'http://localhost:8001', 'http://127.0.0.1:8000', 'http://localhost:8000'];
    try {
      const results = await Promise.all(candidates.map((b) => probeInventorBase(b, 4500)));
      hit = results.find(Boolean) || null;
    } catch (_) {}
  }
  if (hit) {
    S.inventor = true;
    S.inventorBaseUrl = hit.base;
    return hit.status;
  }
  S.inventor = false;
  S.inventorBaseUrl = '';
  return null;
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
function hideBuildModal() { $('#buildModal').classList.remove('open'); modalTrigger?.focus(); }
function showInventorInstructions(reason = ''){
  const bridgeCmd = 'python -m cadgen.server --port 8001';
  showBuildModal({title:'Connect Local Autodesk Inventor Bridge', html:`
    <p>Start the local Windows CAD bridge while Autodesk Inventor is open, then click <strong>Retry Connection</strong>:</p>
    <pre style="margin:10px 0;padding:10px;border-radius:8px;background:var(--surface);font-size:14px;overflow:auto">${esc(bridgeCmd)}</pre>
    <div style="display:flex;gap:8px;flex-wrap:wrap;margin-bottom:10px">
      <button type="button" class="sm primary" id="modalRetryBridge">Retry Connection</button>
      <button type="button" class="sm" id="modalCopyCmd">Copy Bridge Command</button>
      <a class="sm" href="http://127.0.0.1:8001/app" target="_blank" rel="noopener" style="text-decoration:none;display:inline-flex;align-items:center">Open Local Bridge</a>
    </div>
    <p style="font-size:14px;color:var(--fg-dim)">Or use the VBA macro directly: press <kbd>Alt + F11</kbd> in Autodesk Inventor, insert a module, paste, and run <code>Main</code>.</p>
    ${reason ? `<p style="margin-top:8px;color:var(--fg-faint);font-size:14px">${esc(reason)}</p>` : ''}`});
  setTimeout(() => {
    const retryBtn = document.getElementById('modalRetryBridge');
    if (retryBtn) retryBtn.onclick = async () => {
      retryBtn.textContent = 'Checking…';
      retryBtn.disabled = true;
      const st = await checkInventor();
      if (st && st.available) {
        hideBuildModal();
        buildLive();
      } else {
        retryBtn.disabled = false;
        retryBtn.textContent = 'Not found — Retry';
      }
    };
    const copyCmdBtn = document.getElementById('modalCopyCmd');
    if (copyCmdBtn) copyCmdBtn.onclick = async () => {
      await copyToClipboard(bridgeCmd);
      copyCmdBtn.textContent = 'Copied Command';
    };
  }, 0);
}

function setInventorDownload(url) {
  S.iptUrl = url || null;
  for (const button of [$('#dlIpt'), $('#modalDlIpt')]) {
    button.style.display = url ? 'inline-block' : 'none';
    button.disabled = !url;
  }
}

async function buildLive(){
  if (!S.partId || !mesh) { notify('Load or import a CAD file first.'); return; }
  const sourceMesh = mesh;
  if (!S.inventor) {
    await checkInventor();
    if (sourceMesh !== mesh) return;
    if (!S.inventor) {
      showInventorInstructions('Local Autodesk Inventor COM bridge was not detected. Keep Inventor and cadgen server running on Windows, or export the updated VBA macro.');
      return;
    }
  }
  busy(true);
  try {
    const base = S.inventorBaseUrl || '';
    const stlBuf = geometryToBinarySTL(mesh.geometry);
    const payload = {
      time_budget_s: 240,
      mesh_edited: !!S.meshEdited,
      stl_base64: arrayBufferToBase64(stlBuf),
      edit_ops: S.editOps || [],
      tree: S.meshEdited ? null : S.tree,
      filename: `${S.partId || 'part'}${S.meshEdited ? '_edited' : ''}.stl`,
    };
    const response = await fetch(`${base}/api/build/` + encodeURIComponent(S.partId), {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const r = await response.json();
    if (sourceMesh !== mesh) return;
    if (!response.ok || (!r.ok && (r.built || 0) === 0)) {
      showInventorInstructions(r.reason || r.error || 'Live build could not complete.');
      return;
    }
    if (r.tree) {
      S.tree = r.tree;
      if (S.analysis && S.topo) S.analysis.treeLinks = linkTreeToSegments(S.analysis.segments, S.tree, S.analysis.axisIndex, S.topo);
    }
    if (r.vba) { S.vba = r.vba; renderedCode = null; }
    if (r.metrics) S.metrics = r.metrics;
    if (r.verdict) S.verdict = r.verdict;
    if (r.ipt_url) {
      const fullIpt = r.ipt_url.startsWith('http') ? r.ipt_url : `${base}${r.ipt_url}`;
      setInventorDownload(fullIpt);
    }
    renderInspector();
    render();
    const accTxt = r.metrics?.iou != null ? ` · Shape IoU ${(Number(r.metrics.iou) * 100).toFixed(1)}%` : '';
    const volTxt = r.volume_error_pct != null ? ` · Volume diff ${r.volume_error_pct}%` : '';
    const paramTxt = r.parameters_count ? ` · ${r.parameters_count} parametric $fx params` : '';
    showBuildModal({
      title: 'Built Live in Autodesk Inventor',
      html: `<p><strong>${esc(r.part_id || S.partId)}</strong>${S.meshEdited ? ' (with browser edits)' : ''} built in <strong>${esc(r.document || 'Active Part')}</strong>.</p>
             <p style="margin-top:8px;color:var(--fg-dim)">${esc(r.built)} native features · Material: ${esc(r.material || 'Aluminum 6061')}${esc(paramTxt)}${esc(accTxt)}${esc(volTxt)}</p>`
    });
  } catch (error) {
    if (sourceMesh === mesh) showInventorInstructions(error.message);
  } finally {
    if (sourceMesh === mesh) busy(false);
  }
}
$('#btnBuild').onclick = buildLive;

async function revalidate(){
  if (!S.tree || !S.partId) return;
  const sourceMesh = mesh;
  busy(true);
  try{
    const r = await (await fetch('/api/validate', { method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({ part_id:S.partId, tree:S.tree })})).json();
    if (sourceMesh !== mesh) return;
    if (r.error){ notify('Validation error: ' + r.error); return; }
    S.tree = r.tree; S.vba = r.vba; S.checks = r.checks || []; S.metrics = r.metrics || {}; S.verdict = r.verdict; S.dirty = false;
  } catch (error) {
    if (sourceMesh === mesh) notify('Validation failed: ' + error.message);
    return;
  } finally {
    if (sourceMesh === mesh) busy(false);
  }
  renderInspector(); render();
}

async function autofix(){
  if (!S.tree || !S.partId) return;
  const sourceMesh = mesh;
  busy(true);
  try{
    const r = await (await fetch('/api/refine', { method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({ part_id:S.partId, tree:S.tree })})).json();
    if (sourceMesh !== mesh) return;
    if (r.error){ notify('Refinement error: ' + r.error); return; }
    S.tree = r.tree; S.vba = r.vba; S.checks = r.checks || []; S.metrics = r.metrics || {}; S.verdict = r.verdict; S.dirty = false;
  } catch (error) {
    if (sourceMesh === mesh) notify('Refinement failed: ' + error.message);
    return;
  } finally {
    if (sourceMesh === mesh) busy(false);
  }
  S.sel = null; renderInspector(); render();
}
$('#btnCheck').onclick = revalidate;
$('#btnRefine').onclick = autofix;

function adopt(r){
  S.partId = r.part_id || S.partId; S.tree = r.tree; S.vba = r.vba || '';
  setInventorDownload(r.ipt_url);
  checkInventor();
  S.checks = r.checks || []; S.metrics = r.metrics || {}; S.verdict = r.verdict || ''; S.sel = null; S.dirty = false;
  if (S.analysis && S.topo) S.analysis.treeLinks = linkTreeToSegments(S.analysis.segments, S.tree, S.analysis.axisIndex, S.topo);
  if (!S.vba && S.analysis && S.topo) S.vba = generateBrowserVBA(S.partId, S.analysis, S.topo);
  renderedCode = null;
  renderOverviewLayers(); renderInspector(); render();
}
window.adopt = adopt; window.showSTL = showSTL; window.S = S;

/* ---- Queue & Samples ---- */
const Q = [];
function renderQueue(){
  const el = $('#list');
  $('#queueCount').textContent = String(Q.length);
  if (!Q.length){ el.innerHTML = '<div class="files-empty">No parts imported yet.</div>'; return; }
  el.innerHTML = Q.map((q,i)=>{
    return `<button class="row${q.sel?' sel':''}" data-i="${i}" aria-pressed="${!!q.sel}">
      ${icon('cube')}
      <span class="id" title="${esc(q.filename)}">${esc(q.filename || q.part_id)}</span>
      ${q.sel ? icon('check') : ''}</button>`;
  }).join('');
  filterParts();
  el.querySelectorAll('.row').forEach(row=>{ row.onclick = () => selectQueued(+row.dataset.i); });
}

async function selectQueued(i){
  const q = Q[i];
  if (!q) return;
  if (isCompactViewport()) backdrop.click();
  if (q.sel && mesh) return enterEditor();
  return withLoading(() => openQueued(q));
}

async function openQueued(q) {

  const partUrl = '/api/parts/' + encodeURIComponent(q.part_id);
  try {
    let buf = q.localBuffer;
    if (!buf) {
      if (!q.result && q.job_id) {
        const job = await fetch('/api/jobs/' + q.job_id, { signal:AbortSignal.timeout(5000) })
          .then(res => res.json()).catch(() => null);
        if (job?.result) q.result = job.result;
      }
      if (!q.result && q.part_id) {
        const part = await fetch(partUrl, { signal:AbortSignal.timeout(5000) })
          .then(res => res.json()).catch(() => null);
        if (part && !part.error) q.result = part;
      }
      const response = await fetch(partUrl + '/stl', { signal:AbortSignal.timeout(30000) });
      if (!response.ok) throw new Error();
      buf = await response.arrayBuffer();
    }
    const geometry = loader.parse(buf);
    Q.forEach(x => x.sel = x === q);
    renderQueue();
    clearActive();
    S.partId = q.part_id || q.filename;
    frame(geometry);
    if (q.result) {
      adopt(q.result);
    } else {
      S.vba = generateBrowserVBA(S.partId, S.analysis, S.topo);
    }
    render();
  } catch(_) { notify('Could not open ' + (q.filename || q.part_id)); }
}

function track(q, entry) {
  q.job_id = entry.job_id;
  q.part_id = entry.part_id || q.part_id;
  const events = new EventSource(entry.events_url);
  function complete(job) {
    events.close();
    if (job.state !== 'done' || !job.result) return;
    q.result = job.result;
    // Never reload the mesh or discard edits when background analysis finishes.
    if (q.sel && !S.dirty && !S.meshEdited && !S.editCount) adopt(job.result);
  }
  events.addEventListener('complete', event => complete(JSON.parse(event.data)));
  events.onerror = async () => {
    try {
      const res = await fetch('/api/jobs/' + entry.job_id);
      if (!res.ok) return events.close();
      const job = await res.json();
      if (['done','failed','cancelled'].includes(job.state)) complete(job);
    } catch { /* EventSource retries transient network errors. */ }
  };
}

async function analyze(files, buffers, names) {
  const entries = files.map((_, i) => ({
    part_id:names[i].replace(/\.[a-z0-9]+$/i, ''), filename:names[i],
    localBuffer:buffers[i], sel:i === 0
  }));
  Q.unshift(...entries);
  renderQueue();
  if (!S.serverOnline) return;
  const fd = new FormData();
  files.forEach(file => fd.append('file', file));
  try {
    const res = await fetch('/api/models/upload', { method:'POST', body:fd });
    if (!res.ok) return;
    const up = await res.json();
    (up.queued || [up]).forEach((job, i) => {
      if (entries[i] && job.events_url) track(entries[i], job);
    });
  } catch { /* The local model remains usable if analysis is unavailable. */ }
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
  if (!codeView) collapseCode();
  resultTabs.forEach(item => {
    const selected = item === tab;
    item.setAttribute('aria-selected', String(selected)); item.tabIndex = selected ? 0 : -1;
    $('#'+item.getAttribute('aria-controls')).hidden = !selected;
  });
}
resultTabs.forEach((tab, index) => {
  tab.onclick = () => selectTab(tab);
  tab.onkeydown = event => {
    const step = event.key === 'ArrowLeft' ? -1 : event.key === 'ArrowRight' ? 1 : 0;
    if (!step) return;
    event.preventDefault();
    const next = resultTabs[(index + step + resultTabs.length) % resultTabs.length];
    selectTab(next);
    next.focus();
  };
});

function setCodeExpanded(expanded) {
  shell.classList.toggle('code-expanded', expanded);
  const btn = $('#expandCode');
  btn.innerHTML = icon(expanded ? 'contract' : 'expand');
  btn.title = expanded ? 'Restore split view' : 'Expand code';
  btn.setAttribute('aria-label', btn.title);
  btn.setAttribute('aria-pressed', String(expanded));
}
function collapseCode() {
  if (shell.classList.contains('code-expanded')) setCodeExpanded(false);
}

let toastTimer;
function notify(message){ $('#toast').textContent = message; $('#toast').classList.add('visible'); clearTimeout(toastTimer); toastTimer = setTimeout(() => $('#toast').classList.remove('visible'), 3600); }

function clearActive(){
  S.partId = null; S.tree = null; S.vba = ''; S.checks = []; S.metrics = {}; S.verdict = '';
  S.sel = null; S.dirty = false; S.hoveredSegId = null; S.selectedSegId = null;
  S.hoveredGroupId = null; S.selectedGroupId = null; S.hoveredSegObj = null; S.selectedSegObj = null; S.selectedSegs = [];
  S.chatLogOpen = false;
  $('#chatLog').replaceChildren();
  $('#chatLog').hidden = $('#chatHistoryBtn').hidden = true;
  $('#chatDock').classList.remove('minimized');
  updateChatToggle(false);
  $('#chatInput').value = '';
  highlighter.clear();
  updateLastChangePill('');
  renderInspector();
}

function loadBuiltInSample(url, filename) {
  return withLoading(async () => {
    const response = await fetch(url, { signal:AbortSignal.timeout(15000) });
    if (!response.ok) throw new Error('Could not load the sample. Try again.');
    const buf = await response.arrayBuffer();
    await importFiles([new File([buf], filename, { type: 'application/octet-stream' })], [buf]);
  });
}

const loadSample2DGasket = () => loadBuiltInSample('/assets/flange-gasket-2d.svg', 'flange-gasket-2d.svg');
const loadRing = () => loadBuiltInSample('/assets/ring-sample.stl', 'ring-sample.stl');
const loadCollar = () => loadBuiltInSample('/assets/cylinder-example.stl', 'cylinder-example.stl');
$('#sample').onclick = loadRing;
$('#sampleFlange').onclick = loadCollar;
$('#sample2D').onclick = loadSample2DGasket;

async function importFiles(files, preloadedBuffers = null){
  const valid = Array.from(files).filter(file => isSupportedCadFile(file.name));
  if (!valid.length) {
    notify('Unsupported file. Use STL, STEP, IGES, OBJ, GLB, 3MF, PLY, DXF, SVG, or PNG/JPG.');
    return;
  }
  if (isCompactViewport()) backdrop.click();
  collapseCode();
  return withLoading(() => previewFiles(valid, preloadedBuffers));
}

async function previewFiles(valid, preloadedBuffers) {
  const buffers = preloadedBuffers || await Promise.all(valid.map(f => f.arrayBuffer()));
  const first = valid[0];
  const stem = first.name.replace(/\.[a-z0-9]+$/i, '');
  try {
    const loaded = await loadAnyCadFile(buffers[0], first.name);
    Q.forEach(q => q.sel = false);
    clearActive();
    S.partId = stem;
    frame(loaded.geometry);
    S.vba = generateBrowserVBA(S.partId, S.analysis, S.topo);
    render();

    const uploadFiles = await Promise.all(valid.map(async (f, idx) => {
      if (/\.stl$/i.test(f.name)) return f;
      if (idx === 0) return new File([loaded.stlBuffer], `${stem}.stl`, { type: 'model/stl' });
      const sub = await loadAnyCadFile(buffers[idx], f.name);
      return new File([sub.stlBuffer], f.name.replace(/\.[a-z0-9]+$/i, '.stl'), { type: 'model/stl' });
    }));
    const stlBuffers = await Promise.all(uploadFiles.map((f, i) =>
      i === 0 ? loaded.stlBuffer : f === valid[i] ? buffers[i] : f.arrayBuffer()));
    analyze(uploadFiles, stlBuffers, valid.map(f => f.name));
  } catch (err) {
    notify(`Could not preview ${first.name}: ${err.message || err}`);
  }
}

$('#file').onclick = e => { e.target.value = ''; };
$('#file').onchange = e => { const fs = Array.from(e.target.files || []); if (fs.length) importFiles(fs); };

const drop = $('#drop'); let dragDepth = 0;
addEventListener('dragenter', e=>{e.preventDefault(); if(++dragDepth) drop.classList.add('on');});
addEventListener('dragleave', e=>{e.preventDefault(); if(--dragDepth<=0){dragDepth=0;drop.classList.remove('on');}});
addEventListener('dragover', e=>e.preventDefault());
addEventListener('drop', e=>{
  e.preventDefault(); dragDepth=0; drop.classList.remove('on');
  if (isLoading) return;
  const fs = Array.from(e.dataTransfer.files||[]).filter(f=>isSupportedCadFile(f.name));
  if (fs.length) importFiles(fs);
  else if (e.dataTransfer.files?.length) notify('Unsupported file format dropped.');
});

$('#copy').onclick = async () => {
  if (!S.vba) return;
  if (!await copyToClipboard(S.vba)) return notify('Could not copy the macro.');
  $('#copy').innerHTML = icon('check');
  setTimeout(() => { $('#copy').innerHTML = icon('copy'); }, 1400);
};
$('#saveMacro').onclick = () => $('#dl').click();
$('#dl').onclick = () => {
  if (!S.vba) return;
  const b = new Blob([S.vba], { type: 'text/plain' });
  const a = document.createElement('a'); a.href = URL.createObjectURL(b);
  a.download = (S.partId || 'part') + '.vba'; a.click(); URL.revokeObjectURL(a.href);
};

if ($('#modalClose')) $('#modalClose').onclick = hideBuildModal;
if ($('#modalOk')) $('#modalOk').onclick = hideBuildModal;
if ($('#modalCopy')) $('#modalCopy').onclick = async () => { if (S.vba) { await copyToClipboard(S.vba); notify('Macro copied'); } };
if ($('#modalDl')) $('#modalDl').onclick = () => $('#dl')?.click();
$('#modalDlIpt').onclick = $('#dlIpt').onclick = () => {
  if (S.iptUrl) window.location.href = S.iptUrl;
};
if ($('#buildModal')) $('#buildModal').onclick = e => { if (e.target === $('#buildModal')) hideBuildModal(); };

async function loadHealth(){
  try {
    const response = await fetch('/api/health', { signal:AbortSignal.timeout(3500) });
    const h = await response.json();
    if (!response.ok || !h.ok) throw new Error();
    S.serverOnline = true;
  } catch (_) {
    S.serverOnline = false;
  }
}

window.Q = Q; window.renderQueue = renderQueue;

async function restoreSession(){
  const health = loadHealth();
  const urlParams = new URLSearchParams(location.search);
  const targetModel = urlParams.get('model') || urlParams.get('part');
  try {
    const partsRes = await fetch('/api/parts', { signal:AbortSignal.timeout(4500) });
    if (partsRes.ok) {
      const partsData = await partsRes.json();
      for (const p of (partsData.parts || [])) {
        if (p.part_id && p.has_stl !== false && !Q.some(x => x.part_id === p.part_id)) {
          Q.push({ part_id: p.part_id, filename: p.part_id + '.stl', state: 'done', sel: false, result: null });
        }
      }
    }
  } catch (_) {}
  await health;
  renderQueue();
  if (Q.length) {
    const saved = $('#savedList');
    Q.forEach(q => {
      const button = document.createElement('button');
      button.innerHTML = '<svg class="ui-icon" aria-hidden="true"><use href="#cube-icon"/></svg><span></span><svg class="ui-icon" aria-hidden="true"><use href="#arrow-icon"/></svg>';
      button.querySelector('span').textContent = q.filename;
      button.onclick = () => selectQueued(Q.indexOf(q));
      saved.append(button);
    });
    $('#savedParts').hidden = false;
  }
  // Sample links use the same import flow as the workspace buttons.
  const sample = urlParams.get('sample');
  if (!targetModel && sample === 'ring') {
    await loadRing();
    const prompts = new Map([
      ['bore', 'Set the inner diameter to 22 mm'],
      ['height', 'Set the height to 30 mm'],
      ['scale', 'Scale the whole part by 1.2x'],
    ]);
    const prompt = prompts.get(urlParams.get('edit'));
    if (prompt && mesh && !$('#chatInput').value) {
      $('#chatInput').value = prompt;
      updateSendButton();
    }
    return;
  }
  if (!targetModel && sample === 'collar') return loadCollar();
  if (!targetModel && sample === 'gasket') return loadSample2DGasket();
  if (targetModel) {
    const index = Q.findIndex(q => q.part_id === targetModel || q.filename === targetModel);
    if (index >= 0) await selectQueued(index);
    else notify('This part is unavailable. Choose another file.');
  }
}

let gridVisible = true;
$('#gridToggle').onclick = () => {
  gridVisible = !gridVisible; if (grid) grid.visible = gridVisible;
  $('#gridToggle').setAttribute('aria-pressed', String(gridVisible));
};
$('#cameraViewBtn').onclick = () => {
  const idx = CAMERA_VIEWS.findIndex(([v]) => v === cameraView);
  const next = CAMERA_VIEWS[(idx + 1) % CAMERA_VIEWS.length];
  setCameraView(next[0]);
};

const backdrop = $('#drawerBackdrop');
let layout = {};
try { layout = JSON.parse(localStorage.getItem('cadgen.workspace.layout') || '{}') || {}; } catch (_) {}
if (typeof layout !== 'object') layout = {};
function saveLayout(){ try { localStorage.setItem('cadgen.workspace.layout',JSON.stringify(layout)); } catch (_) {} }

function isCompactViewport(){ return window.innerWidth < 1120; }

function syncPanelButtons(){
  const hideL = shell.classList.contains('hide-left');
  const hideR = shell.classList.contains('hide-right');
  const hideC = shell.classList.contains('hide-chat');
  if (hideR) collapseCode();
  $('#toggleLeft').setAttribute('aria-pressed', String(!hideL));
  $('#toggleRight').setAttribute('aria-pressed', String(!hideR));
  $('#toggleChat').setAttribute('aria-pressed', String(!hideC));
  if (backdrop) {
    backdrop.hidden = !(isCompactViewport() && (!hideL || !hideR));
    $('#mid').inert = !backdrop.hidden;
  }
}

$('#toggleLeft').onclick = () => {
  collapseCode();
  const opening = shell.classList.contains('hide-left');
  shell.classList.toggle('hide-left');
  if (opening && isCompactViewport()) shell.classList.add('hide-right');
  syncPanelButtons();
};
$('#toggleRight').onclick = () => {
  const opening = shell.classList.contains('hide-right');
  shell.classList.toggle('hide-right');
  if (opening && isCompactViewport()) shell.classList.add('hide-left');
  syncPanelButtons();
};
$('#toggleChat').onclick = () => {
  shell.classList.toggle('hide-chat');
  syncPanelButtons();
};
$('#closeLeft').onclick = () => { shell.classList.add('hide-left'); syncPanelButtons(); };
$('#closeRight').onclick = () => { shell.classList.add('hide-right'); syncPanelButtons(); };
if (backdrop) {
  backdrop.onclick = () => {
    shell.classList.add('hide-left', 'hide-right');
    syncPanelButtons();
  };
}

let lastCompact = null;
function applyResponsivePanels(force = false){
  const compact = isCompactViewport();
  if (!force && compact === lastCompact) return;
  lastCompact = compact;
  if (compact) {
    shell.classList.add('hide-left', 'hide-right');
  } else {
    shell.classList.remove('hide-left', 'hide-right');
  }
  syncPanelButtons();
}
window.addEventListener('resize', () => applyResponsivePanels(false));
applyResponsivePanels(true);

function setInspectorWidth(value){
  const maxWidth = Math.max(348, Math.min(720, innerWidth - 700));
  const width = Math.min(maxWidth, Math.max(300, Number(value) || 348));
  const codeView = shell.classList.contains('code-view');
  shell.style.setProperty(codeView ? '--code-width' : '--inspector-width', width + 'px');
  $('#inspectorResize').setAttribute('aria-valuenow', String(width));
  if (codeView) layout.codeWidth = width; else layout.width = width;
}
setInspectorWidth(layout.width); syncPanelButtons();

const separator = $('#inspectorResize');
separator.addEventListener('keydown', event => {
  if (!['ArrowRight', 'ArrowLeft'].includes(event.key)) return;
  event.preventDefault();
  const delta = event.key === 'ArrowRight' ? -20 : 20;
  setInspectorWidth($('#right').offsetWidth + delta);
  saveLayout();
});
separator.addEventListener('pointerdown',event => {
  if (event.button !== 0) return;
  event.preventDefault(); separator.setPointerCapture(event.pointerId); separator.classList.add('dragging');
});
separator.addEventListener('pointermove',event => {
  if (separator.hasPointerCapture(event.pointerId)) setInspectorWidth(shell.getBoundingClientRect().right-event.clientX);
});
separator.addEventListener('pointerup',event => {
  if (separator.hasPointerCapture(event.pointerId)) separator.releasePointerCapture(event.pointerId);
  separator.classList.remove('dragging'); saveLayout();
});

$('#reportDownload').onclick = () => {
  if (!S.tree && !S.analysis) return;
  const report = {
    schema_version: 2, part_id: S.partId, exported_at: new Date().toISOString(), edit_count: S.editCount,
    detected_layers: (S.analysis?.segments || []).map(s => ({ id: s.id, name: s.name, kind: s.kind, subtitle: s.subtitle, editableParams: s.editableParams })),
    tree: S.tree, metrics: S.metrics, checks: S.checks,
  };
  const url = URL.createObjectURL(new Blob([JSON.stringify(report,null,2)],{type:'application/json'}));
  const link = document.createElement('a'); link.href = url; link.download = (S.partId || 'part')+'.review.json'; link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000); notify('Review report downloaded');
};

const palette = $('#commandPalette');
const search = $('#commandSearch');
const results = $('#commandResults');
const mac = /Mac|iPhone|iPad/.test(navigator.platform);
const commands = [];
function addCommand(group, symbol, label, action, hint = '') {
  const button = typeof action === 'string' ? $(action) : null;
  commands.push({group, symbol, label, hint, button, run:button ? () => button.click() : action});
}
addCommand('Workspace', 'upload', 'Import file', '#file', '3D or 2D');
addCommand('Workspace', 'back', 'Main menu', '#mainMenu');
addCommand('Workspace', 'cube', 'Resume editing', '#menuResume');
addCommand('Samples', 'ring', 'Flanged ring', '#sample', 'STL');
addCommand('Samples', 'cylinder', 'Shaft collar', '#sampleFlange', 'STL');
addCommand('Samples', 'plane', 'Flange gasket', '#sample2D', 'SVG');
addCommand('Edit', 'undo', 'Undo edit', '#undoBtn', mac ? '⌘ Z' : 'Ctrl Z');
addCommand('Edit', 'reset', 'Redo edit', '#redoBtn', mac ? '⇧ ⌘ Z' : 'Ctrl Y');
addCommand('View', 'expand', 'Fit model to view', '#fit');
addCommand('View', 'cube', 'Toggle edges', '#edgesToggle');
addCommand('View', 'layers', 'Toggle X-ray', '#xrayToggle');
addCommand('View', 'wire', 'Toggle wireframe', '#wire');
addCommand('View', 'grid', 'Toggle grid', '#gridToggle');
addCommand('View', 'reset', 'Toggle auto rotate', () => { controls.autoRotate = !controls.autoRotate; });
for (const [v,label] of CAMERA_VIEWS) {
  addCommand('View', 'view', (v === 'iso' ? 'Isometric' : label) + ' view', () => setCameraView(v));
}
addCommand('Panels', 'panel', 'Toggle features and parts', '#toggleLeft');
addCommand('Panels', 'edit', 'Toggle edit bar', '#toggleChat');
addCommand('Panels', 'panel', 'Toggle inspector', '#toggleRight');
addCommand('Panels', 'code', 'View VBA code', () => {
  if (shell.classList.contains('hide-right')) $('#toggleRight').click();
  selectTab($('#code-tab'));
});
for (const [id,label] of [['Stl','STL'],['Obj','OBJ'],['Glb','GLB'],['Dxf','DXF'],['Svg','SVG'],['','VBA macro']]) {
  addCommand('Export', 'download', 'Export ' + label, '#dl' + id);
}
addCommand('Export', 'download', 'Download review JSON', '#reportDownload');
addCommand('Session', 'logout', 'Log out', '#logout');

let activeCommand = -1;
let matches = [];
function pointTo(index, scroll = true) {
  results.querySelector('[aria-selected=true]')?.setAttribute('aria-selected', 'false');
  activeCommand = index;
  const item = $('#option-' + index);
  if (!item) return search.removeAttribute('aria-activedescendant');
  item.setAttribute('aria-selected','true');
  search.setAttribute('aria-activedescendant',item.id);
  if (scroll) item.scrollIntoView({block:'nearest'});
}
function runCommand(index) {
  const command = matches[index];
  if (!command) return;
  palette.close();
  command.run();
}
function renderCommands() {
  const terms = search.value.toLowerCase().trim().split(/\s+/);
  matches = commands.filter(c => {
    if (welcomeVisible() && !['Workspace','Samples','Session'].includes(c.group)) return false;
    if (c.button?.disabled || (c.button !== $('#file') && c.button?.hidden)) return false;
    const words = [c.group,c.label,c.hint].join(' ').toLowerCase();
    return terms.every(term => words.includes(term));
  });
  results.innerHTML = matches.map((c,i) => {
    const heading = matches[i-1]?.group !== c.group ? `<h3 role="presentation">${c.group}</h3>` : '';
    return `${heading}<div id="option-${i}" class="command-result" role="option" aria-selected="false" data-command="${i}">
      ${icon(c.symbol)}<span>${c.label}</span><small>${c.hint}</small>${icon('enter')}</div>`;
  }).join('') || '<p class="empty">No matching commands</p>';
  results.scrollTop = 0;
  pointTo(matches.length ? 0 : -1);
}
results.onclick = event => {
  const item = event.target.closest('[data-command]');
  if (item) runCommand(Number(item.dataset.command));
};
results.addEventListener('pointermove', event => {
  if (event.pointerType !== 'mouse') return;
  const item = event.target.closest('[data-command]');
  if (item && Number(item.dataset.command) !== activeCommand) pointTo(Number(item.dataset.command), false);
});
function openCommands(){
  if (palette.open || $('#buildModal').classList.contains('open')) return;
  document.querySelectorAll(':popover-open').forEach(el => el.hidePopover());
  search.value = '';
  renderCommands();
  palette.showModal();
  search.focus();
}
$('#commands').onclick = openCommands;
$('#commands kbd').textContent = mac ? '⌘K' : 'Ctrl K';
$('#commands').title = `Commands (${mac ? '⌘K' : 'Ctrl+K'})`;
$('#undoBtn').title = `Undo (${mac ? '⌘Z' : 'Ctrl+Z'})`;
$('#redoBtn').title = `Redo (${mac ? '⇧⌘Z' : 'Ctrl+Y'})`;
$('#closeCommands').onclick = () => palette.close();
search.oninput = renderCommands;
search.addEventListener('keydown', event => {
  if (!matches.length || event.isComposing) return;
  if (event.key === 'Enter') {
    event.preventDefault();
    runCommand(activeCommand);
  } else if (event.key === 'ArrowUp' || event.key === 'ArrowDown') {
    event.preventDefault();
    pointTo((activeCommand + (event.key === 'ArrowDown' ? 1 : -1) + matches.length) % matches.length);
  }
});
palette.addEventListener('click',event => { if (event.target === palette) {const r=palette.getBoundingClientRect();if(event.clientX<r.left||event.clientX>r.right||event.clientY<r.top||event.clientY>r.bottom) palette.close();} });

document.addEventListener('keydown',event => {
  if (ui.inert || logoutDialog.open || document.querySelector(':popover-open')) return;
  const isPaletteKey = (event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 'k';
  if (palette.open && !isPaletteKey) return;
  if (welcomeVisible() && !isPaletteKey) {
    return;
  }
  if (event.key === 'Escape' && !backdrop.hidden && !palette.open) {
    backdrop.click();
    return;
  }
  if (isPaletteKey) {
    event.preventDefault(); palette.open ? palette.close() : openCommands();
  } else if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase()==='z' && !['INPUT','TEXTAREA'].includes(document.activeElement?.tagName)) {
    event.preventDefault(); event.shiftKey ? applyRedo() : applyUndo();
  } else if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase()==='y' && !['INPUT','TEXTAREA'].includes(document.activeElement?.tagName)) {
    event.preventDefault(); applyRedo();
  } else if (event.key === 'Escape' && S.selectedSegId && !palette.open) {
    selectSegment(null);
  } else if ((event.key === 'Delete' || event.key === 'Backspace') &&
             (S.selectedSegObj || getSeg(S.selectedSegId)) &&
             !palette.open && !$('#buildModal').classList.contains('open')) {
    const ae = document.activeElement;
    const isTyping = ae?.isContentEditable || ae?.matches('input, textarea, select');
    if (!isTyping) {
      event.preventDefault();
      handleChatSubmit('delete selected feature');
    }
  }
});

let codeSize = 14;
$('#codeSmaller').onclick = () => changeCodeSize(-1);
$('#codeLarger').onclick = () => changeCodeSize(1);
function changeCodeSize(delta){
  codeSize = Math.min(18,Math.max(10,codeSize+delta));
  $('#code').style.setProperty('--code-size',codeSize+'px'); $('#codeFontSize').textContent=String(codeSize);
}
$('#wrapCode').onclick = () => { const w=$('#code').classList.toggle('wrap-lines'); $('#wrapCode').setAttribute('aria-pressed',String(w)); };
$('#expandCode').onclick = () => setCodeExpanded(!shell.classList.contains('code-expanded'));

selectTab($('#features-tab'));
applyResponsivePanels(true);
if (layout.codeWidth) shell.style.setProperty('--code-width', layout.codeWidth + 'px');
changeCodeSize(0);
resize();
render();
checkInventor();
withLoading(restoreSession);
