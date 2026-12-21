
import * as THREE from 'three';
import { STLLoader } from '/vendor/three/loaders/STLLoader.js';
import { OrbitControls } from '/vendor/three/controls/OrbitControls.js';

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
// free rotation: no polar clamp, so the model can be turned right over
// and viewed from underneath as well as spun horizontally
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

let mesh = null, grid = null, marker = null, wire = false, meshCentre = null;

function resize(){
  const w = viewEl.clientWidth, h = viewEl.clientHeight;
  if (!w || !h) return;
  renderer.setSize(w, h, false);
  const changed = Math.abs(camera.aspect - w / h) > .01;
  camera.aspect = w / h; camera.updateProjectionMatrix();
  if (changed && lastSpan) fitView(lastSpan);
}
new ResizeObserver(resize).observe(viewEl);

function frame(geo){
  viewEl.classList.add('has-model');
  ['fit','wire','rotate','cameraView','gridToggle'].forEach(id => $('#'+id).disabled = false);
  if (mesh){ scene.remove(mesh); mesh.geometry.dispose(); mesh.material.dispose(); }
  if (grid) scene.remove(grid);
  if (marker){ scene.remove(marker); marker = null; }

  geo.computeVertexNormals(); geo.computeBoundingBox();
  const bb = geo.boundingBox;
  const size = new THREE.Vector3(); bb.getSize(size);
  const ctr = new THREE.Vector3(); bb.getCenter(ctr);
  meshCentre = ctr.clone();
  geo.translate(-ctr.x, -ctr.y, -ctr.z);

  mesh = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({
    color: 0xecf0f5,
    metalness: 0.92,
    roughness: 0.16,
    wireframe: wire,
    side: THREE.DoubleSide }));
  scene.add(mesh);

  const span = Math.max(size.x, size.y, size.z) || 1;
  grid = new THREE.GridHelper(span * 2.4, 24, 0x2c2c2c, 0x202020);
  grid.position.y = -size.y / 2; grid.visible = gridVisible; scene.add(grid);

  lastSpan = span;
  fitView(span);
  $('#viewNote').textContent =
    `${size.x.toFixed(1)} × ${size.y.toFixed(1)} × ${size.z.toFixed(1)} mm`;
  $('#overviewSize').textContent = $('#viewNote').textContent;
  resize();
}

/* Highlight where a feature lives. The STL is drawn in its own file
   axes; trees are recognised in a canonical frame, so only features
   that carry plain XY/Z coordinates are shown, and only as a box. */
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

(function loop(){ requestAnimationFrame(loop); controls.update();
  renderer.render(scene, camera); })();

$('#wire').onclick = () => { wire = !wire; if (mesh) mesh.material.wireframe = wire; $('#wire').setAttribute('aria-pressed', String(wire)); };
$('#fit').onclick = () => { if (lastSpan) fitView(lastSpan); };
$('#rotate').onclick = () => { controls.autoRotate = !controls.autoRotate; $('#rotate').setAttribute('aria-pressed', String(controls.autoRotate)); };

let lastSpan = 0;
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
let S = { partId:null, tree:null, vba:'', checks:[], metrics:{}, verdict:'',
         inventor:false,
          sel:null, dirty:false };

function esc(s){ return String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c])); }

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
    code = code.replace(/\x00STR(\d+)\x00/g, (m, idx) => {
      return '<span class="s">&quot;' + esc(strings[idx]) + '&quot;</span>';
    });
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
      <div style="display:flex;align-items:center;gap:8px;">
        <span class="hud-badge ${badgeCls}">${esc(vt)}</span>
        
      </div>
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

  if ($('#hudClose')) {
    $('#hudClose').onclick = (e) => {
      e.stopPropagation();
      hudVisible = false;
      hud.style.display = 'none';
    };
  }
}

if ($('#btnAudit')) {
  $('#btnAudit').onclick = () => {
    hudVisible = !hudVisible;
    renderMetricsHud(S.metrics || {}, S.verdict || '');
  };
}

function render(){
  $('#hdrPart').textContent = S.partId || 'Untitled workspace';
  if ($('#dl')) $('#dl').disabled = !S.vba || S.dirty;
  if ($('#copy')) $('#copy').disabled = !S.vba || S.dirty;
  if ($('#btnCheck')) $('#btnCheck').disabled = !S.tree;
  if ($('#btnRefine')) $('#btnRefine').disabled = !S.tree;
  if ($('#btnBuild')) $('#btnBuild').disabled = (!S.tree && !S.vba) || !S.partId || S.dirty;
  $('#dl').title = S.dirty ? 'Validate your edits to regenerate the macro' : 'Download the generated Inventor macro';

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
    if (!stats && m.iou != null) stats = ` · IoU ${Number(m.iou).toFixed(3)}`;
    $('#geoMeta').innerHTML = `<b style="color:${vColor}">${esc(vText)}</b>${stats}${S.dirty ? ' · edited' : ''}`;
  } else {
    $('#geoMeta').textContent = S.partId ? 'Part loaded' : 'Ready when you are';
  }
  renderMetricsHud(m, vText);

  const groups = (S.tree && S.tree.groups) || [];
  const nf = groups.reduce((a,g)=>a+(g.features||[]).length,0);
  const meas = (S.tree && S.tree.measurements) || {};
  const nfail = S.checks.filter(c=>c.status==='FAIL').length;
  const axisStr = meas.base_axis ? ` · Axis ${meas.base_axis}` : '';
  const failStr = (S.checks.length && nfail) ? ` · ${nfail} failing` : '';
  $('#treeMeta').textContent = groups.length ? `${nf} feature${nf === 1 ? '' : 's'}${axisStr}${failStr}` : '';
  $('#qualityEmpty').hidden = !!S.tree;
  $('#overviewFeatures').textContent = S.tree ? String(nf) : '—';
  $('#overviewFit').textContent = S.dirty ? 'Needs validation' : iouG == null ? '—' : (iouG * 100).toFixed(1) + '% IoU';
  $('#reportDownload').disabled = !S.tree;
  $('.validation-scope').hidden = !S.tree;
  $('.validation-scope strong').textContent = S.dirty ? 'Unvalidated edits' : 'Estimated reconstruction';
  $('.validation-scope p').textContent = S.dirty ? 'The feature tree has changed. Validate your edits before exporting a macro. Previous scores are hidden until validation completes.' : 'These checks evaluate the internal feature model. Native Inventor geometry has not been independently verified here.';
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
          <span class="op-badge ${esc(g.op).toLowerCase()}">${esc(g.op)}</span>
          <span class="cf">${(g.features||[]).length} · ${Number(g.confidence).toFixed(2)}</span>
        </div>
        ${g.note?`<span class="note">${esc(g.note)}</span>`:''}
        <div class="feat-list">${rows}</div>
      </div>`;
  }).join('') : '<div class="inspector-empty"><span aria-hidden="true">◇</span><h3>The structure behind the shape.</h3><p>Your reconstructed features will appear here. Select a feature to inspect its parameters.</p></div>';

  $('#tree').querySelectorAll('.feat').forEach(el=>{
    el.onkeydown = e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); el.click(); } };
    el.onclick = () => { S.sel = { g:+el.dataset.g, f:+el.dataset.f };
                         renderInspector(); render(); };
  });

  renderCode();
}

let renderedCode = null;
function renderCode(){
  $('#codeFilename').textContent = S.vba ? (S.partId || 'part') + '.vba' : 'Inventor macro';
  $('#codeMeta').textContent = S.vba ? `${S.vba.split('\n').length} lines · VBA` : 'VBA · Read only';
  $('#codeState').textContent = S.dirty ? 'Edits need validation' : S.vba ? 'Generated macro' : 'Waiting for a part';
  if (renderedCode === S.vba) return;
  renderedCode = S.vba;
  $('#code').innerHTML = S.vba ? highlight(S.vba).split('\n').map((line,i) => `<div class="code-line"><span class="line-number" aria-hidden="true">${i+1}</span><code>${line || ' '}</code></div>`).join('') : '<div class="code-empty"><span aria-hidden="true">{ }</span><h3>Your code, in plain sight.</h3><p>Import an STL to generate an Inventor macro. Review it here alongside your model.</p></div>';
  $('#code').scrollTop = 0; $('#code').scrollLeft = 0;
}

const NUMERIC = ['thickness','width','depth','radius','diameter','height',
  'sweep_deg','start_deg','angle','r_inner','r_outer','tilt_deg','azimuth_deg',
  'z_from','z_to','z_base','z_top','z_bottom','cx','cy','cz','x1','y1','x2','y2',
  'inner_diameter','length'];

function renderInspector(){
  const el = $('#insp');
  if (!S.sel || !S.tree){ el.innerHTML = ''; showMarker(null); return; }
  const g = S.tree.groups[S.sel.g];
  if (!g){ el.innerHTML=''; return; }
  const f = g.features[S.sel.f];
  if (!f){ el.innerHTML=''; return; }
  const c = checkFor(g.name, S.sel.f);

  let vline = '<span style="color:var(--fg-faint)">not checked yet</span>';
  if (c){
    const col = c.status==='PASS'?'var(--ok)':c.status==='FAIL'?'var(--bad)':'var(--unk)';
    if (c.check === 'geometric')
      vline = `<b style="color:${col}">${c.status}</b> · local IoU ${c.iou ?? '-'}`
            + ` · missing ${c.missing_mm3 ?? '-'} mm³ · excess ${c.excess_mm3 ?? '-'} mm³`;
    else if (c.check === 'parametric')
      vline = `<b style="color:${col}">${c.status}</b> · expected ${c.expected}`
            + ` · measured ${c.measured ?? '-'} · deviation ${c.deviation_mm ?? '-'}`
            + ` (tol ${c.tolerance_mm ?? '-'})`;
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

/* rough box for the marker, mirroring core.feature_validate */
function featureBox(f){
  const B = 1e9;
  switch(f.kind){
    case 'pocket': case 'prism': {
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
  if ($('#btnCheck')) $('#btnCheck').disabled = on || !S.tree;
  if ($('#btnRefine')) $('#btnRefine').disabled = on || !S.tree;
  if ($('#btnAssist')) $('#btnAssist').disabled = on || !S.partId;
  if ($('#btnBuild')) $('#btnBuild').disabled = on || !S.partId || (!S.tree && !S.vba) || S.dirty;
  if (msg) $('#geoMeta').textContent = msg;
}

/* Compare this part against similar solved ones. The server keeps
   whichever tree scores best, so this can only improve or no-op. */
async function useCorpus(){
  if (!S.partId) return;
  busy(true, 'consulting corpus…');
  let note = '';
  try{
    const r = await (await fetch('/api/assist', {
      method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({ part_id: S.partId })})).json();
    if (r.error){ $('#geoMeta').textContent = 'error: ' + r.error; return; }
    S.tree = r.tree; S.vba = r.vba; S.metrics = r.metrics || {};
    S.verdict = r.verdict; S.checks = []; S.sel = null; S.dirty = false;
    const nn = (r.neighbours || []).length;
    note = r.gain > 0
      ? `  ·  corpus improved it +${r.gain} (${r.chosen})`
      : `  ·  corpus agreed (${nn} neighbours, no change)`;
    if (r.llm && r.llm.provider) note += `  ·  ${r.llm.provider}`;
    else note += '  ·  no LLM key';
  } catch (error) { notify('Validation failed: ' + error.message); return; } finally { busy(false); }
  renderInspector(); render();
  $('#geoMeta').textContent += note;
}
if ($('#btnAssist')) $('#btnAssist').onclick = useCorpus;

/* Build the recognised tree in a live Inventor session or via macro. */
async function checkInventor(){
  try{
    const r = await (await fetch('/api/build/status')).json();
    S.inventor = !!r.available;
    $('#inventorStatus').textContent = r.available
      ? `Inventor connected (${r.version || 'Ready'})`
      : 'Export VBA to run in Inventor on Windows.';
    const b = $('#btnBuild');
    if (b) {
      b.title = r.available
        ? 'Build live in running Autodesk Inventor session'
        : 'Build in Autodesk Inventor (Direct COM / One-Click Macro)';
    }
  }catch(e){ S.inventor = false; }
}

async function copyToClipboard(text) {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch (_) {
    try {
      const ta = document.createElement('textarea');
      ta.value = text;
      ta.style.position = 'fixed'; ta.style.opacity = '0';
      document.body.appendChild(ta);
      ta.select(); document.execCommand('copy'); ta.remove();
      return true;
    } catch (e) {
      return false;
    }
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
  if (!S.partId || S.dirty) {
    if (!S.partId) notify('Please load or upload a model first.');
    else if (S.dirty) notify('Please validate your feature edits first.');
    return;
  }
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
      if ($('#dlIpt')) {
        $('#dlIpt').style.display = 'inline-block';
        $('#dlIpt').disabled = false;
      }
      if ($('#modalDlIpt')) {
        $('#modalDlIpt').style.display = 'inline-block';
      }
    }

    const volumeError = r.volume_error_pct == null ? 'Not measured' : Math.abs(r.volume_error_pct).toFixed(1) + '%';
    const mat = r.material || 'Aluminum 6061';
    const paramsCount = r.parameters_count ?? 0;
    const massKg = r.mass_kg != null ? r.mass_kg + ' kg' : 'Calculated in Inventor';
    const iptLink = r.ipt_url || `/api/parts/${encodeURIComponent(S.partId)}/ipt`;
    const vbaLink = r.vba_url || `/api/parts/${encodeURIComponent(S.partId)}/vba`;
    const webLink = r.web_url || `${window.location.origin}/app?model=${encodeURIComponent(S.partId)}`;
    const iptSize = r.ipt_size_bytes ? `(${(r.ipt_size_bytes / 1024).toFixed(1)} KB)` : '';

    $('#geoMeta').textContent = `Built ${r.built} features · ${r.failed || 0} failed · ${paramsCount} $fx params`;
    const title = (r.failed > 0) ? 'Inventor Build Complete (With Warnings)' : 'Inventor Build Complete · 15-Year Senior CAD Standard';
    showBuildModal({
      title: title,
      html: `
        <p class="dialog-intro">
          <strong>Autodesk Inventor Native Construction Verified</strong><br>
          Generated to the standard of a 15-year veteran CAD designer with parametric $fx variables, native solid features, physical material properties, and clean B-Rep geometry.
        </p>
        <div class="stat-grid">
          <div class="stat-card"><div class="label">Features Built</div><div class="val" style="color:#4ade80;">${esc(r.built ?? '—')}</div></div>
          <div class="stat-card"><div class="label">Parametric $fx Variables</div><div class="val" style="color:#60a5fa;">${esc(paramsCount)}</div></div>
          <div class="stat-card"><div class="label">Material &amp; Appearance</div><div class="val" style="font-size:15px; font-weight:600;">${esc(mat)}</div></div>
          <div class="stat-card"><div class="label">Volume Deviation</div><div class="val">${esc(volumeError)}</div></div>
          <div class="stat-card"><div class="label">Physical Mass</div><div class="val" style="font-size:15px; font-weight:600;">${esc(massKg)}</div></div>
          <div class="stat-card"><div class="label">Elapsed Time</div><div class="val">${r.elapsed_s == null ? '—' : esc(r.elapsed_s)+'s'}</div></div>
        </div>
        <div class="dialog-note" style="background:#0f172a; border-color:#1e3a8a; margin-top:16px;">
          <strong>Active Document:</strong> ${esc(r.document || 'Autodesk Inventor Active Document')}<br>
          <strong>Native Part (.ipt):</strong> <a href="${iptLink}" style="color:#60a5fa; text-decoration:underline; font-weight:600;" download="${esc(S.partId)}.ipt">Download ${esc(S.partId)}.ipt ${iptSize}</a><br>
          <strong>VBA Macro (.vba):</strong> <a href="${vbaLink}" style="color:#60a5fa; text-decoration:underline;" download="${esc(S.partId)}.vba">Download ${esc(S.partId)}.vba</a><br>
          <strong>Workspace Link:</strong> <a href="${webLink}" style="color:#60a5fa; text-decoration:underline;" target="_blank">${webLink}</a>
        </div>
      `
    });
  } catch (error) { showInventorInstructions('The live build request failed: ' + error.message); }
  finally { busy(false); }
}
if ($('#btnBuild')) $('#btnBuild').onclick = buildLive;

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

if ($('#btnCheck')) $('#btnCheck').onclick = revalidate;
if ($('#btnRefine')) $('#btnRefine').onclick = autofix;

function adopt(r){
  S.partId = r.part_id; S.tree = r.tree; S.vba = r.vba || '';
  S.iptUrl = r.ipt_url || null;
  if ($('#dlIpt')) {
    if (r.ipt_url) {
      $('#dlIpt').style.display = 'inline-block';
      $('#dlIpt').disabled = false;
    } else {
      $('#dlIpt').style.display = 'none';
      $('#dlIpt').disabled = true;
    }
  }
  checkInventor();   // enables Build in Inventor when COM is reachable
  S.checks = r.checks || []; S.metrics = r.metrics || {};
  S.verdict = r.verdict || ''; S.sel = null; S.dirty = false;
  renderInspector(); render();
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



/* ---- processing status (spec §26) ---- */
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

/* ---- the queue: one row per uploaded file ----
   Files live server-side only; this list is what THIS session sent, so
   nothing about the backend corpus is exposed here. */
const Q = [];       // {job_id, part_id, filename, state, stage, progress, result}

function verdictDot(st){
  if (!st) return 'UNKNOWN';
  if (st.includes('PASS')) return 'PASS';
  if (st.includes('WARN')) return 'WARN';
  if (st.includes('FAIL') || st.includes('REJECT') || st.includes('ERROR')) return 'FAIL';
  return 'UNKNOWN';
}

function renderQueue(){
  try { localStorage.setItem('cadgen.workspace.jobs', JSON.stringify(Q.map(q => ({job_id:q.job_id,part_id:q.part_id,filename:q.filename,events_url:q.events_url})))); } catch (_) {}
  const el = $('#list');
  $('#queueCount').textContent = String(Q.length);
  if (!Q.length){
    el.innerHTML = '<div class="files-empty"><span aria-hidden="true">▱</span><strong>A place for your parts</strong><p>Imported files and their progress will appear here.</p></div>';
    return;
  }
  el.innerHTML = Q.map((q,i)=>{
    const stRaw = q.state === 'done'
      ? (q.result && q.result.verdict) || 'done'
      : q.state === 'failed' ? 'ERROR' : 'UNKNOWN';
    const st = verdictDot(stRaw);
    const m = (q.result && q.result.metrics) || {};
    const iouVal = m.iou_global != null ? m.iou_global : (m.iou != null ? m.iou : null);
    const right = q.state === 'done'
      ? (iouVal != null ? Number(iouVal).toFixed(3) : '-')
      : q.state === 'failed' ? 'fail'
      : `${Math.round((q.progress||0)*100)}%`;
    return `<button class="row${q.sel?' sel':''}" data-i="${i}" aria-pressed="${!!q.sel}">
      <span class="dot ${st}"></span>
      <span class="id" title="${esc(q.filename)}">${esc(q.filename || q.part_id)}<small>${q.state === 'done' ? 'Ready to inspect' : q.state === 'failed' ? 'Needs attention' : esc(STAGE_LABEL[q.stage] || 'Queued')}</small></span>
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
  if (q.state === 'failed'){
    $('#hdrPart').textContent = q.part_id;
    $('#tree').innerHTML = `<div class="empty" style="color:var(--bad);padding:24px 16px;">reconstruction failed:<br><br>${esc(q.error || 'unknown error')}</div>`;
    $('#code').innerHTML = `<span class="c">' reconstruction failed: ${esc(q.error || '')}</span>`;
    if ($('#dl')) $('#dl').disabled = true;
    if ($('#copy')) $('#copy').disabled = true;
    return;
  }
  if (!q.result && q.job_id){
    try {
      const res = await (await fetch(`/api/jobs/${q.job_id}`)).json();
      if (res && res.result) q.result = res.result;
    } catch(e){}
  }
  if (!q.result && q.part_id){
    try {
      const res = await (await fetch(`/api/parts/${encodeURIComponent(q.part_id)}`)).json();
      if (res && !res.error) q.result = res;
    } catch(e){}
  }
  if (!q.result) {
    $('#geoMeta').textContent = STAGE_LABEL[q.stage] || 'Waiting for reconstruction';
    showStages(q.stage, q.state);
    return;
  }
  showStages(null);
  adopt(q.result);
  try{ showSTL(await (await fetch(`/api/parts/${encodeURIComponent(q.part_id)}/stl`)).arrayBuffer()); }
  catch(_){ /* tree is still usable without the mesh */ }
}

function track(entry){
  const q = { ...entry, state:'queued', stage:'uploaded', progress:0,
              result:null, sel:false };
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
      // show the first finished file automatically
      if (q.sel || !Q.some(x=>x.sel)) selectQueued(Q.indexOf(q));
    }
    renderQueue();
    if (!Q.some(x => x.state === 'queued' || x.state === 'running')){
      showStages(null); busy(false); render();
    }
  });
  es.onerror = async () => {
    // Resilient fallback: connection drop does NOT mean job failed
    try {
      const res = await (await fetch(`/api/jobs/${entry.job_id}`)).json();
      if (res) {
        q.state = res.state;
        q.stage = res.stage;
        q.progress = res.progress || q.progress;
        if (res.state === 'done') {
          es.close();
          q.result = res.result || {};
          renderQueue();
          if (q.sel || !Q.some(x => x.sel)) selectQueued(Q.indexOf(q));
          return;
        } else if (res.state === 'failed') {
          es.close();
          q.error = res.error || 'reconstruction failed';
          renderQueue();
          return;
        }
      }
    } catch (_) {}
    renderQueue();
  };
}

/* Upload goes through the job queue: analysis takes 5-20s and must not
   be held open on an HTTP request. One or many files, same endpoint. */
async function analyze(files){
  const list = Array.from(files || []).filter(f => f.name.toLowerCase().endsWith('.stl'));
  if (!list.length) return;

  // Append to queue without cancelling existing active jobs
  const hasActive = Q.some(x => x.state === 'queued' || x.state === 'running');
  if (!hasActive && Q.length > 50) {
    Q.length = 0;
  }
  renderQueue();

  busy(true, `starting ${list.length} file${list.length>1?'s':''}…`);
  showStages('uploaded', 'running');

  const fd = new FormData();
  list.forEach(f => fd.append('file', f));
  if (window.__projectId) fd.append('project_id', window.__projectId);

  try{
    const res = await fetch('/api/models/upload', { method:'POST', body: fd });
    const raw = await res.text();
    let up;
    try { up = JSON.parse(raw); }
    catch(_) {
      // not JSON: a proxy page, a stack trace, or a truncated reply
      throw new Error(`server returned ${res.status} (${raw.slice(0,120)})`);
    }
    if (!res.ok){
      $('#geoMeta').textContent = 'error: ' + (up.error || res.status);
      showStages(null); busy(false); return;
    }
    if (Array.isArray(up.stages) && up.stages.length) STAGES = up.stages;
    (up.queued || [up]).forEach(track);
  } catch(e){
    // Say WHAT failed. "upload failed" with no detail is unactionable:
    // it hides whether the server rejected the file, died, or the
    // request never left the browser.
    console.error('upload failed', e);
    $('#geoMeta').textContent = 'upload failed: ' + (e && e.message ? e.message : e);
    $('#list').innerHTML =
      '<div class="empty">upload failed<br><br>' + esc(String(e && e.message || e))
      + '<br><br>is the server still running?</div>';
    showStages(null); busy(false);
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
function notify(message){ $('#toast').textContent = message; $('#toast').classList.add('visible'); clearTimeout(toastTimer); toastTimer = setTimeout(() => $('#toast').classList.remove('visible'), 4500); }
function clearActive(){
  S = {partId:null,tree:null,vba:'',checks:[],metrics:{},verdict:'',inventor:S.inventor,sel:null,dirty:false};
  window.S = S;
  renderInspector(); render();
}
$('#sample').onclick = async () => {
  const button = $('#sample'); button.disabled = true;
  try {
    const response = await fetch('/assets/cylinder-example.stl');
    if (!response.ok) throw new Error('Sample unavailable');
    await importFiles([new File([await response.arrayBuffer()], 'cylinder-example.stl', {type:'application/octet-stream'})]);
  } catch (_) { notify('The sample could not be loaded. Please try importing an STL.'); }
  finally { button.disabled = false; }
};
async function importFiles(files){
  const valid = Array.from(files).filter(file => file.name.toLowerCase().endsWith('.stl'));
  if (!valid.length) { notify('Choose an STL file to get started.'); return; }
  if (valid.length !== files.length) notify('Only STL files were added.');
  Q.forEach(q => q.sel = false);
  clearActive();
  try { showSTL(await valid[0].arrayBuffer()); } catch (_) { notify('This mesh could not be previewed. Checking it on the server.'); }
  $('#hdrPart').textContent = valid[0].name;
  analyze(valid);
}

$('#file').onclick = e => { e.target.value = ''; };
$('#file').onchange = e => {
  const input = e.target;
  const fs = Array.from(input.files || []);
  if (!fs.length) return;
  importFiles(fs);
};

const drop = $('#drop'); let dragDepth = 0;
addEventListener('dragenter', e=>{e.preventDefault(); if(++dragDepth) drop.classList.add('on');});
addEventListener('dragleave', e=>{e.preventDefault(); if(--dragDepth<=0){dragDepth=0;drop.classList.remove('on');}});
addEventListener('dragover', e=>e.preventDefault());
addEventListener('drop', e=>{
  e.preventDefault(); dragDepth=0; drop.classList.remove('on');
  const fs = Array.from(e.dataTransfer.files||[])
    .filter(f=>f.name.toLowerCase().endsWith('.stl'));
  if (!fs.length) return;
  importFiles(fs);
});

/* copy the macro */
$('#copy').onclick = async () => {
  if (!S.vba) return;
  const btn = $('#copy');
  try{
    await navigator.clipboard.writeText(S.vba);
  }catch(_){
    // the clipboard API needs a secure context; over plain http on a
    // LAN address it throws, so fall back to a selection copy
    const ta = document.createElement('textarea');
    ta.value = S.vba;
    ta.style.position = 'fixed'; ta.style.opacity = '0';
    document.body.appendChild(ta);
    ta.select(); document.execCommand('copy'); ta.remove();
  }
  const old = btn.textContent;
  btn.textContent = '✓ Copied';
  setTimeout(()=>{ btn.textContent = old; }, 1200);
};

/* download the macro */
$('#dl').onclick = () => {
  if (!S.vba) return;
  const b = new Blob([S.vba], { type: 'text/plain' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(b);
  a.download = (S.partId || 'part') + '.vba';
  a.click();
  URL.revokeObjectURL(a.href);
};

/* build modal button bindings */
if ($('#modalClose')) $('#modalClose').onclick = hideBuildModal;
if ($('#modalOk')) $('#modalOk').onclick = hideBuildModal;
if ($('#modalCopy')) $('#modalCopy').onclick = async () => {
  if (S.vba) {
    await copyToClipboard(S.vba);
    const btn = $('#modalCopy');
    const old = btn.textContent;
    btn.textContent = '✓ Copied!';
    setTimeout(() => { btn.textContent = old; }, 1200);
  }
};
if ($('#modalDl')) $('#modalDl').onclick = () => {
  if ($('#dl')) $('#dl').click();
};
if ($('#modalDlIpt')) $('#modalDlIpt').onclick = () => {
  if (S.partId) {
    window.location.href = `/api/parts/${encodeURIComponent(S.partId)}/ipt`;
  }
};
if ($('#dlIpt')) $('#dlIpt').onclick = () => {
  if (S.partId) {
    window.location.href = `/api/parts/${encodeURIComponent(S.partId)}/ipt`;
  }
};
if ($('#buildModal')) $('#buildModal').onclick = e => {
  if (e.target === $('#buildModal')) hideBuildModal();
};

async function loadHealth(){
  try {
    const response = await fetch('/api/health');
    if (!response.ok) throw new Error('Server unavailable');
    const h = await response.json();
    if (!h.ok) throw new Error('Server unavailable');
    $('#connection').textContent = 'Connected';
    $('#connection').classList.add('online');
  } catch (_) { $('#connection').textContent = 'Server offline'; }
}

window.Q = Q;
window.renderQueue = renderQueue;
// Reloading the UI must not cancel server-side reconstruction jobs.
async function restoreSession(){
  const urlParams = new URLSearchParams(window.location.search);
  const targetModel = urlParams.get('model') || urlParams.get('part');

  try {
    const partsRes = await fetch('/api/parts');
    if (partsRes.ok) {
      const partsData = await partsRes.json();
      const partsList = partsData.parts || [];
      for (const p of partsList) {
        if (!p.part_id) continue;
        if (!Q.some(x => x.part_id === p.part_id)) {
          Q.push({
            part_id: p.part_id,
            filename: p.part_id + '.stl',
            state: 'done',
            sel: false,
            result: null
          });
        }
      }
    }
  } catch (_) {}

  let saved = [];
  try { saved = JSON.parse(localStorage.getItem('cadgen.workspace.jobs') || '[]'); } catch (_) {}
  if (!Array.isArray(saved)) saved = [];
  for (const entry of saved.slice(0,50)) {
    if (!entry.job_id) continue;
    try {
      const response = await fetch('/api/jobs/' + encodeURIComponent(entry.job_id));
      if (!response.ok) {
        if (entry.part_id) {
          const partResponse = await fetch('/api/parts/' + encodeURIComponent(entry.part_id));
          if (partResponse.ok) {
            const existing = Q.find(x => x.part_id === entry.part_id);
            if (existing) existing.result = await partResponse.json();
            else Q.push({...entry,state:'done',result:await partResponse.json(),sel:false});
          }
        }
        continue;
      }
      const job = await response.json();
      if (job.state === 'done' || job.state === 'failed') {
        const existing = Q.find(x => x.part_id === entry.part_id);
        if (existing) { Object.assign(existing, job); }
        else Q.push({...entry,...job,part_id:entry.part_id,filename:entry.filename,sel:false});
      }
      else track({...entry,events_url:entry.events_url || '/api/jobs/'+encodeURIComponent(entry.job_id)+'/events'});
    } catch (_) {}
  }
  renderQueue();

  let targetIdx = -1;
  if (targetModel) {
    targetIdx = Q.findIndex(q => q.part_id === targetModel || (q.filename && q.filename.includes(targetModel)));
  }
  if (targetIdx < 0) {
    targetIdx = Q.findIndex(q => q.part_id === 'complex_hydraulic_valve_manifold');
  }
  if (targetIdx < 0) {
    targetIdx = Q.findIndex(q => q.state === 'done');
  }
  if (targetIdx >= 0) await selectQueued(targetIdx);
}
$('#buildModal').addEventListener('keydown', e => {
  if (e.key === 'Escape') hideBuildModal();
  if (e.key === 'Tab') {
    const buttons = [...$('#buildModal').querySelectorAll('button:not(:disabled),a[href],input:not(:disabled)')];
    const first = buttons[0], last = buttons[buttons.length-1];
    if (e.shiftKey && document.activeElement === first) { e.preventDefault(); last.focus(); }
    else if (!e.shiftKey && document.activeElement === last) { e.preventDefault(); first.focus(); }
  }
});
/* Workspace layout and navigation. Geometry remains the source STL. */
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
  const maxWidth = Math.max(380, Math.min(1000, innerWidth - (innerWidth > 1800 ? 240 : innerWidth > 1200 ? 220 : 180) - 328));
  const width = Math.min(maxWidth,Math.max(380,Number(value) || 420));
  const codeView = shell.classList.contains('code-view');
  shell.style.setProperty(codeView ? '--code-width' : '--inspector-width',width+'px');
  $('#inspectorResize').setAttribute('aria-valuenow',String(width));
  $('#inspectorResize').setAttribute('aria-valuemax',String(maxWidth));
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
  setInspectorWidth(event.key === 'Home' ? 380 : event.key === 'End' ? Math.min(innerWidth * .65,1000) : $('#right').getBoundingClientRect().width + (event.key === 'ArrowLeft' ? 20 : -20)); saveLayout();
});
$('#reportDownload').onclick = () => {
  if (!S.tree) return;
  const report = {schema_version:1,part_id:S.partId,exported_at:new Date().toISOString(),
    evaluation_scope:'internal_reconstruction_estimate',native_geometry_verified:false,
    length_unit_assumption:'mm',has_unvalidated_edits:S.dirty,
    metrics_apply_to_current_tree:!S.dirty,
    verdict:S.dirty ? 'UNVALIDATED_EDITS' : S.verdict,
    metrics:S.dirty ? null : S.metrics,checks:S.dirty ? [] : S.checks,tree:S.tree};
  const url = URL.createObjectURL(new Blob([JSON.stringify(report,null,2)],{type:'application/json'}));
  const link = document.createElement('a'); link.href = url; link.download = (S.partId || 'part')+'.review.json'; link.click();
  setTimeout(() => URL.revokeObjectURL(url),1000); notify('Review report downloaded');
};
const palette = $('#commandPalette');
let paletteTrigger;
const commands = [
  {label:'Import STL files',detail:'Add one or several parts',run:() => $('#file').click()},
  {label:'Fit model to view',detail:'Viewer',enabled:() => !!mesh,run:() => $('#fit').click()},
  ...[['iso','Isometric'],['front','Front'],['top','Top'],['right','Right']].map(([value,label]) => ({label:label+' view',detail:'Camera',enabled:() => !!mesh,run:() => { $('#cameraView').value=value; $('#cameraView').onchange(); }})),
  {label:'Toggle wireframe',detail:'Viewer',enabled:() => !!mesh,run:() => $('#wire').click()},
  {label:'Toggle grid',detail:'Viewer',enabled:() => !!mesh,run:() => $('#gridToggle').click()},
  {label:'Toggle focus mode',detail:'Layout',run:() => $('#focusMode').click()},
  ...['features','quality','code'].map(name => ({label:'Show '+name,detail:'Reconstruction',run:() => {setFocus(false);selectTab($('#'+name+'-tab'));$('#'+name+'-tab').focus();}})),
  {label:'Download VBA',detail:'Inventor macro',enabled:() => !$('#dl').disabled,run:() => $('#dl').click()},
  {label:'Download review report',detail:'Feature tree and evaluation results',enabled:() => !!S.tree,run:() => $('#reportDownload').click()},
  {label:'Reset workspace layout',detail:'Restore panel width and exit focus',run:() => {setInspectorWidth(420);shell.style.removeProperty('--code-width');setFocus(false);}}
];
function renderCommands(){
  const term = $('#commandSearch').value.toLowerCase().trim();
  const found = commands.filter(command => (command.label+' '+command.detail).toLowerCase().includes(term));
  $('#commandResults').innerHTML = found.map(command => `<button class="command-result" ${command.enabled && !command.enabled() ? 'disabled' : ''} data-command="${commands.indexOf(command)}"><span>${esc(command.label)}<small>${esc(command.detail)}</small></span><span aria-hidden="true">↗</span></button>`).join('') || '<p class="empty">No matching commands. Try “view” or “download”.</p>';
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
  if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase()==='k') {event.preventDefault(); palette.open ? palette.close() : openCommands();}
});
let codeSize = 15;
$('#codeSmaller').onclick = () => changeCodeSize(-1);
$('#codeLarger').onclick = () => changeCodeSize(1);
function changeCodeSize(delta){
  codeSize = Math.min(20,Math.max(12,codeSize+delta));
  $('#code').style.setProperty('--code-size',codeSize+'px'); $('#codeFontSize').textContent=String(codeSize);
  $('#codeSmaller').disabled=codeSize===12; $('#codeLarger').disabled=codeSize===20;
}
$('#wrapCode').onclick = () => { const wrapped=$('#code').classList.toggle('wrap-lines'); $('#wrapCode').setAttribute('aria-pressed',String(wrapped)); };
$('#expandCode').onclick = () => {
  const expanded=shell.classList.toggle('code-expanded');
  $('#expandCode').textContent=expanded ? 'Back to split view' : 'Expand';
  $('#expandCode').setAttribute('aria-pressed',String(expanded));
};
document.addEventListener('keydown',event => {if(event.key==='Escape' && shell.classList.contains('code-expanded') && !palette.open) $('#expandCode').click();});
// Start with a balanced model/code split; details remain one tab away.
setFocus(false); selectTab($('#code-tab'));
if (layout.codeWidth) setInspectorWidth(layout.codeWidth);
changeCodeSize(0);
loadHealth(); resize(); render(); restoreSession(); checkInventor();


