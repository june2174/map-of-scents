{
// ---------- helpers ----------
const $ = s => document.querySelector(s);
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const uid = () => Date.now().toString(36) + Math.random().toString(36).slice(2, 7);
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
const tagOf = b => { const s = String(b); return (s.includes('.') ? s : s + '.0').replace('.', '_'); };
const fmtB = b => Number(b).toString();
const cap = w => String(w).replace(/\b\w/g, c => c.toUpperCase());
const safeUrl = u => /^https:\/\//.test(String(u || '')) ? String(u) : '';
const RANK = [1, .85, .7, .6, .5, .4];
const EMPTY_D = 0.08;
const TJS = 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1';
const CLIP_ID = 'Xenova/clip-vit-base-patch32';
// local translator models (both from Hugging Face, converted for the browser)
const LOCAL_MODELS = {
  clip: {id: 'Xenova/clip-vit-base-patch32', label: 'Local CLIP', text: 'CLIPTextModelWithProjection', vision: 'CLIPVisionModelWithProjection', pad: true, tOut: 'text_embeds', iOut: 'image_embeds'},
  siglip: {id: 'Xenova/siglip-base-patch16-224', label: 'Local SigLIP', text: 'SiglipTextModel', vision: 'SiglipVisionModel', pad: 'max_length', tOut: 'pooler_output', iOut: 'pooler_output'}
};

const ACC_COL = {citrus:'#e3a81c',fresh:'#4fa8c2',aquatic:'#2f7fb0',green:'#5f9a3c',aromatic:'#7c9a5e',floral:'#d46a93',powdery:'#b993bd',musky:'#a89a8a',sweet:'#de8a4e',gourmand:'#a65f33',woody:'#8a6a45',earthy:'#6b5a3e',spicy:'#c9503a',leathery:'#5b3f35',smoky:'#666b6a',fruity:'#e0715a',resinous:'#a5753a',oriental:'#a5523a',animal:'#7a5c4a',creamy:'#cdb48a',synthetic:'#8e8fb5',chypre:'#6c7a3e','fougère':'#5c8a6e',fougere:'#5c8a6e'};
const MUTE_CACHE = {};
function muteHex(hex) { // wash a colour out: mix with warm grey
  const n = parseInt(hex.slice(1), 16), r = n >> 16, g = (n >> 8) & 255, b = n & 255, m = [184, 178, 162], k = 0.5;
  return `rgb(${Math.round(r * (1 - k) + m[0] * k)},${Math.round(g * (1 - k) + m[1] * k)},${Math.round(b * (1 - k) + m[2] * k)})`;
}
const accCol = a => { if (MUTE_CACHE[a]) return MUTE_CACHE[a]; let c; if (ACC_COL[a]) c = muteHex(ACC_COL[a]); else { let h = 0; for (const ch of String(a)) h = (h * 31 + ch.charCodeAt(0)) % 360; c = `hsl(${h} 18% 62%)`; } return MUTE_CACHE[a] = c; };
// how the local CLIP translator "hears" each accord, and what photo to look for
const ACC_DESC = {floral:'blooming flowers, roses and jasmine',spicy:'warm spices, pepper and cinnamon',sweet:'sweet sugar and vanilla',woody:'dry wood, cedar and sandalwood',fresh:'fresh clean air and morning dew',fruity:'ripe juicy fruit',citrus:'lemon, orange and bergamot peel',green:'green leaves and cut grass',powdery:'soft powder, iris and cosmetics',synthetic:'cool metallic synthetic air',oriental:'warm amber, incense and spice',creamy:'creamy milk and soft cream',gourmand:'caramel, chocolate and dessert',resinous:'amber resin and balsam',aquatic:'the sea, waves and wet salt air',smoky:'smoke, campfire and incense',leathery:'old leather',animal:'warm skin and animal musk',earthy:'wet earth, soil and moss',chypre:'oakmoss, bergamot and forest floor','fougère':'lavender, fern and a barbershop'};
const ACC_SCENE = {floral:'flower garden',spicy:'spice market',sweet:'vanilla dessert',woody:'cedar forest',fresh:'morning dew',fruity:'fruit orchard',citrus:'lemon sunlight',green:'green leaves',powdery:'soft pastel fabric',synthetic:'abstract metallic light',oriental:'amber candlelight',creamy:'cream texture',gourmand:'caramel dessert',resinous:'amber resin',aquatic:'ocean waves',smoky:'incense smoke',leathery:'leather texture',animal:'warm fur',earthy:'mossy forest floor',chypre:'oakmoss forest','fougère':'lavender field'};

// ---------- state ----------
const S = {
  P: [], N: 0, betas: [], beta: 1, maps: {}, decs: {}, XY: null, dec: null, meta: null,
  vocab: [], acc: [], accIdx: {}, axes: null, PF: null,
  inputs: [], corrs: [], votes: [], scents: [], versions: [],
  v1: null, cur: null, anim: null,
  layers: {perf: true, input: true, pref: false, scent: true, evo: false},
  view: {k: 1, tx: 0, ty: 0}, sel: null, photo: null,
  db: null, cfg: {}, ART: false, mock: false,
  eng: null   // the translator: {name, ready, translate(text, blob), nameScent(ctx), nameAxes(axes)}
};

// ---------- data ----------
async function getJSON(p) { const r = await fetch(p); if (!r.ok) throw new Error(p + ' ' + r.status); return r.json(); }
async function loadBeta(b) {
  const t = tagOf(b);
  if (!S.maps[t]) { const [m, d] = await Promise.all([getJSON(`data/map_beta${t}.json`), getJSON(`data/decoder_beta${t}.json`)]); S.maps[t] = m; S.decs[t] = d; }
  return t;
}
async function init() {
  let man = {betas: [0.25, 0.5, 1.0, 2.0, 4.0], main_beta: 1.0};
  try { man = await getJSON('data/manifest.json'); } catch (e) {}
  S.betas = man.betas; S.beta = man.main_beta;
  $('#loading').textContent = 'Laying out the specimens…';
  const [P, voc, acc, axes] = await Promise.all([getJSON('data/perfumes.json'), getJSON('data/vocab.json'), getJSON('data/accords.json'), getJSON('data/axes.json')]);
  S.P = P; S.N = P.length; S.vocab = voc.notes; S.acc = acc.accords; S.axes = axes;
  S.acc.forEach((a, i) => S.accIdx[a] = i);
  S.PF = P.map(p => accFeats(p.accords));
  const t = await loadBeta(S.beta);
  S.XY = S.maps[t].xy.map(v => v.slice()); S.dec = S.decs[t]; S.meta = S.maps[t].meta; S.mock = !!S.meta.mock;
  S.v1 = trainRidge([], {alpha: 1, wc: 0}); S.v1.n = 1; S.cur = S.v1;
  $('#loading').remove();
  buildLayers(); buildControls(); resize(); showGuide(); renderStatus();
  connect();
}

// ---------- accord features ----------
function accFeats(list) { const f = new Float64Array(S.acc.length); (list || []).forEach((a, r) => { const i = S.accIdx[a]; if (i !== undefined && r < RANK.length) f[i] = Math.max(f[i], RANK[r]); }); return f; }
function scoreFeats(scores) { const f = new Float64Array(S.acc.length); for (const [a, v] of Object.entries(scores || {})) { const i = S.accIdx[a]; if (i !== undefined) f[i] = clamp(+v || 0, 0, 1); } return f; }

// ---------- model ②: weighted ridge regression ----------
function solve(M, R) {
  const n = M.length, A = M.map((r, i) => [...r, ...R[i]]), m = R[0].length;
  for (let c = 0; c < n; c++) {
    let p = c; for (let r = c + 1; r < n; r++) if (Math.abs(A[r][c]) > Math.abs(A[p][c])) p = r;
    [A[c], A[p]] = [A[p], A[c]];
    const d = A[c][c] || 1e-12;
    for (let r = 0; r < n; r++) if (r !== c) { const f = A[r][c] / d; if (f) for (let k = c; k < n + m; k++) A[r][k] -= f * A[c][k]; }
  }
  return A.map((r, i) => r.slice(n).map(v => v / (A[i][i] || 1e-12)));
}
function trainRidge(corrs, {alpha, wc}) {
  const d = S.acc.length + 1, M = Array.from({length: d}, () => new Float64Array(d)), R = Array.from({length: d}, () => [0, 0]);
  const add = (f, y, w) => { const x = [...f, 1];
    for (let i = 0; i < d; i++) { if (!x[i]) continue; const wi = w * x[i]; R[i][0] += wi * y[0]; R[i][1] += wi * y[1]; for (let j = 0; j < d; j++) if (x[j]) M[i][j] += wi * x[j]; } };
  for (let i = 0; i < S.N; i++) if (i % 5) add(S.PF[i], S.XY[i], 1);
  for (const c of corrs) add(c.feats, [c.x, c.y], wc);
  for (let i = 0; i < d - 1; i++) M[i][i] += alpha * 10;
  const W = solve(M.map(r => Array.from(r)), R), m = {W, alpha, wc, nCorr: corrs.length, t: Date.now()};
  let e = 0, k = 0; for (let i = 0; i < S.N; i += 5) { e += dist(predict(m, S.PF[i]), S.XY[i]); k++; }
  m.testErr = e / k;
  m.corrErr = corrs.length ? corrs.reduce((s, c) => s + dist(predict(m, c.feats), [c.x, c.y]), 0) / corrs.length : null;
  return m;
}
function predict(m, f) { let x = m.W[f.length][0], y = m.W[f.length][1]; for (let i = 0; i < f.length; i++) if (f[i]) { x += f[i] * m.W[i][0]; y += f[i] * m.W[i][1]; } return [clamp(x, -1.2, 1.2), clamp(y, -1.2, 1.2)]; }

// ---------- model ①: decoder ----------
function decode(pt) {
  const mt = S.dec.meta; let h = [pt[0] * mt.scale[0] + mt.center[0], pt[1] * mt.scale[1] + mt.center[1]];
  const L = S.dec.layers;
  L.forEach((l, li) => { const o = new Float64Array(l.b.length); for (let i = 0; i < l.b.length; i++) { let s = l.b[i]; const w = l.W[i]; for (let j = 0; j < h.length; j++) s += w[j] * h[j]; o[i] = li < L.length - 1 ? Math.max(0, s) : 1 / (1 + Math.exp(-s)); } h = o; });
  return Array.from(h).map((p, i) => [S.vocab[i], p]).sort((a, b) => b[1] - a[1]);
}
function nearest(pt, k = 5) { const r = []; for (let i = 0; i < S.N; i++) r.push([i, dist(pt, S.XY[i])]); r.sort((a, b) => a[1] - b[1]); return r.slice(0, k); }

// ---------- model ③: preference landscape ----------
const G = 48;
function prefGrid() {
  const hl = +$('#kh').value, sg = +$('#ks').value, n = S.votes.length, g = new Float64Array(G * G);
  S.votes.forEach((v, idx) => { const w = v.v * Math.pow(0.5, (n - 1 - idx) / hl);
    for (let gy = 0; gy < G; gy++) for (let gx = 0; gx < G; gx++) { const x = -1.2 + 2.4 * (gx + .5) / G, y = 1.2 - 2.4 * (gy + .5) / G; g[gy * G + gx] += w * Math.exp(-((x - v.x) ** 2 + (y - v.y) ** 2) / (2 * sg * sg)); } });
  let mx = 0; for (const v of g) mx = Math.max(mx, Math.abs(v)); return {g, mx};
}

// ---------- drawing ----------
const cv = $('#cv'), ctx = cv.getContext('2d'), ov = $('#ov'), box = $('#mapbox');
let W = 0, H = 0, DPR = 1;
const base = () => Math.min(W, H) / 2.6;
const toS = p => [W / 2 + p[0] * base() * S.view.k + S.view.tx, H / 2 - p[1] * base() * S.view.k + S.view.ty];
const toM = (sx, sy) => [(sx - W / 2 - S.view.tx) / (base() * S.view.k), -(sy - H / 2 - S.view.ty) / (base() * S.view.k)];
function resize() { const r = box.getBoundingClientRect(); W = r.width; H = r.height; DPR = window.devicePixelRatio || 1; cv.width = W * DPR; cv.height = H * DPR; draw(); }
const ro = new ResizeObserver(resize); ro.observe(box);
function draw() {
  if (!S.XY) return;
  ctx.setTransform(DPR, 0, 0, DPR, 0, 0); ctx.clearRect(0, 0, W, H);
  const line = 'rgba(44,70,54,.18)';
  if (S.layers.pref && S.votes.length) {
    const {g, mx} = prefGrid(); const a = toS([-1.2, 1.2]), b = toS([1.2, -1.2]), cw = (b[0] - a[0]) / G, ch = (b[1] - a[1]) / G;
    for (let gy = 0; gy < G; gy++) for (let gx = 0; gx < G; gx++) { const v = g[gy * G + gx] / (mx || 1); if (Math.abs(v) < .04) continue; ctx.fillStyle = v > 0 ? `rgba(70,110,85,${.38 * v})` : `rgba(168,112,94,${-.38 * v})`; ctx.fillRect(a[0] + gx * cw, a[1] + gy * ch, cw + .5, ch + .5); }
  }
  const o = toS([0, 0]); ctx.strokeStyle = line; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(0, o[1]); ctx.lineTo(W, o[1]); ctx.moveTo(o[0], 0); ctx.lineTo(o[0], H); ctx.stroke();
  if (S.layers.perf) {
    const r = clamp(1.7 * Math.sqrt(S.view.k), 1.5, 4.2);
    ctx.globalAlpha = S.layers.pref ? .5 : .85;
    for (let i = 0; i < S.N; i++) { const p = toS(S.XY[i]); if (p[0] < -5 || p[1] < -5 || p[0] > W + 5 || p[1] > H + 5) continue; ctx.fillStyle = accCol(S.P[i].accords[0]); ctx.beginPath(); ctx.arc(p[0], p[1], r, 0, 6.283); ctx.fill(); }
    ctx.globalAlpha = 1;
  }
  drawOverlay(); drawAxes();
  $('#hero').classList.toggle('gone', S.view.k > 1.35);
}
function drawAxes() {
  const ax = S.axes, L = ax.labels || {}, nm = k => L[k] || (ax[k] || []).slice(0, 2).join(' · ');
  const o = toS([0, 0]), top = 24;
  $('#axl').innerHTML = [['x_pos', W - 12, o[1] + 8, 'right', '→ '], ['x_neg', 74, o[1] + 8, 'left', '← '], ['y_pos', o[0] + 8, top, 'left', '↑ '], ['y_neg', o[0] - 8, H - 110, 'right', '↓ ']]
    .map(([k, x, y, al, ar]) => `<div class="axl" style="top:${clamp(y, top, H - 110)}px;${al === 'right' ? `right:${W - x}px` : `left:${x}px`}">${ar}${esc(nm(k))}</div>`).join('');
}
const mainAccOf = it => { let bi = -1, bv = 0; it.feats.forEach((v, i) => { if (v > bv) { bv = v; bi = i; } }); return bi >= 0 ? S.acc[bi] : ''; };
function pinCol(a) { const h = ACC_COL[a]; if (!h) return accCol(a); const n = parseInt(h.slice(1), 16), r = n >> 16, g = (n >> 8) & 255, b = n & 255, m = [184, 178, 162], k = 0.28; return `rgb(${Math.round(r * (1 - k) + m[0] * k)},${Math.round(g * (1 - k) + m[1] * k)},${Math.round(b * (1 - k) + m[2] * k)})`; }
const madeScents = () => S.scents.filter(s => s.confirmed || s.liked);
function drawOverlay() {
  const MD = S.anim || S.cur, ink = '#2c4636';
  let h = '';
  const pin = (p, col, kind, id, sel, locked) => (sel ? `<circle cx="${p[0]}" cy="${p[1]}" r="14" fill="none" stroke="${ink}" stroke-width="1.2" opacity=".55"/>` : '') +
    `<circle class="drag" data-kind="${kind}" data-id="${esc(id)}" cx="${p[0]}" cy="${p[1]}" r="${sel ? 9.5 : 8}" fill="${col}" stroke="${ink}" stroke-width="${locked ? 2 : 1.3}"/>`;
  if (S.layers.evo) for (const it of S.inputs) { const a = toS(predict(S.v1, it.feats)), b = toS(predict(MD, it.feats)); h += `<line x1="${a[0]}" y1="${a[1]}" x2="${b[0]}" y2="${b[1]}" stroke="${ink}" stroke-width="1.2" stroke-dasharray="4 3" opacity=".6"/><circle cx="${a[0]}" cy="${a[1]}" r="4" fill="none" stroke="${ink}" opacity=".6"/>`; }
  if (S.layers.scent) for (const sc of madeScents()) h += pin(toS([sc.x, sc.y]), pinCol(sc.accords[0]), 'scent', sc.id, S.sel && S.sel.kind === 'scent' && S.sel.id === sc.id, true);
  if (S.layers.input) for (const it of S.inputs) {
    const c = S.corrs.filter(c => c.inputId === it.id && c.kind !== 'confirm').slice(-1)[0], p = toS(predict(MD, it.feats)), sel = S.sel && S.sel.kind === 'input' && S.sel.id === it.id;
    if (c && !it.confirmed) { const q = toS([c.x, c.y]); h += `<line x1="${p[0]}" y1="${p[1]}" x2="${q[0]}" y2="${q[1]}" stroke="${ink}" stroke-width="1" opacity=".45"/><circle cx="${q[0]}" cy="${q[1]}" r="7" fill="none" stroke="${ink}" stroke-width="1.3" stroke-dasharray="3 2" opacity=".7"/>`; }
    h += pin(p, pinCol(mainAccOf(it)), 'input', it.id, sel, it.confirmed);
  }
  if (S.sel && S.sel.kind === 'spot') { const p = toS(S.sel.pt); h += `<circle cx="${p[0]}" cy="${p[1]}" r="10" fill="none" stroke="${ink}" stroke-width="1.5"/><circle cx="${p[0]}" cy="${p[1]}" r="2.5" fill="${ink}"/>`; }
  if (S.sel && S.sel.kind === 'perf') { const p = toS(S.XY[S.sel.i]); h += `<circle cx="${p[0]}" cy="${p[1]}" r="8" fill="none" class="s-ink" stroke-width="1.5"/>`; }
  ov.innerHTML = h;
}

// ---------- layers, examples, status ----------
function buildLayers() {
  const L = [['perf', 'Perfumes'], ['input', 'Feelings'], ['pref', 'Taste'], ['scent', 'New scents'], ['evo', 'Evolution']];
  $('#layers').innerHTML = L.map(([k, n]) => `<label><input type="checkbox" data-l="${k}" ${S.layers[k] ? 'checked' : ''}> ${n}</label>`).join('');
}
$('#layers').addEventListener('change', e => { const k = e.target.dataset.l; if (k) { S.layers[k] = e.target.checked; draw(); } });
$('#nameaxes').addEventListener('click', e => nameAxes(e.currentTarget));
function renderStatus() {
  const c = [`<span class="chip">${S.N.toLocaleString('en-US')} perfumes</span>`, `<span class="chip">β ${fmtB(S.beta)}</span>`, `<span class="chip">model ② v${S.cur.n}</span>`];
  const e = S.eng; c.push(`<span class="chip${!e || !e.ready ? ' warn' : ''}">${esc(e ? e.status() : 'Connecting…')}</span>`);
  if (S.fallbackNote) c.push('<span class="chip warn">SigLIP unavailable → CLIP</span>');
  if (S.mock) c.push('<span class="chip warn">Sample data</span>');
  if ((S.meta.collapsed || []).length) c.push(`<span class="chip warn">β ${fmtB(S.beta)}: ${S.meta.collapsed.length === 2 ? 'map collapsed' : 'one axis collapsed'}</span>`);
  $('#status').innerHTML = c.join('');
  $('#c2what').textContent = `${e ? e.label : 'A translator'} turns a feeling into accord scores; this regression model moves those scores onto the map. It first learns from the perfumes, then from the positions people correct.`;
  renderMetrics();
}

// ---------- side card ----------
const side = $('#sidebody');
new MutationObserver(() => { if (side.innerHTML.trim()) $('#side').hidden = false; }).observe(side, {childList: true});
const PANELS = ['p-help', 'p-me', 'p-ai'];
function openPanel(id) { PANELS.forEach(p => { $('#' + p).hidden = p !== id; }); $('#btn-me').classList.toggle('on', id === 'p-me'); $('#btn-ai').classList.toggle('on', id === 'p-ai'); if (id === 'p-ai') { renderTimeline(); renderMetrics(); } if (id === 'p-me') renderCols(); }
function closePanel(id) { $('#' + id).hidden = true; if (id === 'p-me') $('#btn-me').classList.remove('on'); if (id === 'p-ai') $('#btn-ai').classList.remove('on'); if (id === 'side') { S.sel = null; draw(); } }
const togglePanel = id => $('#' + id).hidden ? openPanel(id) : closePanel(id);
$('#btn-me').onclick = () => togglePanel('p-me'); $('#btn-ai').onclick = () => togglePanel('p-ai'); $('#btn-help').onclick = () => togglePanel('p-help');
document.addEventListener('click', e => { const c = e.target.closest('[data-close]'); if (c) closePanel(c.dataset.close); });
document.addEventListener('keydown', e => { if (e.key !== 'Escape') return; const open = PANELS.find(p => !$('#' + p).hidden); if (open) closePanel(open); else if (!$('#side').hidden) closePanel('side'); });
$('#intext').addEventListener('input', e => { const t = e.target; t.style.height = 'auto'; t.style.height = Math.min(120, t.scrollHeight) + 'px'; });
$('#intext').addEventListener('keydown', e => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); $('#inform').requestSubmit(); } });
function bars(rows, colorFn) { return `<div class="bars">${rows.map(([n, v]) => `<div class="row"><span>${esc(n)}</span><span class="track"><span style="display:block;height:100%;border-radius:4px;width:${(clamp(v, 0, 1) * 100).toFixed(0)}%;background:${colorFn ? colorFn(n) : 'var(--green)'}"></span></span><span class="num">${(v * 100).toFixed(0)}</span></div>`).join('')}</div>`; }
function nearList(pt, k, skip) { return `<ul class="near">${nearest(pt, k + (skip !== undefined ? 1 : 0)).filter(([i]) => i !== skip).slice(0, k).map(([i, d]) => `<li data-i="${i}"><span>${esc(S.P[i].name)} <span class="mute small">${esc(S.P[i].brand)}</span></span><span class="d">${d.toFixed(2)}</span></li>`).join('')}</ul>`; }
function showGuide() {
  const top = {}; S.P.forEach(p => { const a = p.accords[0]; if (a) top[a] = (top[a] || 0) + 1; });
  const lg = Object.entries(top).sort((a, b) => b[1] - a[1]).slice(0, 10);
  $('#helpbody').innerHTML = `<h2>How to read the map</h2><p class="mute small">Each dot is a perfume. The AI never smelled any of them; it only saw which notes travel together, and placed similar perfumes close. The axis names are a human-readable reading of directions the AI found on its own.</p>
  <h3>Colour = main accord</h3><div class="legend">${lg.map(([a]) => `<span><i style="background:${accCol(a)}"></i>${esc(a)}</span>`).join('')}</div>
  <h3>Try</h3><p class="small">Describe a feeling below or add a photo. Click a dot for a perfume, or an empty spot for a scent that doesn't exist yet. Drag a green pin to teach the AI where something belongs.</p>
  <h3>Menu</h3><p class="small">The person icon opens your page with the scents you kept. The AI icon opens the learning controls and the evolution timeline. Scroll or pinch to zoom.</p>`;
}
function showPerf(i) {
  S.sel = {kind: 'perf', i}; const p = S.P[i];
  side.innerHTML = `<p class="small mute">Perfume</p><h2>${esc(p.name)}</h2><p class="mute small">${esc(p.brand)}</p>
  <div>${p.accords.map(a => `<span class="tag" style="border-color:${accCol(a)}">${esc(a)}</span>`).join('')}</div>
  <h3>Notes</h3><p class="small">${p.notes.map(esc).join(', ')}</p>
  <h3>Neighbours on the map</h3>${nearList(S.XY[i], 5, i)}
  <div class="acts"><button data-vote="1">♥ Like this area</button><button data-vote="-1">✕ Not for me</button></div>`;
  draw();
}
function showSpot(pt, mode) {
  S.sel = {kind: 'spot', pt}; const nd = nearest(pt, 1)[0][1], notes = decode(pt).slice(0, 8);
  side.innerHTML = `<p class="small mute">${mode ? esc(mode) + ' · ' : ''}map point (${pt[0].toFixed(2)}, ${pt[1].toFixed(2)})</p><h2>${nd > EMPTY_D ? 'An empty corner' : 'Between perfumes'}</h2>
  <p class="small mute">The decoder (model ①) invented a plausible note combination for this exact point.</p>
  <h3>Notes from the decoder</h3>${bars(notes)}
  <h3>Closest existing perfumes</h3>${nearList(pt, 3)}
  <div class="acts"><button class="pri" id="mkscent">Make the scent of this spot</button><button data-vote="1">♥</button><button data-vote="-1">✕</button></div><div id="scentout"></div>`;
  S.spotNotes = notes; draw();
}
function titleRow(kind, id, title) { return `<div class="ttl"><h2>${esc(title)}</h2><button data-ren="${kind}" data-id="${esc(id)}" aria-label="Rename">Rename</button></div>`; }
function showInput(it) {
  S.sel = {kind: 'input', id: it.id}; const p = predict(S.cur, it.feats), nd = nearest(p, 1)[0][1];
  const sc = S.acc.map((a, i) => [a, it.feats[i]]).filter(r => r[1] > 0).sort((a, b) => b[1] - a[1]);
  const c = S.corrs.filter(c => c.inputId === it.id).slice(-1)[0];
  const vis = scentSVG({id: it.id, accords: sc.map(r => r[0]), name: inTitle(it)}), th = okThumb(it.thumb);
  side.innerHTML = `<p class="small mute">Feeling · model ② v${S.cur.n}</p>${titleRow('input', it.id, inTitle(it))}
  ${it.text && (it.name || it.title) && it.text !== inTitle(it) ? `<p class="small mute">“${esc(it.text)}”</p>` : ''}
  ${th ? `<div class="pair"><img src="${th}" alt="The photo that was entered" class="vis" style="object-fit:cover">${vis}</div>` : vis}
  ${it.reading ? `<p class="reading">“${esc(it.reading)}”</p>` : ''}
  <h3>Accord scores from ${esc(it.by || 'the translator')}</h3>${bars(sc.slice(0, 7), accCol)}
  <h3>Where model ② placed it</h3><p class="small">(${p[0].toFixed(2)}, ${p[1].toFixed(2)})${c ? ` · you set it at (${c.x.toFixed(2)}, ${c.y.toFixed(2)}), ${dist(p, [c.x, c.y]).toFixed(2)} away` : ''}</p>
  ${nd > EMPTY_D ? `<p class="small"><b>It landed in an empty corner</b> — no existing perfume nearby.</p>` : ''}
  <h3>Closest perfumes</h3>${nearList(p, 5)}
  <div class="acts">${it.confirmed ? `<span class="small" style="color:var(--ink)">✓ Position confirmed</span><button id="editpos">Edit</button>` : `<button id="feelsright" class="pri">✓ Feels right</button>`}<button data-vote="1">♥ Like</button><button data-vote="-1">✕ Not for me</button><button id="tospot">Make a new scent here</button></div>
  <p class="note">${it.confirmed ? 'This position is locked and has been added to model ②’s training data. Press Edit to move it again.' : 'Drag the pin if the position feels wrong, then press “Feels right” to confirm. Both the move and the confirmation become training examples for model ②. ♥ and ✕ teach model ③.'}</p>`;
  draw();
}
function startRename(btn) {
  const kind = btn.dataset.ren, id = btn.dataset.id, obj = (kind === 'input' ? S.inputs : S.scents).find(x => x.id === id); if (!obj) return;
  const row = btn.closest('.ttl'), cur = kind === 'input' ? inTitle(obj) : obj.name;
  row.outerHTML = `<form class="ren" data-ren="${kind}" data-id="${esc(id)}"><input aria-label="New name" maxlength="40" value="${esc(cur)}"><button class="pri">Save</button></form>`;
  const f = side.querySelector('form.ren') || document.querySelector(`form.ren[data-id="${CSS.escape(id)}"]`); const inp = f.querySelector('input'); inp.focus(); inp.select();
  f.addEventListener('submit', async ev => { ev.preventDefault(); const v = inp.value.trim().slice(0, 40); if (v) obj.name = v;
    await save(kind === 'input' ? 'inputs' : 'scents', obj); renderCols(); draw();
    if (kind === 'input') showInput(obj); else f.outerHTML = titleRow('scent', id, obj.name); });
}
side.addEventListener('click', async e => {
  const rn = e.target.closest('button[data-ren]'); if (rn) { startRename(rn); return; }
  if (e.target.id === 'feelsright') { const it = S.inputs.find(x => x.id === S.sel.id); e.target.disabled = true; const c = S.corrs.filter(c => c.inputId === it.id && c.kind !== 'confirm').slice(-1)[0]; it.confirmed = true; await save('inputs', it); await addCorrection(it, c ? [c.x, c.y] : predict(S.cur, it.feats), true); return; }
  if (e.target.id === 'editpos') { const it = S.inputs.find(x => x.id === S.sel.id); it.confirmed = false; await save('inputs', it); showInput(it); return; }
  if (e.target.id === 'confirmscent') { const sc = S.scents.find(x => x.id === e.target.dataset.id); sc.confirmed = true; await save('scents', sc); draw(); renderCols(); showScent(sc); return; }
  const li = e.target.closest('li[data-i]'); if (li) { showPerf(+li.dataset.i); return; }
  const v = e.target.closest('[data-vote]');
  if (v) { const pt = S.sel.kind === 'perf' ? S.XY[S.sel.i] : S.sel.kind === 'spot' ? S.sel.pt : predict(S.cur, S.inputs.find(x => x.id === S.sel.id).feats); await addVote(pt, +v.dataset.vote); v.textContent = 'Noted'; v.disabled = true; return; }
  if (e.target.id === 'tospot') { showSpot(predict(S.cur, S.inputs.find(x => x.id === S.sel.id).feats)); return; }
  if (e.target.id === 'mkscent') makeScent(e.target);
  if (e.target.id === 'likescent') { const s = S.scents.find(x => x.id === e.target.dataset.id); s.liked = true; trackDownload(s); await save('scents', s); await addVote([s.x, s.y], 1); e.target.textContent = '♥ Liked'; e.target.disabled = true; renderCols(); draw(); }
});

// ---------- new-scent visuals ----------
function scentSVG(s) {
  const cols = (s.accords || []).slice(0, 5).map(accCol); while (cols.length < 3) cols.push(cols[0] || '#8a9a8f');
  let seed = 0; for (const c of String(s.id)) seed = (seed * 31 + c.charCodeAt(0)) % 9973; const rnd = () => (seed = (seed * 9301 + 49297) % 233280) / 233280;
  const fid = 'bl' + String(s.id).replace(/[^a-z0-9]/gi, '');
  const bl = cols.map((c, i) => `<ellipse cx="${25 + rnd() * 110}" cy="${15 + rnd() * 60}" rx="${28 + rnd() * 42}" ry="${16 + rnd() * 28}" fill="${c}" opacity="${.62 - i * .08}" transform="rotate(${rnd() * 70 - 35} 80 45)"/>`).join('');
  const n = (s.notes || []).length || 6, dots = Array.from({length: Math.min(n, 10)}, (_, i) => { const a = i / Math.min(n, 10) * 6.283 + rnd(), r = 22 + rnd() * 14; return `<circle cx="${(80 + Math.cos(a) * r * 1.6).toFixed(1)}" cy="${(45 + Math.sin(a) * r).toFixed(1)}" r="${(1.2 + rnd() * 2.2).toFixed(1)}" fill="#fff" opacity=".75"/>`; }).join('');
  const lines = Array.from({length: 3}, () => `<path d="M${-10} ${20 + rnd() * 50} Q 80 ${rnd() * 90} 170 ${20 + rnd() * 50}" fill="none" stroke="#fff" stroke-width=".6" opacity=".45"/>`).join('');
  return `<svg viewBox="0 0 160 90" class="vis" role="img" aria-label="Abstract colours of ${esc(s.name || 'a scent')}"><defs><filter id="${fid}" x="-30%" y="-30%" width="160%" height="160%"><feGaussianBlur stdDeviation="10"/></filter></defs><rect width="160" height="90" fill="${cols[0]}" opacity=".22"/><g filter="url(#${fid})">${bl}</g>${lines}${dots}</svg>`;
}
function scentVis(s, small) {
  const p = s.photo, u = p && safeUrl(small ? p.thumb : p.url), abs = scentSVG(s);
  if (!u || S.ART) return abs;
  const utm = '?utm_source=map_of_scents&utm_medium=referral';
  return `<div class="pair">${abs}<figure><img src="${esc(u)}" alt="Mood photo for ${esc(s.name)}" class="vis" style="object-fit:cover" loading="lazy"></figure></div><p class="small mute" style="margin:-4px 0 6px">Photo by <a href="${esc(safeUrl(p.authorUrl) + utm)}" target="_blank" rel="noopener">${esc(p.author)}</a> on <a href="https://unsplash.com/${utm}" target="_blank" rel="noopener">Unsplash</a></p>`;
}
async function findPhoto(q) {
  if (S.ART || !S.cfg.uk || !q) return null;
  try {
    const r = await fetch(`https://api.unsplash.com/search/photos?query=${encodeURIComponent(q)}&per_page=1&orientation=landscape&content_filter=high`, {headers: {Authorization: 'Client-ID ' + S.cfg.uk}});
    if (!r.ok) return null; const p = ((await r.json()).results || [])[0]; if (!p) return null;
    return {url: p.urls.regular, thumb: p.urls.small, author: p.user.name, authorUrl: p.user.links.html, dl: p.links.download_location};
  } catch (e) { return null; }
}
function trackDownload(s) { if (S.ART || !S.cfg.uk || !s.photo || !safeUrl(s.photo.dl)) return; fetch(s.photo.dl, {headers: {Authorization: 'Client-ID ' + S.cfg.uk}}).catch(() => {}); }
async function makeScent(btn) {
  const pt = S.sel.pt, notes = S.spotNotes.slice(0, 8), nb = nearest(pt, 3);
  const accs = []; nb.forEach(([i]) => S.P[i].accords.slice(0, 2).forEach(a => { if (!accs.includes(a)) accs.push(a); }));
  const s = {id: uid(), x: pt[0], y: pt[1], notes: notes.map(n => n[0]), accords: accs, name: '', story: '', liked: false, t: Date.now(), dist: nb[0][1]};
  btn.disabled = true; btn.textContent = 'Naming…'; S.sel = {kind: 'spot', pt};
  const ctx = {notes: s.notes, accords: accs, near: nb.map(([i]) => S.P[i].name), empty: s.dist > EMPTY_D, id: s.id};
  try { const r = await (S.eng && S.eng.ready ? S.eng.nameScent(ctx) : localNamer(ctx)); s.name = String(r.name || '').slice(0, 40); s.story = String(r.story || '').slice(0, 500); s.photoQuery = String(r.photo_query || '').slice(0, 60); s.by = r.by; }
  catch (e) { const r = localNamer(ctx); Object.assign(s, {name: r.name, story: r.story, photoQuery: r.photo_query}); s.note = 'Naming failed (' + (e.message || e.code || 'error') + '); used the local template.'; }
  if (s.photoQuery && !S.ART && S.cfg.uk) { btn.textContent = 'Finding a photo…'; s.photo = await findPhoto(s.photoQuery); }
  S.scents.push(s); await save('scents', s); renderCols(); draw();
  btn.textContent = 'Make another'; btn.disabled = false;
  $('#scentout').innerHTML = `${scentVis(s)}${titleRow('scent', s.id, s.name)}<p class="reading">${esc(s.story)}</p><p class="small mute">${s.note ? esc(s.note) + ' ' : ''}Distance to the closest existing perfume: ${s.dist.toFixed(2)}</p><div class="acts"><button class="pri" id="confirmscent" data-id="${esc(s.id)}">Confirm — keep it on the map</button><button id="likescent" data-id="${esc(s.id)}">♥ Like</button></div>`;
}
function showScent(sc) {
  S.sel = {kind: 'scent', id: sc.id};
  side.innerHTML = `<p class="small mute">Your scent · map point (${sc.x.toFixed(2)}, ${sc.y.toFixed(2)})</p>${titleRow('scent', sc.id, sc.name)}${scentVis(sc)}<p class="reading">${esc(sc.story)}</p>
  <h3>Notes from the decoder</h3><p class="small">${sc.notes.map(esc).join(', ')}</p>
  <h3>Closest existing perfumes</h3>${nearList([sc.x, sc.y], 3)}
  <div class="acts">${sc.liked ? '<span class="small">♥ Liked</span>' : `<button id="likescent" data-id="${esc(sc.id)}">♥ Like</button>`}</div>`;
  draw();
}
async function nameAxes(btn) {
  if (!S.eng || !S.eng.ready) { $('#axmsg').textContent = S.eng ? S.eng.status() + ' — try again in a moment.' : 'No translator connected yet.'; return; }
  btn.disabled = true; btn.textContent = 'Reading the axes…';
  try { S.axes.labels = await S.eng.nameAxes(S.axes); await save('settings', {id: 'axes', labels: S.axes.labels}); draw(); $('#axmsg').textContent = `Named by ${S.eng.label}, from the notes that correlate most with each direction.`; }
  catch (e) { $('#axmsg').textContent = 'Failed: ' + (e.message || e.code); }
  btn.disabled = false; btn.textContent = 'Name the axes again';
}

// ---------- translators ----------
const PROMPT_SENSE = (acc, text, hasImg) => `You translate human feelings into the language of perfumery. Read the person's input${hasImg ? ' (a photo is attached)' : ''} and score how well each accord below fits it, from 0 to 1. Most should be 0; give meaningful scores to only 3–6.
Accords: ${acc.join(', ')}
Input: ${text || '(no text, photo only)'}
Also write one short English sentence (under 12 words) describing how this feeling reads as a scent, and a 2–4 word title for the input (for a photo, describe what it shows).
Reply with JSON only: {"scores":{"accord":score,...},"reading":"...","title":"..."}`;
const PROMPT_NAME = c => `You are the perfumer-writer for a nature-inspired fragrance brand. The notes below were generated by an AI decoder at ${c.empty ? 'an empty spot' : 'a spot between existing perfumes'} on a learned map of perfumes — a scent that does not exist yet.
Notes (most likely first): ${c.notes.join(', ')}
Accords of the closest existing perfumes: ${c.accords.join(', ')}
Give it an English name (1–3 words, evocative but not overwrought) and a two-sentence story built on a scene and sensations. Also give a 2–4 word English photo search query for its mood (scenes, nature, textures; no bottles, no people).
Reply with JSON only: {"name":"...","story":"...","photo_query":"..."}`;
const PROMPT_AXES = a => `A 2D map was learned from perfume note lists. The notes most associated with each end of the axes are:
x+ : ${a.x_pos.join(', ')}\nx- : ${a.x_neg.join(', ')}\ny+ : ${a.y_pos.join(', ')}\ny- : ${a.y_neg.join(', ')}
Name each direction with one or two English words a perfumer would use. Reply with JSON only: {"x_pos":"..","x_neg":"..","y_pos":"..","y_neg":".."}`;
const cleanAxes = r => ({x_pos: String(r.x_pos || ''), x_neg: String(r.x_neg || ''), y_pos: String(r.y_pos || ''), y_neg: String(r.y_neg || '')});
function claudeEngine(ask, imagesOk, label) {
  return {label, ready: true, status: () => label,
    translate: async (text, blob) => { const opts = {modelTier: 'quick'}; if (blob && await imagesOk()) opts.images = [blob]; const r = await ask(PROMPT_SENSE(S.acc, text, !!opts.images), opts); return {scores: r.scores, reading: String(r.reading || '').slice(0, 140), title: String(r.title || '').slice(0, 40)}; },
    nameScent: async c => ({...(await ask(PROMPT_NAME(c), {modelTier: 'quick'})), by: label}),
    nameAxes: async a => cleanAxes(await ask(PROMPT_AXES(a), {modelTier: 'quick'}))};
}
const b64 = b => new Promise((res, rej) => { const r = new FileReader(); r.onload = () => res(String(r.result).split(',')[1]); r.onerror = rej; r.readAsDataURL(b); });
async function askAPI(prompt, opts = {}) {
  const content = [];
  for (const im of opts.images || []) content.push({type: 'image', source: {type: 'base64', media_type: im.type || 'image/jpeg', data: await b64(im)}});
  content.push({type: 'text', text: prompt});
  const r = await fetch('https://api.anthropic.com/v1/messages', {method: 'POST', headers: {'x-api-key': S.cfg.ak, 'anthropic-version': '2023-06-01', 'content-type': 'application/json', 'anthropic-dangerous-direct-browser-access': 'true'},
    body: JSON.stringify({model: S.cfg.model || 'claude-haiku-5-5', max_tokens: 900, messages: [{role: 'user', content}]})});
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error((j.error && j.error.message) || ('API error ' + r.status));
  const t = (j.content || []).map(c => c.text || '').join(''), m = t.match(/\{[\s\S]*\}/);
  return JSON.parse(m ? m[0] : t);
}
// local namer: no language model, just the decoder's own words arranged by a template
function localNamer(c) {
  let seed = 0; for (const ch of c.id) seed = (seed * 31 + ch.charCodeAt(0)) % 997;
  const [n1, n2, n3, n4] = c.notes.map(cap), a = c.accords[0] || 'woody';
  const names = [`${n1} & ${n2}`, `${n1} Study`, `Field of ${n1}`, `${n2} Hour`, `${cap(a)} No. ${seed % 90 + 10}`];
  const where = c.empty ? `an empty corner of the map, far from ${c.near[0]}` : `the space between ${c.near[0]} and ${c.near[1]}`;
  return {name: names[seed % names.length], story: `Born in ${where}. It opens on ${(n1 || '').toLowerCase()} and ${(n2 || '').toLowerCase()}, then settles into ${(n3 || '').toLowerCase()} and ${(n4 || '').toLowerCase()}.`, photo_query: ACC_SCENE[a] || 'misty forest', by: 'a local template'};
}
function localEngine(kind = 'clip') {
  const M = LOCAL_MODELS[kind];
  const E = {kind, label: M.label, ready: false, pct: 0, err: null, T: null, tok: null, txt: null, proc: null, vis: null, accEmb: null,
    status: () => E.err ? `${M.label} failed to load` : E.ready ? `${M.label} ready` : `Loading ${M.label} ${E.pct}%`};
  const prog = p => { if (p && p.status === 'progress' && p.total) { E.pct = Math.round(100 * p.loaded / p.total); renderStatus(); } };
  const norm = v => { let s = 0; for (const x of v) s += x * x; s = Math.sqrt(s) || 1; return v.map(x => x / s); };
  E.embedText = async texts => { const inp = E.tok(texts, {padding: M.pad, truncation: true}); const out = await E.txt(inp), te = out[M.tOut]; const d = te.dims[1], a = Array.from(te.data); return texts.map((_, i) => norm(a.slice(i * d, (i + 1) * d))); };
  E.embedImage = async blob => {
    if (!E.vis) { E.proc = await E.T.AutoProcessor.from_pretrained(M.id); E.vis = await E.T[M.vision].from_pretrained(M.id, {dtype: 'q8', device: 'wasm', progress_callback: prog}); }
    const img = await E.T.RawImage.fromBlob(blob); const out = await E.vis(await E.proc(img)); return norm(Array.from(out[M.iOut].data));
  };
  const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };
  E.load = async () => {
    try {
      E.T = await import(TJS); E.T.env.allowLocalModels = false;
      E.tok = await E.T.AutoTokenizer.from_pretrained(M.id);
      E.txt = await E.T[M.text].from_pretrained(M.id, {dtype: 'q8', device: 'wasm', progress_callback: prog});
      const a1 = await E.embedText(S.acc.map(a => ACC_DESC[a] || a)), a2 = await E.embedText(S.acc.map(a => `the scent of ${ACC_DESC[a] || a}`));
      E.accEmb = a1.map((v, i) => norm(v.map((x, j) => x + a2[i][j])));
      E.ready = true;
    } catch (e) { E.err = e; console.warn('local model', kind, e);
      if (kind !== 'clip' && S.eng === E) { S.eng = localFor('clip'); S.fallbackNote = `${M.label} could not load, so Local CLIP is used instead.`; } }
    renderStatus();
  };
  E.translate = async (text, blob) => {
    const vs = []; if (text) vs.push((await E.embedText([text]))[0]); if (blob) vs.push(await E.embedImage(blob));
    const q = norm(vs[0].map((x, j) => vs.reduce((s, v) => s + v[j], 0)));
    const sims = E.accEmb.map(v => dot(q, v)), mean = sims.reduce((a, b) => a + b, 0) / sims.length, sd = Math.sqrt(sims.reduce((a, b) => a + (b - mean) ** 2, 0) / sims.length) || 1;
    const z = sims.map(s => (s - mean) / sd), order = z.map((v, i) => [i, v]).sort((a, b) => b[1] - a[1]).filter(([, v]) => v > 0.4).slice(0, 5);
    const zmax = order.length ? order[0][1] : 1, scores = {};
    order.forEach(([i, v]) => scores[S.acc[i]] = +(0.35 + 0.65 * v / zmax).toFixed(2));
    const top = order.map(([i]) => S.acc[i]);
    return {scores, reading: top.length ? `Reads as ${top.slice(0, 2).join(' and ')}${top[2] ? `, with a touch of ${top[2]}` : ''}.` : '', title: blob && !text ? `${cap(top[0] || 'Untitled')} photo` : ''};
  };
  E.nameScent = async c => localNamer(c);
  E.nameAxes = async a => {
    const adj = ['fresh', 'sweet', 'warm', 'floral', 'fruity', 'herbal', 'aromatic', 'woody', 'spicy', 'powdery', 'clean', 'dark', 'bright', 'classic', 'vintage', 'modern', 'soft', 'bold', 'green', 'feminine', 'masculine', 'elegant', 'casual', 'natural'];
    const A = await E.embedText(adj.map(w => `a ${w} perfume`)), out = {}, used = new Set();
    for (const [p, n] of [['x_pos', 'x_neg'], ['y_pos', 'y_neg']]) {
      const [ep, en] = await E.embedText([`a perfume with notes of ${a[p].slice(0, 6).join(', ')}`, `a perfume with notes of ${a[n].slice(0, 6).join(', ')}`]);
      const sc = A.map(v => dot(v, ep) - dot(v, en));
      const pick = sign => adj.map((w, i) => [w, sign * sc[i]]).filter(([w]) => !used.has(w)).sort((x, y) => y[1] - x[1])[0][0];
      out[p] = pick(1); used.add(out[p]); out[n] = pick(-1); used.add(out[n]);
    }
    return out;
  };
  E.load();
  return E;
}
const localFor = kind => (S.localEngs = S.localEngs || {})[kind] || (S.localEngs[kind] = localEngine(kind));
function chooseEngine() {
  if (S.ART) return;
  S.fallbackNote = '';
  S.eng = (S.cfg.engine === 'api' && S.cfg.ak) ? claudeEngine(askAPI, async () => true, 'Claude API') : localFor(S.cfg.engine === 'siglip' ? 'siglip' : 'clip');
  renderStatus();
}

// ---------- feeling input ----------
async function thumbURL(f) {
  try { const bm = await createImageBitmap(f), k = Math.min(1, 240 / Math.max(bm.width, bm.height)), c = document.createElement('canvas');
    c.width = Math.round(bm.width * k); c.height = Math.round(bm.height * k); c.getContext('2d').drawImage(bm, 0, 0, c.width, c.height); return c.toDataURL('image/jpeg', .7); } catch (e) { return ''; }
}
const inTitle = it => it.name || it.title || it.text || 'Photo';
const okThumb = u => /^data:image\/jpeg;base64,[A-Za-z0-9+/=]+$/.test(String(u || '')) ? u : '';
async function shrink(f) {
  try { const bm = await createImageBitmap(f), k = Math.min(1, 1024 / Math.max(bm.width, bm.height)), c = document.createElement('canvas');
    c.width = Math.round(bm.width * k); c.height = Math.round(bm.height * k); c.getContext('2d').drawImage(bm, 0, 0, c.width, c.height);
    return await new Promise(r => c.toBlob(b => r(b || f), 'image/jpeg', .85)); } catch (e) { return f; }
}
$('#photobtn').onclick = () => $('#photo').click();
$('#photo').onchange = e => { const f = e.target.files[0]; if (!f) return; S.photo = f; const u = URL.createObjectURL(f); $('#thumb').hidden = false; $('#thumb').innerHTML = `<img src="${u}" alt="Your photo"><span>${esc(f.name)}</span><button type="button" id="rmph" style="min-height:30px">Remove</button>`; };
$('#thumb').addEventListener('click', e => { if (e.target.id === 'rmph') { S.photo = null; $('#thumb').hidden = true; $('#photo').value = ''; } });
$('#inform').addEventListener('submit', async e => {
  e.preventDefault(); const text = $('#intext').value.trim();
  if (!text && !S.photo) { $('#intext').focus(); return; }
  if (!S.eng || !S.eng.ready) { side.innerHTML = `<h2>One moment</h2><p class="small">${esc(S.eng ? S.eng.status() : 'Connecting to the translator')}. The map, β switch and empty-spot decoder already work.</p>`; return; }
  const btn = $('#gobtn'); btn.disabled = true; btn.textContent = '…';
  try {
    const r = await S.eng.translate(text, S.photo ? await shrink(S.photo) : null);
    const it = {id: uid(), text: text || '', title: r.title || '', img: !!S.photo, thumb: S.photo ? await thumbURL(S.photo) : '', feats: Array.from(scoreFeats(r.scores)), reading: r.reading || '', by: S.eng.label, t: Date.now(), v: S.cur.n};
    if (!it.feats.some(v => v > 0)) throw new Error('No accord scores came back. Try describing it differently.');
    it.pred = predict(S.cur, it.feats);
    S.inputs.push(it); await save('inputs', it);
    S.layers.input = true; buildLayers(); focusOn(it.pred); showInput(it);
    $('#intext').value = ''; S.photo = null; $('#thumb').hidden = true; $('#photo').value = '';
  } catch (err) { side.innerHTML = `<h2>Please try again</h2><p class="small">${esc(err.message || err.code || err)}</p>`; }
  btn.disabled = false; btn.textContent = 'Find';
});
function focusOn(pt) { const k = Math.max(S.view.k, 1.6), from = {...S.view}, to = {k, tx: -pt[0] * base() * k, ty: pt[1] * base() * k}; animate(600, t => { S.view.k = from.k + (to.k - from.k) * t; S.view.tx = from.tx + (to.tx - from.tx) * t; S.view.ty = from.ty + (to.ty - from.ty) * t; draw(); }); }
function animate(ms, f) { if (matchMedia('(prefers-reduced-motion: reduce)').matches) { f(1); return; } const t0 = performance.now(); const step = now => { const t = Math.min(1, (now - t0) / ms), e = t < .5 ? 2 * t * t : 1 - (-2 * t + 2) ** 2 / 2; f(e); if (t < 1) requestAnimationFrame(step); }; requestAnimationFrame(step); }

// ---------- map interaction ----------
let drag = null;
box.addEventListener('pointerdown', e => {
  if (e.target.closest('.layers,.zoom')) return;
  const r = box.getBoundingClientRect(), sx = e.clientX - r.left, sy = e.clientY - r.top, pin = e.target.closest('.drag');
  drag = pin ? {pin: pin.dataset.id, kind: pin.dataset.kind, sx, sy, moved: false} : {pan: true, sx, sy, tx: S.view.tx, ty: S.view.ty, moved: false};
  box.setPointerCapture(e.pointerId);
});
box.addEventListener('pointermove', e => {
  const r = box.getBoundingClientRect(), sx = e.clientX - r.left, sy = e.clientY - r.top;
  if (drag) {
    if (Math.hypot(sx - drag.sx, sy - drag.sy) > 4) drag.moved = true;
    if (drag.pan && drag.moved) { S.view.tx = drag.tx + sx - drag.sx; S.view.ty = drag.ty + sy - drag.sy; draw(); }
    if (drag.pin && drag.moved && drag.kind === 'input' && !(S.inputs.find(x => x.id === drag.pin) || {}).confirmed) { const c = ov.querySelector(`.drag[data-id="${CSS.escape(drag.pin)}"]`); if (c) { c.setAttribute('cx', sx); c.setAttribute('cy', sy); } }
    return;
  }
  const hit = hitPerf(sx, sy), tip = $('#tip');
  if (hit >= 0 && S.layers.perf) { tip.style.display = 'block'; tip.style.left = sx + 'px'; tip.style.top = sy + 'px'; tip.textContent = S.P[hit].name; } else tip.style.display = 'none';
});
box.addEventListener('pointerup', async e => {
  if (!drag) return; const d = drag; drag = null;
  const r = box.getBoundingClientRect(), sx = e.clientX - r.left, sy = e.clientY - r.top;
  if (d.pin && d.kind === 'scent') { const sc = S.scents.find(x => x.id === d.pin); if (sc) showScent(sc); return; }
  if (d.pin) { const it = S.inputs.find(x => x.id === d.pin); if (!it) return; if (d.moved && !it.confirmed) await addCorrection(it, toM(sx, sy)); else { showInput(it); if (d.moved) draw(); } return; }
  if (!d.moved) { const hit = hitPerf(sx, sy); if (hit >= 0 && S.layers.perf) showPerf(hit); else showSpot(toM(sx, sy)); }
});
box.addEventListener('wheel', e => { e.preventDefault(); const r = box.getBoundingClientRect(); zoomAt(e.clientX - r.left, e.clientY - r.top, e.deltaY < 0 ? 1.15 : 1 / 1.15); }, {passive: false});
function zoomAt(sx, sy, f) { const k = clamp(S.view.k * f, .6, 14), m = toM(sx, sy); S.view.k = k; const p = toS(m); S.view.tx += sx - p[0]; S.view.ty += sy - p[1]; draw(); }
$('#zin').onclick = () => zoomAt(W / 2, H / 2, 1.4); $('#zout').onclick = () => zoomAt(W / 2, H / 2, 1 / 1.4);
$('#zreset').onclick = () => { S.view = {k: 1, tx: 0, ty: 0}; draw(); };
function hitPerf(sx, sy) { const m = toM(sx, sy), lim = 7 / (base() * S.view.k); let b = -1, bd = lim; for (let i = 0; i < S.N; i++) { const d = dist(m, S.XY[i]); if (d < bd) { bd = d; b = i; } } return b; }

// ---------- learning loop ----------
const wcOf = () => Math.round(10 ** +$('#kw').value); const alphaOf = () => +(10 ** +$('#ka').value).toFixed(2);
async function addCorrection(it, pt, confirm) {
  const c = {id: uid(), inputId: it.id, feats: it.feats, x: clamp(pt[0], -1.2, 1.2), y: clamp(pt[1], -1.2, 1.2), t: Date.now(), kind: confirm ? 'confirm' : 'move'};
  S.corrs.push(c); await save('corrections', c);
  if ($('#kauto').checked) await retrain(); else { renderMetrics(); draw(); }
  showInput(it);
}
async function retrain() {
  const before = S.cur, m = trainRidge(S.corrs, {alpha: alphaOf(), wc: wcOf()});
  m.n = (S.versions.length ? S.versions[S.versions.length - 1].n : 1) + 1; m.id = 'v' + m.n;
  S.versions.push(m); S.cur = m; await save('versions', m);
  const from = before.W;
  animate(700, t => { S.anim = t >= 1 ? null : {W: from.map((r, i) => r.map((v, j) => v + (m.W[i][j] - v) * t))}; draw(); });
  renderStatus(); renderTimeline(); $('#c2').classList.remove('flash'); void $('#c2').offsetWidth; $('#c2').classList.add('flash');
}
async function addVote(pt, v) { const o = {id: uid(), x: pt[0], y: pt[1], v, t: Date.now()}; S.votes.push(o); await save('votes', o); renderMetrics(); if (S.layers.pref) draw(); }

// ---------- controls ----------
function buildControls() {
  $('#betaseg').innerHTML = S.betas.map(b => `<button data-b="${b}" class="${b == S.beta ? 'on' : ''}">β ${fmtB(b)}</button>`).join('');
  $('#betaseg').onclick = async e => { const b = e.target.dataset.b; if (b === undefined) return; await switchBeta(+b); };
  ['kw', 'ka', 'ke', 'kh', 'ks'].forEach(id => $('#' + id).addEventListener('input', () => { renderMetrics(); if (S.layers.pref && ['kh', 'ks'].includes(id)) draw(); }));
  $('#retrain').onclick = () => retrain();
  $('#sample3').onclick = () => sampleNew();
  let armed = false;
  $('#reset').onclick = async () => { if (!armed) { armed = true; $('#resetmsg').textContent = 'Press again to clear.'; setTimeout(() => { armed = false; $('#resetmsg').textContent = ''; }, 4000); return; } armed = false; await resetAll(); $('#resetmsg').textContent = 'Cleared.'; };
}
async function switchBeta(b) {
  const t = await loadBeta(b), from = S.XY.map(v => v.slice()), to = S.maps[t].xy;
  S.beta = b; S.dec = S.decs[t]; S.meta = S.maps[t].meta;
  document.querySelectorAll('#betaseg button').forEach(x => x.classList.toggle('on', +x.dataset.b === b));
  animate(900, e => { for (let i = 0; i < S.N; i++) { S.XY[i][0] = from[i][0] + (to[i][0] - from[i][0]) * e; S.XY[i][1] = from[i][1] + (to[i][1] - from[i][1]) * e; } draw(); });
  setTimeout(() => { S.XY = to.map(v => v.slice()); S.v1 = trainRidge([], {alpha: 1, wc: 0}); S.v1.n = 1; const n = S.versions.length ? S.versions[S.versions.length - 1].n : 1; S.cur = S.versions.length ? trainRidge(S.corrs, {alpha: alphaOf(), wc: wcOf()}) : S.v1; S.cur.n = n; renderStatus(); draw(); if (S.sel && S.sel.kind === 'spot') showSpot(S.sel.pt); }, 950);
}
function renderMetrics() {
  const m = S.meta, kv = rows => rows.map(([a, b]) => `<span>${a}</span><span>${b}</span>`).join(''), col = m.collapsed || [];
  $('#betakv').innerHTML = kv([['Reconstruction recall@k', (m.recall_at_k * 100).toFixed(1) + '%'], ['Neighbour note overlap', m.neighbor_jaccard.toFixed(3)], ['Random-pair overlap', m.random_jaccard.toFixed(3)], ...(m.final_kl != null ? [['KL (information kept)', m.final_kl < 0.01 ? m.final_kl.toExponential(1) : m.final_kl.toFixed(2)]] : []), ['Live axes', col.length === 2 ? 'none — map collapsed' : col.length ? (col[0] === 'y' ? 'x only (y collapsed)' : 'y only (x collapsed)') : 'x and y'], ['Vocabulary / epochs', `${m.vocab_size} / ${m.epochs}`]]);
  $('#kwv').textContent = `1 correction = ${wcOf().toLocaleString('en-US')} perfumes`; $('#kav').textContent = alphaOf();
  $('#m2kv').innerHTML = kv([['Current version', 'v' + S.cur.n], ['Corrections so far', S.corrs.length], ['Error on unseen perfumes', S.cur.testErr.toFixed(3)], ['Error on corrections', S.cur.corrErr == null ? '—' : S.cur.corrErr.toFixed(3)]]);
  $('#kev').textContent = Math.round(+$('#ke').value * 100) + '%'; $('#khv').textContent = `halves every ${$('#kh').value} votes`; $('#ksv').textContent = (+$('#ks').value).toFixed(2);
  const up = S.votes.filter(v => v.v > 0).length; $('#m3kv').innerHTML = kv([['Votes', `${S.votes.length} (♥ ${up} · ✕ ${S.votes.length - up})`]]);
}
function sampleNew() {
  const ex = +$('#ke').value, {g} = prefGrid(), pos = Array.from(g).map(v => Math.max(0, v)), tot = pos.reduce((a, b) => a + b, 0); let pt, mode;
  if (Math.random() < ex || tot <= 0) { pt = [Math.random() * 2 - 1, Math.random() * 2 - 1]; mode = tot <= 0 ? 'No votes yet — random exploration' : `Exploring (${Math.round(ex * 100)}% chance)`; }
  else { let r = Math.random() * tot, k = 0; while (r > pos[k]) { r -= pos[k]; k++; } const gx = k % G, gy = Math.floor(k / G); pt = [-1.2 + 2.4 * (gx + Math.random()) / G, 1.2 - 2.4 * (gy + Math.random()) / G]; mode = 'Drawn from the taste landscape'; }
  S.layers.pref = true; buildLayers(); focusOn(pt); showSpot(pt, mode); closePanel('p-ai');
}

// ---------- timeline & collection ----------
function renderTimeline() {
  if (!S.v1) return;
  const vs = [S.v1, ...S.versions];
  $('#vbody').innerHTML = vs.map(v => `<tr><td>v${v.n}${v.n === 1 ? ' (day one)' : ''}</td><td>${v.nCorr}</td><td>${v.wc ? v.wc.toLocaleString('en-US') : '—'}</td><td>${v.testErr.toFixed(3)}</td><td>${v.corrErr == null ? '—' : v.corrErr.toFixed(3)}</td></tr>`).reverse().join('');
  const s = $('#tlsvg'), f = $('#tlfig'), w = f.clientWidth, h = f.clientHeight, pl = 44, pb = 28, pt = 30;
  if (w < 60) return;
  if (vs.length < 2) { s.innerHTML = `<text x="${w / 2}" y="${h / 2}" text-anchor="middle" class="f-mute" font-size="14">Correct a position and retrain to add versions</text>`; return; }
  const ys = vs.flatMap(v => [v.testErr, v.corrErr]).filter(v => v != null), mx = Math.max(...ys) * 1.1 || 1;
  const X = i => pl + (w - pl - 12) * i / (vs.length - 1), Y = v => pt + (h - pt - pb) * (1 - v / mx);
  const path = k => vs.map((v, i) => v[k] == null ? null : [X(i), Y(v[k])]).filter(Boolean).map((p, i) => (i ? 'L' : 'M') + p.join(' ')).join('');
  let g = ''; for (let t = 0; t <= 4; t++) { const v = mx * t / 4; g += `<line x1="${pl}" x2="${w - 12}" y1="${Y(v)}" y2="${Y(v)}" class="s-line"/><text x="${pl - 6}" y="${Y(v) + 4}" text-anchor="end" font-size="12" class="f-mute">${v.toFixed(2)}</text>`; }
  const step = Math.ceil(vs.length / (w < 520 ? 5 : 10));
  vs.forEach((v, i) => { if (i % step === 0 || i === vs.length - 1) g += `<text x="${X(i)}" y="${h - 8}" text-anchor="middle" font-size="12" class="f-mute">v${v.n}</text>`; });
  vs.forEach((v, i) => { g += `<circle cx="${X(i)}" cy="${Y(v.testErr)}" r="3.5" class="f-moss"/>`; if (v.corrErr != null) g += `<circle cx="${X(i)}" cy="${Y(v.corrErr)}" r="3.5" class="f-acc"/>`; });
  s.innerHTML = g + `<path d="${path('testErr')}" fill="none" class="s-moss" stroke-width="2.5"/><path d="${path('corrErr')}" fill="none" class="s-acc" stroke-width="2.5"/>
  <text x="${pl}" y="14" font-size="12" class="f-moss">— perfume error</text><text x="${pl + 110}" y="14" font-size="12" class="f-acc">— correction error</text>`;
}
new ResizeObserver(() => renderTimeline()).observe($('#tlfig'));
function renderCols() {
  const made = [...S.inputs.map(it => ({kind: 'input', id: it.id, t: it.t, name: inTitle(it), sub: it.reading || '', vis: scentSVG({id: it.id, accords: S.acc.map((a, i) => [a, it.feats[i]]).filter(r => r[1] > 0).sort((x, y) => y[1] - x[1]).map(r => r[0]), name: inTitle(it)})})),
    ...madeScents().map(sc => ({kind: 'scent', id: sc.id, t: sc.t, name: sc.name, sub: sc.notes.slice(0, 4).join(', '), vis: scentVis(sc, true)}))].sort((a, b) => b.t - a.t);
  const liked = S.scents.filter(sc => sc.liked).slice().reverse();
  const card = c => `<div class="sc" data-kind="${c.kind}" data-id="${esc(c.id)}">${c.vis}<b>${esc(c.name)}</b><span class="small mute">${c.kind === 'input' ? 'From a feeling · ' : 'From the map · '}${esc(c.sub)}</span></div>`;
  $('#cols').innerHTML = `<h3>Created by you <span class="small mute">${made.length}</span></h3>${made.length ? `<div class="grid">${made.map(card).join('')}</div>` : '<p class="mute small">Nothing yet. Describe a feeling, or click an empty spot and confirm a new scent.</p>'}
  <h3>Liked <span class="small mute">${liked.length}</span></h3>${liked.length ? `<div class="grid">${liked.map(sc => card({kind: 'scent', id: sc.id, name: sc.name, sub: sc.notes.slice(0, 4).join(', '), vis: scentVis(sc, true)})).join('')}</div>` : '<p class="mute small">Press ♥ on a new scent to keep it here.</p>'}`;
}
$('#cols').addEventListener('click', e => {
  if (e.target.closest('a')) return; const c = e.target.closest('.sc'); if (!c) return;
  closePanel('p-me');
  if (c.dataset.kind === 'input') { const it = S.inputs.find(x => x.id === c.dataset.id); if (!it) return; S.layers.input = true; buildLayers(); focusOn(predict(S.cur, it.feats)); showInput(it); }
  else { const sc = S.scents.find(x => x.id === c.dataset.id); if (!sc) return; S.layers.scent = true; buildLayers(); focusOn([sc.x, sc.y]); showScent(sc); }
});

// ---------- storage ----------
const LS = 'mapofscents-state-v1';
function persistLocal() { try { localStorage.setItem(LS, JSON.stringify({inputs: S.inputs, corrs: S.corrs, votes: S.votes, scents: S.scents, versions: S.versions, axes: S.axes.labels})); } catch (e) {} }
function loadLocal() { try { const d = JSON.parse(localStorage.getItem(LS) || 'null'); if (!d) return; S.inputs = d.inputs || []; S.corrs = d.corrs || []; S.votes = d.votes || []; S.scents = d.scents || []; S.versions = d.versions || []; if (d.axes) S.axes.labels = d.axes; if (S.versions.length) S.cur = S.versions[S.versions.length - 1]; } catch (e) {} }
async function save(col, o) { if (!S.ART) { persistLocal(); return; } if (!S.db) return; try { await S.db.collection(col).doc(o.id).set(JSON.parse(JSON.stringify(o))); } catch (e) { console.warn('save', col, e); } }
async function loadAll() {
  const get = async c => { const s = await S.db.collection(c).get(); return s.docs.map(d => ({...d.data()})).sort((a, b) => (a.t || 0) - (b.t || 0)); };
  const [inp, cor, vot, sct, ver, set] = await Promise.all(['inputs', 'corrections', 'votes', 'scents', 'versions', 'settings'].map(get));
  S.inputs = inp; S.corrs = cor; S.votes = vot; S.scents = sct; S.versions = ver.sort((a, b) => a.n - b.n);
  const ax = set.find(x => x.id === 'axes'); if (ax) S.axes.labels = ax.labels;
  if (S.versions.length) S.cur = S.versions[S.versions.length - 1];
}
async function resetAll() {
  if (S.ART && S.db) for (const c of ['inputs', 'corrections', 'votes', 'scents', 'versions']) { try { const s = await S.db.collection(c).get(); for (const d of s.docs) await S.db.collection(c).doc(d.id).delete(); } catch (e) { console.warn(e); } }
  S.inputs = []; S.corrs = []; S.votes = []; S.scents = []; S.versions = []; S.cur = S.v1; if (!S.ART) persistLocal();
  renderStatus(); renderTimeline(); renderCols(); showGuide(); $('#side').hidden = true; draw();
}

// ---------- settings (standalone) ----------
function readCfg() { try { S.cfg = JSON.parse(localStorage.getItem('mapofscents-cfg') || '{}'); } catch (e) { S.cfg = {}; } if (!S.cfg.engine) S.cfg.engine = 'local'; }
function syncApiBox() { $('#apibox').hidden = document.querySelector('input[name=eng]:checked').value !== 'api'; }
function openSettings() { const p = $('#setp'); p.hidden = false; document.querySelector(`input[name=eng][value=${['api', 'siglip'].includes(S.cfg.engine) ? S.cfg.engine : 'local'}]`).checked = true; $('#cfg-ak').value = S.cfg.ak || ''; $('#cfg-uk').value = S.cfg.uk || ''; $('#cfg-model').value = S.cfg.model || ''; syncApiBox(); }
document.querySelectorAll('input[name=eng]').forEach(r => r.addEventListener('change', syncApiBox));
$('#setbtn').onclick = () => { const p = $('#setp'); if (p.hidden) openSettings(); else p.hidden = true; };
$('#cfg-save').onclick = () => {
  const engine = document.querySelector('input[name=eng]:checked').value;
  S.cfg = {engine, ak: $('#cfg-ak').value.trim(), uk: $('#cfg-uk').value.trim(), model: $('#cfg-model').value.trim()};
  try { localStorage.setItem('mapofscents-cfg', JSON.stringify(S.cfg)); } catch (e) {}
  chooseEngine(); $('#cfg-msg').textContent = engine === 'api' && !S.cfg.ak ? 'No key entered — using Local CLIP.' : engine === 'siglip' ? 'Saved. SigLIP downloads on first use (larger than CLIP).' : 'Saved.';
};
$('#cfg-clear').onclick = () => { S.cfg = {engine: 'local'}; try { localStorage.removeItem('mapofscents-cfg'); } catch (e) {} openSettings(); chooseEngine(); $('#cfg-msg').textContent = 'Keys forgotten.'; };
function browserMic() {
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition; if (!SR) return;
  const b = $('#micbtn'); b.hidden = false; let rec = null;
  b.onclick = () => {
    if (rec) { rec.stop(); return; }
    rec = new SR(); rec.lang = 'en-US'; rec.interimResults = false;
    rec.onresult = e => { const t = Array.from(e.results).map(r => r[0].transcript).join(' '); $('#intext').value = ($('#intext').value + ' ' + t).trim(); };
    rec.onend = () => { rec = null; b.textContent = 'Speak'; };
    try { rec.start(); b.textContent = 'Listening… (stop)'; } catch (e) { rec = null; }
  };
}

// ---------- connect ----------
async function connect() {
  for (let i = 0; i < 15 && !(window.claude && window.claude.use); i++) await new Promise(r => setTimeout(r, 100));
  S.ART = !!(window.claude && window.claude.use);
  if (!S.ART) {
    readCfg(); loadLocal(); $('#setbtn').hidden = false; browserMic(); chooseEngine();
    renderTimeline(); renderCols(); draw();
    return;
  }
  renderTimeline(); renderCols();
  claude.use('sample').then(sm => { if (!sm) return; S.eng = claudeEngine((p, o) => sm.json(p, o), async () => !!((await sm.limits().catch(() => ({}))).images), 'Claude'); renderStatus(); }).catch(() => {});
  claude.use('dictation').then(d => { if (!d) return; const b = $('#micbtn'); b.hidden = false; let on = false;
    d.onFinal(({text}) => { $('#intext').value = ($('#intext').value + ' ' + text).trim(); });
    d.onState(({state}) => { on = state === 'listening'; b.textContent = on ? 'Listening… (stop)' : 'Speak'; });
    b.onclick = () => { if (on) d.stop().catch(() => {}); else d.start().catch(() => {}); }; }).catch(() => {});
  try {
    const db = await claude.use('db'); if (!db) return; S.db = db;
    const timer = new Promise((_, rej) => setTimeout(() => rej(new Error('timeout')), 10000));
    await Promise.race([loadAll(), timer]);
    renderStatus(); renderTimeline(); renderCols(); draw();
  } catch (e) { console.warn('db', e); }
}

init().catch(e => { const l = $('#loading'); if (l) l.textContent = 'Could not load the map data: ' + e.message; });
}
