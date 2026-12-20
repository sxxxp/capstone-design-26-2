"use strict";
const $ = (s) => document.querySelector(s);
const audio = $("#audio");
const S = { heat: true, regions: true, f0: true, bw: true, sil: true, hoverBand: null, active: null, stopAt: null, mouse: null };
let R = null, specImg = null, maxPos = 0;

const mel = (hz) => 2595 * Math.log10(1 + hz / 700);
const fmtHz = (hz) => (hz >= 1000 ? (hz / 1000).toFixed(1) + " kHz" : Math.round(hz) + " Hz");
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

/* ───────────── upload ───────────── */
const fileIn = $("#file"), drop = $("#drop");
let pickedFile = null;
function pick(f) {
  if (!f) return;
  pickedFile = f;
  $("#fileLabel").textContent = f.name + "  ·  " + (f.size / 1024).toFixed(0) + " KB";
  $("#analyzeBtn").disabled = false;
  audio.src = URL.createObjectURL(f);
}
fileIn.addEventListener("change", () => pick(fileIn.files[0]));
["dragenter", "dragover"].forEach((e) => drop.addEventListener(e, (ev) => { ev.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((e) => drop.addEventListener(e, () => drop.classList.remove("over")));
drop.addEventListener("drop", (ev) => { ev.preventDefault(); pick(ev.dataTransfer.files[0]); });

function status(msg, kind) {
  const el = $("#status");
  if (!msg) { el.hidden = true; return; }
  el.hidden = false;
  el.className = "status" + (kind === "err" ? " err" : "");
  el.innerHTML = (kind === "busy" ? '<span class="spin"></span>' : "") + msg;
}

$("#upload").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  if (!pickedFile) return;
  $("#analyzeBtn").disabled = true;
  // 서버가 보내는 실제 진행 단계(NDJSON)를 그대로 표시. 경과 시간만 1초마다 갱신
  const t0 = Date.now();
  let cur = { label: "업로드 중", frac: null };
  const show = () => {
    const sec = Math.round((Date.now() - t0) / 1000);
    const pct = cur.frac != null ? ` ${Math.round(cur.frac * 100)}%` : "";
    status(`${esc(cur.label)}${pct} … <span class="mono" style="opacity:.6">${sec}s</span>`, "busy");
  };
  show();
  const timer = setInterval(show, 1000);
  try {
    const fd = new FormData();
    fd.append("file", pickedFile);
    const res = await fetch("/api/analyze_stream", { method: "POST", body: fd });
    if (!res.ok) {
      const e = await res.json().catch(() => ({ detail: res.statusText }));
      throw new Error(e.detail || res.statusText);
    }
    const reader = res.body.getReader();
    const dec = new TextDecoder();
    let buf = "", result = null;
    for (;;) {
      const { value, done } = await reader.read();
      if (value) buf += dec.decode(value, { stream: true });
      let nl;
      while ((nl = buf.indexOf("\n")) >= 0) {
        const line = buf.slice(0, nl).trim();
        buf = buf.slice(nl + 1);
        if (!line) continue;
        const m = JSON.parse(line);
        if (m.type === "progress") { cur = m; show(); }
        else if (m.type === "error") throw new Error(m.detail);
        else if (m.type === "result") result = m.result;
      }
      if (done) break;
    }
    if (!result) throw new Error("서버 응답이 중간에 끊겼습니다");
    R = result;
    status(null);
    render();
  } catch (e) {
    status("분석 실패: " + esc(e.message), "err");
  } finally {
    clearInterval(timer);
    $("#analyzeBtn").disabled = false;
  }
});

/* ───────────── render ───────────── */
// 기여도 단위 라벨 (서버 OCCLUSION_SCORE: logit → Δlogit, prob → Δp)
const DL = () => (R && R.occlusion && R.occlusion.score_label) || "Δp";

function render() {
  $("#report").hidden = false;
  const occ = R.occlusion;
  maxPos = Math.max(1e-9, ...occ.matrix.flat().map((v) => Math.abs(v)));
  document.querySelectorAll(".dl").forEach((el) => (el.textContent = DL()));
  renderVerdict();
  buildSpecImage();
  layout();
  renderBands();
  renderRegions();
  renderCues();
  renderExplain();
}

function renderVerdict() {
  const p = R.overall.p_fake;
  $("#pFake").textContent = (p * 100).toFixed(1) + "%";
  $("#pFake").style.color = p >= 0.7 ? "var(--fake)" : p >= 0.4 ? "var(--warn)" : "var(--real)";
  $("#gMarker").style.left = (p * 100).toFixed(1) + "%";
  const pa = R.overall.partial || {};
  $("#verdictLabel").textContent = R.overall.verdict;
  $("#verdictLabel").style.color = pa.suspected ? "var(--warn)" : $("#pFake").style.color;
  // 일부 구간 합성 의심: 전체 평균과 별개 판정 (최대 창이 나머지보다 두드러지게 fake 쪽)
  $("#partialNote").innerHTML = pa.suspected
    ? `${pa.window[0]}–${pa.window[1]}초 구간만 두드러지게 합성 쪽(P(fake) ${pa.p_fake.toFixed(3)}, 나머지 중앙값 ${pa.median_p_fake.toFixed(3)}). 전체 평균은 짧은 합성 구간을 묻어 버리므로 따로 표시합니다.`
    : "";
  $("#models").innerHTML = Object.entries(R.overall.per_model)
    .map(([k, v]) => `<li>${esc(k)} → <span>${v.toFixed(3)}</span></li>`).join("");
  const m = R.meta, t = m.timings_sec || {};
  const rows = [
    ["파일", m.filename || "-"], ["길이", m.duration.toFixed(2) + " s"], ["원본 SR", m.sr + " Hz"],
    ["집계", `${R.overall.aggregation || "-"} (${R.overall.n_windows || 1}개 창)`],
    ["최대 창 P(fake)", (R.overall.p_fake_max_window ?? p).toFixed(3)],
    ...(pa.contrast != null ? [["최대 창 튐 (logit)", `${pa.contrast} (기준 ${pa.min_contrast ?? "꺼짐"})`]] : []),
    ["모델 입력", R.occlusion.context_sec + " s" +
      (R.occlusion.tiled_short_input ? " (짧아서 반복)" : R.occlusion.padded_short_input ? " (짧아서 0 패딩)" : "") +
      (R.occlusion.input_norm === "layer_norm" ? ", 파형 정규화" : "")],
    ["forward 수", R.occlusion.n_forward], ["occlusion", R.occlusion.mode],
    ...(R.occlusion.mask_agreement != null ? [["마스킹 일치율", (R.occlusion.mask_agreement * 100).toFixed(0) + "%"]] : []),
    ["소요", Object.values(t).reduce((a, b) => a + b, 0).toFixed(1) + " s"],
  ];
  $("#meta").innerHTML = rows.map(([a, b]) => `<dt>${a}</dt><dd>${esc(b)}</dd>`).join("");
}

function buildSpecImage() {
  const sp = R.spectrogram;
  const bin = atob(sp.data_b64);
  const c = document.createElement("canvas");
  c.width = sp.n_cols; c.height = sp.n_rows;
  const ctx = c.getContext("2d");
  const img = ctx.createImageData(sp.n_cols, sp.n_rows);
  const lut = makeLUT([[0, "#04060a"], [0.3, "#0d2230"], [0.55, "#1b5566"], [0.75, "#3f9aa0"], [0.9, "#a6ddd4"], [1, "#f4fffb"]]);
  for (let r = 0; r < sp.n_rows; r++) {
    const py = sp.n_rows - 1 - r;
    for (let col = 0; col < sp.n_cols; col++) {
      const v = bin.charCodeAt(r * sp.n_cols + col);
      const o = (py * sp.n_cols + col) * 4;
      img.data[o] = lut[v * 3]; img.data[o + 1] = lut[v * 3 + 1]; img.data[o + 2] = lut[v * 3 + 2]; img.data[o + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  specImg = c;
}

function makeLUT(stops) {
  const hex = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
  const out = new Uint8Array(256 * 3);
  for (let i = 0; i < 256; i++) {
    const x = i / 255;
    let k = 0;
    while (k < stops.length - 2 && x > stops[k + 1][0]) k++;
    const [x0, c0] = stops[k], [x1, c1] = stops[k + 1];
    const t = Math.min(1, Math.max(0, (x - x0) / (x1 - x0)));
    const a = hex(c0), b = hex(c1);
    for (let j = 0; j < 3; j++) out[i * 3 + j] = Math.round(a[j] + (b[j] - a[j]) * t);
  }
  return out;
}

/* geometry */
const G = { W: 0, H: 0, TH: 0, dpr: 1 };
const X = (t) => (t / R.meta.duration) * G.W;
const T = (x) => (x / G.W) * R.meta.duration;
const Y = (hz) => G.H * (1 - mel(Math.max(0, hz)) / mel(R.spectrogram.fmax));
const HZ = (y) => 700 * (Math.pow(10, ((1 - y / G.H) * mel(R.spectrogram.fmax)) / 2595) - 1);

function setupCanvas(cv, w, h) {
  cv.width = Math.round(w * G.dpr); cv.height = Math.round(h * G.dpr);
  const ctx = cv.getContext("2d");
  ctx.setTransform(G.dpr, 0, 0, G.dpr, 0, 0);
  return ctx;
}

function layout() {
  if (!R) return;
  const st = $("#stage");
  G.dpr = window.devicePixelRatio || 1;
  G.W = st.clientWidth; G.H = st.clientHeight;
  G.TH = $("#curve").parentElement.clientHeight;
  drawSpec(); drawOverlay(); drawCurve(); drawAxes(); renderWords(); drawCursor();
}
window.addEventListener("resize", () => layout());

function drawSpec() {
  const ctx = setupCanvas($("#spec"), G.W, G.H);
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(specImg, 0, 0, G.W, G.H);
}

function drawOverlay() {
  const ctx = setupCanvas($("#overlay"), G.W, G.H);
  const occ = R.occlusion, fmax = R.spectrogram.fmax;
  // 모델 입력(16 kHz) 범위 밖
  const top8 = occ.bands[occ.bands.length - 1][1];
  if (fmax > top8 + 1) {
    const y8 = Y(top8);
    ctx.fillStyle = "rgba(10,12,15,0.45)";
    ctx.fillRect(0, 0, G.W, y8);
    ctx.strokeStyle = "rgba(255,255,255,0.25)"; ctx.setLineDash([3, 4]);
    ctx.beginPath(); ctx.moveTo(0, y8); ctx.lineTo(G.W, y8); ctx.stroke(); ctx.setLineDash([]);
    ctx.fillStyle = "rgba(220,230,240,0.55)"; ctx.font = "10px " + getComputedStyle(document.body).getPropertyValue("--mono");
    ctx.fillText(`모델 입력 범위 밖 (>${top8 / 1000} kHz) — 기여도 없음 · 대역폭/절벽 단서만 해당`, 8, Math.max(12, y8 - 6));
  }
  if (S.heat) {
    occ.matrix.forEach((row, bi) => {
      const [lo, hi] = occ.bands[bi];
      const y0 = Y(hi), y1 = Y(lo);
      row.forEach((v, ti) => {
        if (Math.abs(v) < 1e-6) return;
        const [t0, t1] = occ.time_edges[ti];
        const a = Math.pow(Math.min(1, Math.abs(v) / maxPos), 0.75);
        ctx.fillStyle = v > 0 ? `rgba(255,60,80,${(0.7 * a).toFixed(3)})` : `rgba(80,150,255,${(0.45 * a).toFixed(3)})`;
        ctx.fillRect(X(t0), y0, X(t1) - X(t0) + 0.5, y1 - y0);
      });
    });
  }
  if (S.hoverBand !== null) {
    const [lo, hi] = occ.bands[S.hoverBand];
    ctx.strokeStyle = "rgba(255,255,255,0.8)"; ctx.lineWidth = 1;
    ctx.strokeRect(0.5, Y(hi), G.W - 1, Y(lo) - Y(hi));
  }
  if (S.sil) {
    (R.tracks.digital_silence || []).forEach(([a, b]) => {
      ctx.fillStyle = "rgba(177,140,255,0.10)"; ctx.fillRect(X(a), 0, X(b) - X(a), G.H);
      ctx.fillStyle = "rgba(177,140,255,0.85)"; ctx.fillRect(X(a), G.H - 5, X(b) - X(a), 5);
    });
  }
  if (S.bw && R.tracks.bandwidth && R.tracks.bandwidth.length) {
    ctx.strokeStyle = "rgba(255,255,255,0.9)"; ctx.lineWidth = 1.5; ctx.setLineDash([5, 4]);
    ctx.beginPath();
    R.tracks.bandwidth.forEach((p, i) => { const x = X(p.t), y = Y(p.bw_hz); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
    ctx.stroke(); ctx.setLineDash([]);
  }
  if (S.f0) {
    const f = R.tracks.f0;
    ctx.strokeStyle = "rgba(255,209,102,0.95)"; ctx.lineWidth = 1.6;
    ctx.beginPath();
    let pen = false;
    f.t.forEach((t, i) => {
      const hz = f.hz[i];
      if (hz == null) { pen = false; return; }
      const x = X(t), y = Y(hz);
      pen ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
      pen = true;
    });
    ctx.stroke();
  }
  if (S.regions) {
    ctx.font = "bold 11px " + getComputedStyle(document.body).getPropertyValue("--mono");
    R.regions.forEach((r) => {
      const x0 = X(r.t_start), x1 = X(r.t_end), y0 = Y(r.f_hi), y1 = Y(r.f_lo);
      const act = S.active === r.id;
      ctx.strokeStyle = act ? "#fff" : "#ff4d5e"; ctx.lineWidth = act ? 2.5 : 1.6;
      ctx.strokeRect(x0 + 1, y0 + 1, x1 - x0 - 2, y1 - y0 - 2);
      const tw = ctx.measureText(r.id).width + 8;
      ctx.fillStyle = act ? "#fff" : "#ff4d5e";
      ctx.fillRect(x0 + 1, y0 + 1, tw, 15);
      ctx.fillStyle = act ? "#000" : "#fff";
      ctx.fillText(r.id, x0 + 5, y0 + 12);
    });
  }
}

function drawCurve() {
  const ctx = setupCanvas($("#curve"), G.W, G.TH);
  const H = G.TH, top = 6, ch = H * 0.62, barBase = H - 4, barH = H * 0.26;
  ctx.strokeStyle = "rgba(255,255,255,0.08)";
  [0, 0.5, 1].forEach((v) => { const y = top + ch * (1 - v); ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(G.W, y); ctx.stroke(); });
  ctx.setLineDash([3, 3]); ctx.strokeStyle = "rgba(255,181,71,0.5)";
  ctx.beginPath(); ctx.moveTo(0, top + ch * 0.5); ctx.lineTo(G.W, top + ch * 0.5); ctx.stroke(); ctx.setLineDash([]);
  const c = R.local_curve;
  if (c.length) {
    const pts = c.map((p) => [X(p.center), top + ch * (1 - p.p_fake)]);
    const grad = ctx.createLinearGradient(0, top, 0, top + ch);
    grad.addColorStop(0, "rgba(255,77,94,0.45)"); grad.addColorStop(1, "rgba(63,208,168,0.05)");
    ctx.fillStyle = grad;
    ctx.beginPath(); ctx.moveTo(pts[0][0], top + ch);
    pts.forEach(([x, y]) => ctx.lineTo(x, y));
    ctx.lineTo(pts[pts.length - 1][0], top + ch); ctx.closePath(); ctx.fill();
    ctx.strokeStyle = "#ff8a95"; ctx.lineWidth = 1.6;
    ctx.beginPath(); pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); ctx.stroke();
    ctx.fillStyle = "#fff"; pts.forEach(([x, y]) => { ctx.beginPath(); ctx.arc(x, y, 2, 0, 7); ctx.fill(); });
  }
  // 최소 스케일(Δp 0.05 · Δlogit 0.2): 미미한 기여가 정규화로 과장되지 않게
  const floor = R.occlusion.score === "logit" ? 0.2 : 0.05;
  const ti = R.occlusion.time_importance, mx = Math.max(floor, ...ti.map(Math.abs));
  ti.forEach((v, i) => {
    const [t0, t1] = R.occlusion.time_edges[i];
    const h = (Math.abs(v) / mx) * barH;
    ctx.fillStyle = v >= 0 ? "rgba(255,77,94,0.85)" : "rgba(90,162,255,0.7)";
    ctx.fillRect(X(t0) + 1, barBase - h, X(t1) - X(t0) - 2, h);
  });
  ctx.fillStyle = "rgba(255,255,255,0.35)"; ctx.font = "10px sans-serif";
  ctx.fillText("1.0", 4, top + 9); ctx.fillText("0.5", 4, top + ch * 0.5 - 2);
}

function drawAxes() {
  const fmax = R.spectrogram.fmax;
  $("#yaxis").innerHTML = [100, 250, 500, 1000, 2000, 4000, 8000, 16000]
    .filter((h) => h < fmax * 0.98)
    .map((h) => `<span style="top:${Y(h)}px">${h >= 1000 ? h / 1000 + "k" : h}</span>`).join("");
  const d = R.meta.duration, step = d > 12 ? 2 : d > 5 ? 1 : 0.5;
  let s = "";
  for (let t = 0; t <= d + 1e-6; t += step) s += `<span style="left:${X(t)}px">${t.toFixed(step < 1 ? 1 : 0)}s</span>`;
  $("#xaxis").innerHTML = s;
}

function cellValueAt(t, hz) {
  const occ = R.occlusion;
  const ti = occ.time_edges.findIndex(([a, b]) => t >= a && t < b);
  const bi = occ.bands.findIndex(([lo, hi]) => hz >= lo && hz < hi);
  if (ti < 0 || bi < 0) return null;
  return { v: occ.matrix[bi][ti], band: occ.bands[bi], meaning: occ.band_meaning[bi] };
}

function renderWords() {
  const box = $("#words");
  const tr = R.transcript;
  if (!tr || !tr.words || !tr.words.length) {
    box.innerHTML = `<span class="none">전사 없음 (ASR 꺼짐 또는 실패)</span>`;
    return;
  }
  const occ = R.occlusion;
  box.innerHTML = tr.words.map((w, i) => {
    let m = 0;
    occ.time_edges.forEach(([a, b], ti) => {
      if (b > w.start && a < w.end) occ.matrix.forEach((row) => { m = Math.max(m, row[ti]); });
    });
    const a = Math.min(1, Math.max(0, m) / maxPos);
    const x0 = X(w.start), x1 = X(w.end);
    return `<span data-i="${i}" style="left:${x0}px;width:${Math.max(14, x1 - x0)}px;background:rgba(255,60,80,${(0.75 * a).toFixed(2)})" title="${esc(w.text)} ${w.start}–${w.end}s · max ${DL()} ${m.toFixed(3)}">${esc(w.text)}</span>`;
  }).join("");
  box.querySelectorAll("span[data-i]").forEach((el) => el.addEventListener("click", () => {
    const w = tr.words[+el.dataset.i];
    playRange(w.start, w.end);
  }));
}

/* ───────────── side panels ───────────── */
function renderBands() {
  const bs = [...R.band_summary].reverse();
  const mx = Math.max(1e-9, ...bs.map((b) => b.share));
  $("#bands").innerHTML = bs.map((b) => {
    const bi = R.occlusion.bands.findIndex(([lo]) => lo === b.f_lo);
    return `<div class="band" data-bi="${bi}">
      <div class="hz">${fmtHz(b.f_lo)}–${fmtHz(b.f_hi)}</div>
      <div class="barwrap"><div class="bar"><i style="width:${(b.share / mx) * 100}%"></i></div><div class="m">${esc(b.meaning)}</div></div>
      <div class="v">${(b.share * 100).toFixed(0)}%</div></div>`;
  }).join("");
  document.querySelectorAll(".band").forEach((el) => {
    el.addEventListener("mouseenter", () => { S.hoverBand = +el.dataset.bi; drawOverlay(); });
    el.addEventListener("mouseleave", () => { S.hoverBand = null; drawOverlay(); });
  });
}

function renderRegions() {
  if (!R.regions.length) {
    const o = R.occlusion;
    $("#regions").innerHTML = o.regions_suppressed
      ? `<div class="empty">모든 창의 fake 확률이 ${o.regions_min_p_fake}보다 낮아(최대 ${(R.overall.p_fake_max_window ?? 0).toFixed(3)}) 의심 영역을 표시하지 않습니다. 히트맵의 빨간 칸은 판단 근거가 아니라 상대적으로 덜 실제 같은 곳입니다.</div>`
      : `<div class="empty">가렸을 때 fake 판단이 의미 있게 약해지는 영역이 없습니다.</div>`;
    return;
  }
  const H = { f0: 0.35 };
  const o = R.occlusion || {};
  // 실제 쪽 판정이지만 한 시간 칸만 튀어 약한 근거로 남긴 경우
  const peakNote = o.regions_local_peak
    ? `<div class="empty">모든 창의 fake 확률은 ${o.regions_min_p_fake}보다 낮지만(최대 ${(R.overall.p_fake_max_window ?? 0).toFixed(3)}), ${o.peak_time[0]}–${o.peak_time[1]}초 칸만 크게 튀어(Δlogit ${o.peak_delta}) 그 구간을 <b>부분 합성 가능성(약한 근거)</b>으로 표시합니다.</div>`
    : "";
  // 설명문과 같은 해석 문장 (explanation.evidence.findings.region_readings)
  const reading = (R.explanation && R.explanation.evidence && R.explanation.evidence.findings || {}).region_readings || {};
  $("#regions").innerHTML = peakNote + R.regions.map((r) => {
    const l = r.local || {};
    const chips = [];
    if (l.bandwidth_hz != null) chips.push(`<span class="chip">대역폭 ${fmtHz(l.bandwidth_hz)}</span>`);
    if (l.f0_micro_var_pct != null) chips.push(`<span class="chip ${l.f0_micro_var_pct < H.f0 ? "bad" : ""}">F0 미세변동 ${l.f0_micro_var_pct}%</span>`);
    if (l.voiced_ratio != null) chips.push(`<span class="chip">유성 ${(l.voiced_ratio * 100).toFixed(0)}%</span>`);
    if (l.digital_silence_ratio) chips.push(`<span class="chip ${l.digital_silence_ratio > 0.2 ? "bad" : ""}">디지털 무음 ${(l.digital_silence_ratio * 100).toFixed(0)}%</span>`);
    return `<div class="region" data-id="${r.id}">
      <div class="rid">${r.id}</div>
      <div>
        <div class="h">${r.t_start.toFixed(2)}–${r.t_end.toFixed(2)} s · ${fmtHz(r.f_lo)}–${fmtHz(r.f_hi)} · ${DL()} <b>${r.delta_p_max.toFixed(3)}</b></div>
        <div class="bm">${esc(r.band_meaning)}</div>
        ${reading[r.id] ? `<div class="rd">${esc(reading[r.id])}</div>` : ""}
        ${r.words && r.words.length ? `<div class="w">발화 <q>${esc(r.words.join(" "))}</q></div>` : ""}
        <div class="loc">${chips.join("")}</div>
      </div>
      <button class="pb" title="이 구간 재생">▶</button>
    </div>`;
  }).join("");
  document.querySelectorAll(".region").forEach((el) => el.addEventListener("click", () => focusRegion(el.dataset.id, true)));
}

function renderCues() {
  const lbl = { suspicious: "의심", normal: "정상", "n/a": "측정불가" };
  $("#cues").innerHTML = R.cues.map((c) => {
    const ex = c.extra ? Object.entries(c.extra).map(([k, v]) => `${k}=${v}`).join(" · ") : "";
    const pct = c.ref_percentile != null ? ` · 실제 음성 대비 ${c.ref_percentile}백분위` : "";
    return `<div class="cue ${c.flag === "suspicious" ? "suspicious" : ""}">
      <div class="top2"><span class="n">${esc(c.name)}</span><span class="flag ${c.flag === "n/a" ? "na" : c.flag}">${lbl[c.flag] || c.flag}</span></div>
      <div class="val">${c.value == null ? "–" : c.value}<small>${c.value == null ? "" : esc(c.unit)}</small></div>
      ${c.reference ? `<div class="ref">${esc(c.reference)}${pct}</div>` : ""}
      ${ex ? `<div class="ex">${esc(ex)}</div>` : ""}
      <div class="d">${esc(c.detail || "")}</div></div>`;
  }).join("");
}

function renderExplain() {
  const ex = R.explanation;
  const heads = ["결론:", "모델이 본 곳:", "교차 확인:", "한계:"];
  const bad = new Set(ex.grounding.ungrounded_numbers);
  const html = ex.text.split("\n").map((line) => {
    const t = line.trim();
    if (!t) return "";
    const h = heads.find((x) => t.startsWith(x.replace(":", "")) && t.length <= x.length + 1);
    if (h) return `<h4>${esc(h.replace(":", ""))}</h4>`;
    let s = esc(t);
    if (bad.size) s = s.replace(/(?<![\w.])(\d+(?:\.\d+)?)/g, (m) => (bad.has(m) ? `<span class="ungrounded" title="evidence에 없는 수치">${m}</span>` : m));
    s = s.replace(/\[(R\d+)\]/g, (_, id) => `<button class="rchip" data-id="${id}">${id}</button>`);
    return `<p>${s}</p>`;
  }).join("");
  $("#explainText").innerHTML = html;
  $("#explainText").querySelectorAll(".rchip").forEach((b) => b.addEventListener("click", () => focusRegion(b.dataset.id, true)));
  $("#explainSrc").textContent = `${ex.backend} · ${ex.model}`;
  $("#ground").innerHTML = ex.grounding.ok
    ? `<span class="ok">✓ 수치 검증 통과 — 설명에 나온 모든 숫자가 측정 근거에 존재</span>`
    : `<span class="bad">⚠ 근거에 없는 수치 ${ex.grounding.ungrounded_numbers.length}개 (노란 표시) — LLM 환각 가능</span>`;
  if (ex.errors && ex.errors.length) $("#ground").innerHTML += `<div style="color:var(--faint);margin-top:4px">fallback: ${esc(ex.errors.join(" | "))}</div>`;
  $("#evidence").textContent = JSON.stringify(ex.evidence, null, 2);
}

/* ───────────── playback & interaction ───────────── */
function focusRegion(id, play) {
  const r = R.regions.find((x) => x.id === id);
  if (!r) return;
  S.active = id;
  document.querySelectorAll(".region").forEach((el) => el.classList.toggle("active", el.dataset.id === id));
  drawOverlay();
  $("#stage").scrollIntoView({ behavior: "smooth", block: "center" });
  if (play) playRange(r.t_start, r.t_end);
}

function playRange(a, b) {
  if (!audio.src) return;
  audio.currentTime = Math.max(0, a - 0.05);
  S.stopAt = b + 0.05;
  audio.play();
}

$("#playBtn").addEventListener("click", () => {
  if (!audio.src) return;
  S.stopAt = null;
  audio.paused ? audio.play() : audio.pause();
});
audio.addEventListener("play", () => { $("#playBtn").textContent = "❚❚"; tick(); });
audio.addEventListener("pause", () => { $("#playBtn").textContent = "▶"; drawCursor(); });

function tick() {
  if (S.stopAt != null && audio.currentTime >= S.stopAt) { audio.pause(); S.stopAt = null; }
  drawCursor();
  if (!audio.paused) requestAnimationFrame(tick);
}

function drawCursor() {
  if (!R) return;
  const t = audio.currentTime || 0;
  $("#timeLbl").textContent = `${t.toFixed(2)} / ${R.meta.duration.toFixed(2)} s`;
  [["#cursor", G.H], ["#curveCursor", G.TH]].forEach(([sel, h]) => {
    const ctx = setupCanvas($(sel), G.W, h);
    if (sel === "#cursor" && S.mouse) {
      ctx.strokeStyle = "rgba(255,255,255,0.25)"; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(S.mouse.x, 0); ctx.lineTo(S.mouse.x, h); ctx.moveTo(0, S.mouse.y); ctx.lineTo(G.W, S.mouse.y); ctx.stroke();
    }
    if (t > 0) {
      ctx.strokeStyle = "#fff"; ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.moveTo(X(t), 0); ctx.lineTo(X(t), h); ctx.stroke();
    }
  });
}

const stage = $("#stage"), tip = $("#tip");
stage.addEventListener("mousemove", (ev) => {
  if (!R) return;
  const rc = stage.getBoundingClientRect();
  const x = ev.clientX - rc.left, y = ev.clientY - rc.top;
  S.mouse = { x, y };
  const t = T(x), hz = HZ(y);
  const cell = cellValueAt(t, hz);
  const lc = R.local_curve.reduce((a, b) => (Math.abs(b.center - t) < Math.abs(a.center - t) ? b : a), R.local_curve[0]);
  let f0 = null;
  const f = R.tracks.f0;
  for (let i = 0; i < f.t.length; i++) if (Math.abs(f.t[i] - t) < 0.015) { f0 = f.hz[i]; break; }
  tip.hidden = false;
  tip.innerHTML = `${t.toFixed(2)} s · ${fmtHz(hz)}<br>` +
    (cell ? `셀 ${DL()} <b>${cell.v.toFixed(4)}</b> <span style="color:var(--faint)">(${fmtHz(cell.band[0])}–${fmtHz(cell.band[1])})</span><br>` : `<span style="color:var(--faint)">모델 입력 범위 밖</span><br>`) +
    (lc ? `창 P(fake) ${lc.p_fake.toFixed(3)}` : "") + (f0 ? ` · F0 ${f0} Hz` : "");
  const tw = tip.offsetWidth;
  tip.style.left = (x + 14 + tw > G.W ? x - tw - 14 : x + 14) + "px";
  tip.style.top = Math.min(G.H - 70, y + 12) + "px";
  drawCursor();
});
stage.addEventListener("mouseleave", () => { tip.hidden = true; S.mouse = null; drawCursor(); });
stage.addEventListener("click", (ev) => {
  if (!R) return;
  const rc = stage.getBoundingClientRect();
  const x = ev.clientX - rc.left, y = ev.clientY - rc.top;
  const t = T(x), hz = HZ(y);
  const hit = S.regions && R.regions.find((r) => t >= r.t_start && t < r.t_end && hz >= r.f_lo && hz < r.f_hi);
  if (hit) return focusRegion(hit.id, true);
  if (!audio.src) return;
  S.stopAt = null;
  audio.currentTime = t;
  audio.play();
});

document.querySelectorAll(".toggles input").forEach((cb) => cb.addEventListener("change", () => {
  S[cb.dataset.layer] = cb.checked;
  drawOverlay();
}));

/* 데모 모드: build_demo.py 가 window.DEMO 를 주입 */
if (window.DEMO) {
  R = window.DEMO.result;
  audio.src = window.DEMO.audio;
  $("#fileLabel").textContent = "데모: " + R.meta.filename;
  requestAnimationFrame(render);
}
