// TL;DR: Steuerung der Präsentation: Schritte, Tasten (Pfeile, Leertaste, B, F, O, P, H), URL-Hash
// (#12, #12.1), Overlay, Übersicht, Backup-Folien, Lite-Modus (?lite=1), Sprecherfenster, Export-Hooks.
(function () {
  'use strict';
  const params = new URLSearchParams(location.search);
  if (params.get('speaker') === '1') return; // Sprecheransicht: siehe speaker.js
  const LITE = params.get('lite') === '1';
  const CAPTURE = params.has('capture');
  const NOOVERLAY = params.has('nooverlay');
  const REDUCED = window.matchMedia('(prefers-reduced-motion: reduce)').matches || params.has('still');
  const STILL = REDUCED || CAPTURE;

  const { stations } = window.PresStations;
  const flat = [];
  stations.forEach((s, si) => {
    for (let k = 0; k < s.steps; k++) flat.push({ si, k });
  });
  // Hauptteil und Backup: Backup-Folien zählen nicht in Seitenzahl, Fortschritt und Zeitplan
  const mainCount = stations.filter((s) => !s.backup).length;
  const mainSteps = flat.filter((f) => !stations[f.si].backup).length;
  const label = (si) => (stations[si].backup ? 'B' + (si - mainCount + 1) : String(si + 1).padStart(2, '0'));

  const $ = (id) => document.getElementById(id);
  const stage = $('stage'), slide = $('slide'), source = $('source'), pageno = $('pageno');
  const bar = $('progress').firstElementChild;
  document.body.classList.toggle('lite', LITE);
  document.body.classList.toggle('reduced', REDUCED);
  document.body.classList.toggle('nooverlay', NOOVERLAY);
  document.body.classList.toggle('capture', CAPTURE);

  let cur = -1, curStation = -1, enteredAt = 0, black = false, worldOk = false;
  let speaker = null;

  // ---------- Skalierung auf 1920×1080 ----------
  function layout() {
    const s = Math.min(window.innerWidth / 1920, window.innerHeight / 1080);
    stage.style.transform = `translate(${(window.innerWidth - 1920 * s) / 2}px, ${(window.innerHeight - 1080 * s) / 2}px) scale(${s})`;
    if (worldOk) {
      const pr = Math.min(1.5, s * (window.devicePixelRatio || 1));
      PresWorld.resize(Math.max(0.5, pr));
    }
  }
  window.addEventListener('resize', layout);

  // ---------- Navigation ----------
  function parseHash() {
    const m = /^#(\d+)(?:\.(\d+))?/.exec(location.hash);
    if (!m) return 0;
    const si = Math.max(0, Math.min(stations.length - 1, +m[1] - 1));
    const k = Math.min(stations[si].steps - 1, +(m[2] || 0));
    return flat.findIndex((f) => f.si === si && f.k === k);
  }

  function hashOf(i) {
    const f = flat[i];
    return '#' + (f.si + 1) + (f.k ? '.' + f.k : '');
  }

  function go(i, opts) {
    opts = opts || {};
    i = Math.max(0, Math.min(flat.length - 1, i));
    if (i === cur && !opts.force) return;
    const prev = cur;
    cur = i;
    const { si, k } = flat[i];
    const st = stations[si];
    const stationChanged = si !== curStation;
    curStation = si;
    enteredAt = performance.now();
    history.replaceState(null, '', location.pathname + location.search + hashOf(i));

    // Overlay
    const render = () => {
      slide.className = 'slide layout-' + (st.layout || 'default') + ' st-' + st.id + (stationChanged ? ' first' : '');
      slide.innerHTML = `<div class="kicker"><span class="num">${label(si)}</span>${st.kicker}</div>` + st.html(k);
      source.textContent = st.source ? 'Quelle: ' + st.source : '';
      bindInteractive();
      drawEdges();
      drawBlobs();
      playVideos();
      if (stationChanged) countUp();
      if (stationChanged) {
        slide.classList.add('enter');
        void slide.offsetWidth;
        slide.classList.remove('enter');
      }
    };
    if (stationChanged && prev >= 0 && !CAPTURE) {
      slide.classList.add('leave');
      setTimeout(render, REDUCED ? 120 : 220);
    } else render();
    pageno.textContent = st.backup ? `Backup ${label(si)}` : `${si + 1} / ${mainCount}`;
    bar.style.width = Math.min(1, (i + 1) / mainSteps) * 100 + '%';
    markOverview();

    // 3D
    const state = st.state(k);
    if (LITE) showLite(si, k);
    else if (worldOk) {
      const jump = opts.instant || prev < 0;
      if (REDUCED && !jump && stationChanged) {
        // Überblenden statt Kamerafahrt
        const veil = $('veil');
        veil.classList.add('on');
        setTimeout(() => {
          PresWorld.apply(state, true);
          veil.classList.remove('on');
        }, 260);
      } else PresWorld.apply(state, jump || REDUCED);
    }
    notifySpeaker();
  }

  const next = () => go(cur + 1);
  const prev = () => go(cur - 1);

  // ---------- Lite: statische Renderbilder ----------
  let liteFront = 'liteA';
  function showLite(si, k) {
    const src = `assets/lite/s${String(si + 1).padStart(2, '0')}-${k}.jpg`;
    const back = liteFront === 'liteA' ? 'liteB' : 'liteA';
    const im = $(back);
    im.onload = () => {
      im.classList.add('on');
      $(liteFront).classList.remove('on');
      liteFront = back;
    };
    im.onerror = () => {
      // Kein Standbild vorhanden: beim vorherigen Bild bleiben (oder dunkler Hintergrund)
      if (!$(liteFront).getAttribute('src')) $(liteFront).classList.remove('on');
    };
    im.src = src;
  }

  // ---------- Zahlen hochzählen (nicht im Export) ----------
  function countUp() {
    if (CAPTURE || REDUCED) return;
    slide.querySelectorAll('[data-count]').forEach((el) => {
      const to = +el.dataset.count, t0 = performance.now(), dur = 1400;
      const fmt = (v) => String(Math.round(v)).replace(/\B(?=(\d{3})+(?!\d))/g, ' ');
      const step = (now) => {
        const u = Math.min(1, (now - t0) / dur);
        el.textContent = fmt(to * (1 - Math.pow(1 - u, 3)));
        if (u < 1 && el.isConnected) requestAnimationFrame(step);
      };
      el.textContent = '0';
      requestAnimationFrame(step);
    });
  }

  // ---------- Kantenbild (Station Cosmos): Sobel-Filter auf ein eingebettetes Bild ----------
  const edgeCache = {};
  function drawEdges() {
    slide.querySelectorAll('canvas[data-edges]').forEach((cv) => {
      const key = cv.dataset.edges, W = cv.width, H = cv.height, g = cv.getContext('2d');
      if (edgeCache[key]) return g.putImageData(edgeCache[key], 0, 0);
      const im = new Image();
      im.onload = () => {
        g.drawImage(im, 0, 0, W, H);
        const src = g.getImageData(0, 0, W, H), d = src.data, out = g.createImageData(W, H);
        const L = (x, y) => { const i = (y * W + x) * 4; return 0.3 * d[i] + 0.59 * d[i + 1] + 0.11 * d[i + 2]; };
        for (let y = 1; y < H - 1; y++) for (let x = 1; x < W - 1; x++) {
          const gx = L(x + 1, y - 1) + 2 * L(x + 1, y) + L(x + 1, y + 1) - L(x - 1, y - 1) - 2 * L(x - 1, y) - L(x - 1, y + 1);
          const gy = L(x - 1, y + 1) + 2 * L(x, y + 1) + L(x + 1, y + 1) - L(x - 1, y - 1) - 2 * L(x, y - 1) - L(x + 1, y - 1);
          const m = Math.min(255, Math.hypot(gx, gy) * 1.4), o = (y * W + x) * 4;
          out.data[o] = m * 0.55; out.data[o + 1] = m * 0.9; out.data[o + 2] = m; out.data[o + 3] = 255;
        }
        edgeCache[key] = out;
        g.putImageData(out, 0, 0);
      };
      im.src = (window.PRES_IMAGES || {})[key] || '';
    });
  }

  // ---------- Würfellage (Station 'wuerfel-verfahren'): Farbsegmentierung auf ein eingebettetes Bild ----------
  // Schwellen wie extract_block_layout.py (HSV, Mindestfläche 120 px, größte 4-zusammenhängende Fläche)
  const BLOB_RULES = [
    { name: 'rot', rgb: [248, 70, 70], dx: 34, dy: -40, hit: (h, s, v) => (h < 15 || h > 345) && s >= 0.4 && v >= 0.18 },
    { name: 'grün', rgb: [70, 230, 130], dx: -150, dy: -48, hit: (h, s, v) => h >= 75 && h <= 175 && s >= 0.28 && v >= 0.15 },
    { name: 'gelb', rgb: [255, 215, 60], dx: -150, dy: 72, hit: (h, s, v) => h >= 35 && h <= 70 && s >= 0.35 && v >= 0.28 },
  ];
  const blobCache = {};
  function drawBlobs() {
    slide.querySelectorAll('canvas[data-blobs]').forEach((cv) => {
      const key = cv.dataset.blobs, W = cv.width, H = cv.height, g = cv.getContext('2d');
      const paint = (res) => {
        g.putImageData(res.img, 0, 0);
        g.lineWidth = 3;
        g.font = '600 22px Inter, sans-serif';
        for (const b of res.blobs) {
          const c = `rgb(${b.rgb.join(',')})`;
          g.strokeStyle = c;
          g.beginPath(); g.arc(b.x, b.y, 26, 0, 2 * Math.PI); g.stroke();
          g.beginPath(); g.moveTo(b.x - 38, b.y); g.lineTo(b.x + 38, b.y); g.moveTo(b.x, b.y - 38); g.lineTo(b.x, b.y + 38); g.stroke();
          const t = `${b.name} (${Math.round(b.x)}, ${Math.round(b.y)})`;
          g.fillStyle = 'rgba(0,0,0,0.75)';
          g.fillRect(b.x + b.dx - 8, b.y + b.dy - 22, g.measureText(t).width + 16, 30);
          g.fillStyle = c;
          g.fillText(t, b.x + b.dx, b.y + b.dy);
        }
      };
      if (blobCache[key]) return paint(blobCache[key]);
      const im = new Image();
      im.onload = () => {
        g.drawImage(im, 0, 0, W, H);
        const src = g.getImageData(0, 0, W, H), d = src.data, n = W * H;
        const cls = new Int8Array(n).fill(-1);
        for (let p = 0; p < n; p++) {
          const r = d[p * 4] / 255, gg = d[p * 4 + 1] / 255, b = d[p * 4 + 2] / 255;
          const mx = Math.max(r, gg, b), mn = Math.min(r, gg, b), c = mx - mn;
          if (c <= 1e-6) continue;
          let h = mx === r ? 60 * (((gg - b) / c) % 6) : mx === gg ? 60 * ((b - r) / c + 2) : 60 * ((r - gg) / c + 4);
          if (h < 0) h += 360;
          const s = c / mx;
          for (let i = 0; i < BLOB_RULES.length; i++) if (BLOB_RULES[i].hit(h, s, mx)) { cls[p] = i; break; }
        }
        // größte zusammenhängende Fläche je Farbe
        const seen = new Uint8Array(n), best = BLOB_RULES.map(() => ({ size: 0, px: null }));
        const stack = new Int32Array(n);
        for (let p0 = 0; p0 < n; p0++) {
          if (cls[p0] < 0 || seen[p0]) continue;
          const li = cls[p0], px = [];
          let sp = 0;
          stack[sp++] = p0; seen[p0] = 1;
          while (sp) {
            const p = stack[--sp], x = p % W, y = (p / W) | 0;
            px.push(p);
            if (x > 0 && !seen[p - 1] && cls[p - 1] === li) { seen[p - 1] = 1; stack[sp++] = p - 1; }
            if (x < W - 1 && !seen[p + 1] && cls[p + 1] === li) { seen[p + 1] = 1; stack[sp++] = p + 1; }
            if (y > 0 && !seen[p - W] && cls[p - W] === li) { seen[p - W] = 1; stack[sp++] = p - W; }
            if (y < H - 1 && !seen[p + W] && cls[p + W] === li) { seen[p + W] = 1; stack[sp++] = p + W; }
          }
          if (px.length > best[li].size) best[li] = { size: px.length, px };
        }
        // Bild abdunkeln, gefundene Flächen in ihrer Farbe hervorheben
        const out = g.createImageData(W, H);
        for (let p = 0; p < n; p++) {
          const l = 0.3 * d[p * 4] + 0.59 * d[p * 4 + 1] + 0.11 * d[p * 4 + 2];
          out.data[p * 4] = out.data[p * 4 + 1] = out.data[p * 4 + 2] = l * 0.42;
          out.data[p * 4 + 3] = 255;
        }
        const blobs = [];
        best.forEach((bb, i) => {
          if (bb.size < 120) return;
          let sx = 0, sy = 0;
          for (const p of bb.px) {
            sx += p % W; sy += (p / W) | 0;
            out.data[p * 4] = BLOB_RULES[i].rgb[0]; out.data[p * 4 + 1] = BLOB_RULES[i].rgb[1]; out.data[p * 4 + 2] = BLOB_RULES[i].rgb[2];
          }
          blobs.push({ name: BLOB_RULES[i].name, rgb: BLOB_RULES[i].rgb, dx: BLOB_RULES[i].dx, dy: BLOB_RULES[i].dy, x: sx / bb.size, y: sy / bb.size });
        });
        blobCache[key] = { img: out, blobs };
        paint(blobCache[key]);
      };
      im.src = (window.PRES_IMAGES || {})[key] || '';
    });
  }

  // ---------- Videos (Station 'videos'): gemeinsam von vorn starten, im Export Standbild (poster) ----------
  function playVideos() {
    if (CAPTURE) return;
    slide.querySelectorAll('video[data-sync]').forEach((v) => {
      v.currentTime = 0;
      const p = v.play();
      if (p && p.catch) p.catch(() => {});
    });
  }

  // ---------- Interaktive Elemente (Vorher/Nachher-Regler) ----------
  function bindInteractive() {
    slide.querySelectorAll('[data-compare] .cmp').forEach((el) => {
      const set = (f) => el.style.setProperty('--p', (Math.max(0, Math.min(1, f)) * 100).toFixed(1) + '%');
      set(0.5);
      let drag = false;
      const at = (e) => {
        const r = el.getBoundingClientRect();
        set((e.clientX - r.left) / r.width);
      };
      el.addEventListener('dragstart', (e) => e.preventDefault());
      el.addEventListener('pointerdown', (e) => {
        e.preventDefault(); // sonst startet das native Bild-Ziehen und bricht die Zeigerereignisse ab
        drag = true;
        el.setPointerCapture(e.pointerId);
        at(e);
      });
      el.addEventListener('pointermove', (e) => drag && at(e));
      el.addEventListener('pointerup', () => (drag = false));
    });
  }

  // ---------- Tasten, Klick ----------
  let typed = '';
  window.addEventListener('keydown', (e) => {
    if (e.altKey || e.ctrlKey || e.metaKey) return;
    const key = e.key;
    if (/^[0-9]$/.test(key)) {
      typed += key;
      return;
    }
    if (key === 'Enter' && typed) {
      const si = Math.max(1, Math.min(stations.length, +typed)) - 1;
      typed = '';
      go(flat.findIndex((f) => f.si === si));
      return;
    }
    typed = '';
    switch (key) {
      case 'ArrowRight': case 'ArrowDown': case 'PageDown': case ' ': case 'Enter':
        e.preventDefault();
        next();
        break;
      case 'ArrowLeft': case 'ArrowUp': case 'PageUp': case 'Backspace':
        e.preventDefault();
        prev();
        break;
      case 'Home':
        go(0);
        break;
      case 'End':
        // erst ans Ende des Hauptteils, ein zweites Mal ans Ende des Backups
        go(cur === mainSteps - 1 ? flat.length - 1 : mainSteps - 1);
        break;
      case 'o': case 'O': case 'g': case 'G':
        toggleOverview();
        break;
      case 'b': case 'B': case '.':
        toggleBlack();
        break;
      case 'f': case 'F':
        if (document.fullscreenElement) document.exitFullscreen();
        else document.documentElement.requestFullscreen().catch(() => {});
        break;
      case 'p': case 'P':
        openSpeaker();
        break;
      case 'h': case 'H': case '?':
        $('help').classList.toggle('on');
        break;
      case 'Escape':
        $('help').classList.remove('on');
        toggleOverview(false);
        break;
    }
  });
  stage.addEventListener('click', (e) => {
    if (e.target.closest('.interactive')) return;
    next();
  });
  stage.addEventListener('contextmenu', (e) => {
    e.preventDefault();
    prev();
  });
  window.addEventListener('hashchange', () => {
    const i = parseHash();
    if (i !== cur) go(i, { instant: true });
  });

  function toggleBlack() {
    black = !black;
    $('black').classList.toggle('on', black);
    notifySpeaker();
  }

  // ---------- Übersicht (Taste O): alle Stationen als Kacheln, Klick springt ----------
  const ov = $('overview');
  const titleOf = (si) => {
    const d = document.createElement('div');
    d.innerHTML = stations[si].html(0);
    const h = d.querySelector('h1, h2');
    return h ? h.textContent.trim() : stations[si].kicker;
  };
  function buildOverview() {
    if (ov.dataset.built) return;
    ov.dataset.built = '1';
    const tile = (si) => {
      const i = flat.findIndex((f) => f.si === si);
      const n = String(si + 1).padStart(2, '0');
      return `<button class="ov-tile${stations[si].backup ? ' bk' : ''}" data-i="${i}" data-si="${si}">
        <img src="assets/lite/s${n}-0.jpg" alt="" loading="lazy" onerror="this.style.visibility='hidden'">
        <span class="ov-n">${label(si)}</span><span class="ov-k">${stations[si].kicker}</span>
        <span class="ov-t">${titleOf(si)}</span></button>`;
    };
    const idx = stations.map((s, si) => si);
    ov.innerHTML = `<div class="ov-head">Übersicht <span>Klick springt · O oder Esc schließt</span></div>
      <div class="ov-grid">${idx.filter((si) => !stations[si].backup).map(tile).join('')}</div>
      <div class="ov-head sub">Backup für die Fragerunde</div>
      <div class="ov-grid">${idx.filter((si) => stations[si].backup).map(tile).join('')}</div>`;
    ov.querySelectorAll('.ov-tile').forEach((b) =>
      b.addEventListener('click', () => {
        toggleOverview(false);
        go(+b.dataset.i);
      })
    );
  }
  function markOverview() {
    if (!ov.dataset.built || cur < 0) return;
    ov.querySelectorAll('.ov-tile').forEach((b) => b.classList.toggle('cur', +b.dataset.si === flat[cur].si));
  }
  function toggleOverview(on) {
    buildOverview();
    const show = on === undefined ? !ov.classList.contains('on') : on;
    ov.classList.toggle('on', show);
    markOverview();
  }

  // ---------- Sprecherfenster ----------
  function openSpeaker() {
    const url = location.pathname + '?speaker=1' + hashOf(cur);
    speaker = window.open(url, 'groot-sprecher', 'width=1280,height=800');
    setTimeout(notifySpeaker, 800);
  }
  function notifySpeaker() {
    if (speaker && !speaker.closed) {
      try {
        speaker.postMessage({ type: 'state', i: cur, black }, '*');
      } catch (e) { /* Fenster geschlossen */ }
    }
  }
  window.addEventListener('message', (e) => {
    const d = e.data || {};
    if (d.type === 'hello') {
      speaker = e.source;
      notifySpeaker();
    } else if (d.type === 'nav') {
      if (d.dir === 1) next();
      else if (d.dir === -1) prev();
      else if (typeof d.i === 'number') go(d.i);
    } else if (d.type === 'black') toggleBlack();
  });

  // ---------- Export-Hooks (tools/export_pdf.mjs) ----------
  window.__pres = {
    count: flat.length,
    flat,
    label,
    go: (i) => go(i, { force: true }),
    settled: () => !worldOk || PresWorld.isSettled(),
    ready: false,
    // Feste Simulationsuhr für reproduzierbare Standbilder (nur ?capture=1)
    advance: (sec) => {
      if (!worldOk) return;
      const n = Math.round(sec * 30);
      for (let j = 0; j < n; j++) PresWorld.update(1 / 30, j < n - 1);
    },
    captureTime: () => stations[flat[cur].si].capture || 3.0,
  };

  // ---------- Start ----------
  async function start() {
    layout();
    if (!LITE) {
      try {
        if (document.fonts) {
          await Promise.all([document.fonts.load('600 96px Inter'), document.fonts.load('400 60px Inter')]);
        }
        PresWorld.init($('gl'), { still: STILL });
        worldOk = true;
        layout();
      } catch (err) {
        console.error(err);
        document.body.classList.add('lite', 'nogl');
      }
    }
    go(parseHash(), { instant: true });
    window.__pres.ready = true;

    if (worldOk && !CAPTURE) {
      let last = performance.now(), frames = 0, acc = 0;
      const fpsEl = params.has('fps') ? $('fps') : null;
      if (fpsEl) fpsEl.classList.add('on');
      const loop = (now) => {
        requestAnimationFrame(loop);
        const dt = Math.min(0.05, (now - last) / 1000);
        last = now;
        if (black || document.hidden) return;
        PresWorld.update(dt);
        if (fpsEl) {
          frames++;
          acc += dt;
          if (acc >= 1) {
            fpsEl.textContent = Math.round(frames / acc) + ' fps';
            frames = 0;
            acc = 0;
          }
        }
      };
      requestAnimationFrame(loop);
    }
  }
  start();
})();
