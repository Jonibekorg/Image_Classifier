// Photo -> hand finder (MediaPipe Hands) -> hand cut out on white -> ResNet18 -> rock, paper or scissors.
// The ResNet18 was trained on hands in front of white, so it gets the same kind of picture here.
const Classifier = (() => {
  const SIZE = 224, NAMES = ['paper', 'rock', 'scissors'], MEAN = [.485, .456, .406], STD = [.229, .224, .225];
  const TOTAL = 22362221 + 13479978 + 6026259 + 5478688 + 4326731;
  let ready, session, hands, onHands;
  const script = src => new Promise((ok, no) => { const s = document.createElement('script'); s.src = src; s.onload = ok; s.onerror = () => no(new Error('Could not load ' + src)); document.head.append(s); });
  async function bytes(url, tick) {
    const r = await fetch(url); if (!r.ok) throw new Error(url + ' returned ' + r.status);
    const parts = []; let n = 0;
    for (const rd = r.body.getReader(); ;) { const { done, value } = await rd.read(); if (done) break; parts.push(value); n += value.length; tick(value.length); }
    const out = new Uint8Array(n); let o = 0; for (const p of parts) { out.set(p, o); o += p.length; } return out;
  }
  function load(onProgress = () => { }) {
    return ready ??= (async () => {
      let got = 0; const tick = n => { got += n; onProgress(Math.min(got / TOTAL, 1), got); };
      const warm = ['hands_solution_simd_wasm_bin.wasm', 'hand_landmark_full.tflite', 'hands_solution_packed_assets.data'].map(f => bytes('hands/' + f, tick));
      const [wasm, model] = await Promise.all([bytes('ort/ort.wasm', tick), bytes('rps-resnet18.onnx', tick), script('ort/ort.js'), script('hands/hands.js'), ...warm]);
      ort.env.wasm.wasmBinary = wasm.buffer;
      ort.env.wasm.wasmPaths = { mjs: new URL('ort/ort-loader.js', document.baseURI).href };
      ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
      session = await ort.InferenceSession.create(model, { executionProviders: ['wasm'] });
      hands = new Hands({ locateFile: f => 'hands/' + f });
      hands.setOptions({ maxNumHands: 1, modelComplexity: 1, minDetectionConfidence: .5 });
      hands.onResults(r => onHands(r));
      await hands.initialize();
    })().catch(e => { ready = null; throw e; });
  }

  // MediaPipe starts from the last position it saw. That helps in video but misleads it on a new photo.
  async function find(canvas, video) {
    if (!video) hands.reset();
    let res; onHands = r => { res = r; };
    await hands.send({ image: canvas });
    if (video && !res?.multiHandLandmarks?.length) { hands.reset(); await hands.send({ image: canvas }); }
    return res?.multiHandLandmarks?.[0]?.map(p => [p.x * canvas.width, p.y * canvas.height]) || null;
  }

  // Keep only the hand: a palm shape, five finger strokes and a piece of forearm, turned upright on white.
  function cut(canvas, p) {
    const d = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
    // Foreshortening makes any single bone unreliable, so use the longest of three palm measures.
    const s = Math.max(d(p[0], p[9]), d(p[0], p[5]), d(p[5], p[17]) * 1.25), k = .3 * SIZE / s;
    const angle = Math.atan2(p[9][1] - p[0][1], p[9][0] - p[0][0]);
    const mid = [(p[0][0] + p[9][0]) / 2, (p[0][1] + p[9][1]) / 2];
    const place = g => { g.setTransform(1, 0, 0, 1, 0, 0); g.translate(SIZE * .5, SIZE * .6); g.scale(k, k); g.rotate(-angle - Math.PI / 2); g.translate(-mid[0], -mid[1]); };
    const make = () => Object.assign(document.createElement('canvas'), { width: SIZE, height: SIZE }).getContext('2d', { willReadFrequently: true });
    const mask = make(); mask.lineCap = mask.lineJoin = 'round'; mask.fillStyle = mask.strokeStyle = '#000';
    const line = (pts, w) => { place(mask); mask.beginPath(); pts.forEach((q, i) => i ? mask.lineTo(...q) : mask.moveTo(...q)); mask.lineWidth = w * s; mask.stroke(); };
    line([p[0], p[1], p[2], p[3], p[4]], .22);
    for (const f of [5, 9, 13, 17]) line([p[f], p[f + 1], p[f + 2], p[f + 3]], .2);
    place(mask); mask.beginPath(); [0, 1, 2, 5, 9, 13, 17].forEach((i, n) => n ? mask.lineTo(...p[i]) : mask.moveTo(...p[i])); mask.closePath(); mask.lineWidth = .14 * s; mask.stroke(); mask.fill();
    const back = [p[0][0] - Math.cos(angle) * s * 1.6, p[0][1] - Math.sin(angle) * s * 1.6]; line([p[0], back], .56);
    const g = make(); place(g); g.drawImage(canvas, 0, 0);
    g.setTransform(1, 0, 0, 1, 0, 0); g.globalCompositeOperation = 'destination-in'; g.drawImage(mask.canvas, 0, 0);
    g.globalCompositeOperation = 'destination-over'; g.fillStyle = '#fff'; g.fillRect(0, 0, SIZE, SIZE);
    return g.canvas;
  }

  async function name(canvas) {
    let c = canvas;
    if (c.width !== SIZE || c.height !== SIZE) { c = Object.assign(document.createElement('canvas'), { width: SIZE, height: SIZE }); c.getContext('2d').drawImage(canvas, 0, 0, SIZE, SIZE); }
    const d = c.getContext('2d').getImageData(0, 0, SIZE, SIZE).data, n = SIZE * SIZE, x = new Float32Array(6 * n);
    // Two views, the picture and its mirror image, averaged as in the notebook (test-time augmentation).
    for (let i = 0; i < n; i++) { const r = i % SIZE, m = i - r + SIZE - 1 - r; for (let j = 0; j < 3; j++) x[j * n + i] = x[(3 + j) * n + m] = (d[4 * i + j] / 255 - MEAN[j]) / STD[j]; }
    const out = (await session.run({ images: new ort.Tensor('float32', x, [2, 3, SIZE, SIZE]) })).logits.data;
    const e = NAMES.map((_, i) => Math.exp((out[i] + out[i + 3]) / 2)), sum = e[0] + e[1] + e[2];
    const p = Object.fromEntries(NAMES.map((k, i) => [k, e[i] / sum]));
    return { p, best: NAMES.reduce((a, b) => p[b] > p[a] ? b : a) };
  }
  async function classify(canvas, video) {
    await load(); const t = performance.now(), marks = await find(canvas, video);
    if (!marks) return null;
    const view = cut(canvas, marks);
    return { ...await name(view), view, marks, ms: performance.now() - t };
  }
  return { load, find, cut, name, classify, NAMES };
})();
