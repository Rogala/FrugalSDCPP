"use strict";

// Control maps that need a neural network: depth and pose. The networks run on the CPU with onnxruntime-web (vendor/ort)
// in a Web Worker, so the page stays alive; this same file is also the worker's script.
//
//   canvas = await NET_MAPS.depth(img, w, h, onProgress)   near = white, far = black
//   canvas = await NET_MAPS.pose(img, w, h, onProgress)    OpenPose-style skeletons on black: body, hands, face
//
// onProgress(stage, part): stage is "load" (reading the files) or "run"; part goes from 0 to 1.
// Errors have .code: "missing" (.missing lists the files), "nobody" (no person in the picture) or "failed".
// freeNets() gives the memory back at once; without it that happens after NET_IDLE ms.

const NET_FILES = [
  { type: "depth", file: "depth_anything_v2_small.onnx", name: "Depth Anything V2 Small", licence: "Apache-2.0", mb: 99.1,
    page: "https://huggingface.co/onnx-community/depth-anything-v2-small" },
  { type: "pose", file: "yolox_s.onnx", name: "YOLOX-s (finds people)", licence: "Apache-2.0", mb: 35.9,
    page: "https://github.com/Megvii-BaseDetection/YOLOX/releases/tag/0.1.1rc0" },
  { type: "pose", file: "dw-ll_ucoco_384.onnx", name: "DWPose-l 384 (body, hands, face)", licence: "Apache-2.0", mb: 134.4,
    page: "https://huggingface.co/yzd-v/DWPose" },
];
const NET_IDLE = 60000;
// With several threads some browsers never finish making a session, without an error (Claude's built-in one, home,
// 2026-12-25); it takes 1-2 s normally. After NET_HUNG ms it is tried again with one thread, which works there.
const NET_HUNG = 20000;

const NETS = {
  src: typeof document === "undefined" ? "" : document.currentScript.src,
  threads: 0, // 0 = by the processor
  worker: null, type: "", timer: 0, stop: null, queue: Promise.resolve(),
};
const NET_MAPS = { depth: (...a) => netMap("depth", ...a), pose: (...a) => netMap("pose", ...a) };

function netError(code, message, more) {
  return Object.assign(new Error(message), { code }, more);
}

// WebAssembly memory never shrinks, so the only way to give it back is to end the worker.
function freeNets() {
  clearTimeout(NETS.timer);
  if (NETS.worker) NETS.worker.terminate();
  NETS.worker = null;
  if (NETS.stop) NETS.stop(netError("failed", "The control map was stopped"));
}

// One map at a time: two networks at once would only take memory and slow each other down.
function netMap(type, img, w, h, onProgress) {
  const go = () => netRun(type, img, w, h, onProgress || (() => {}));
  const job = NETS.queue.then(go).catch((e) => {
    if (e.code !== "hung") throw e;
    NETS.threads = 1; // until the page is loaded again
    return go();
  });
  NETS.queue = job.catch(() => {});
  return job;
}

async function netRun(type, img, w, h, onProgress) {
  clearTimeout(NETS.timer);
  const files = NET_FILES.filter((f) => f.type === type).map((f) => f.file);
  if (!NETS.worker || NETS.type !== type) {
    const urls = files.map((f) => new URL("preprocessors/" + f, document.baseURI).href);
    const there = await Promise.all(urls.map((u) => fetch(u, { method: "HEAD" }).then((r) => r.status === 200 || ([204, 404].includes(r.status) ? false : Promise.reject(
      netError("failed", "Cannot read " + u + ": HTTP " + r.status))))));
    const missing = files.filter((f, i) => !there[i]);
    if (missing.length) throw netError("missing", "Files for the " + type + " map are missing: " + missing.join(", "), { missing });
    freeNets();
    NETS.worker = new Worker(NETS.src);
    NETS.type = type;
    NETS.worker.postMessage({ type, urls, threads: NETS.threads });
  }
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  const g = c.getContext("2d", { willReadFrequently: true });
  g.fillStyle = "#fff"; // under a transparent picture
  g.fillRect(0, 0, w, h);
  g.drawImage(img, 0, 0, w, h);
  const px = g.getImageData(0, 0, w, h).data.buffer, worker = NETS.worker;
  let watch = 0;
  try {
    const out = await new Promise((ok, fail) => {
      NETS.stop = fail;
      worker.onerror = (e) => fail(netError("failed", e.message || "The control map worker did not start"));
      worker.onmessage = ({ data: m }) => {
        clearTimeout(watch);
        if (m.making) watch = setTimeout(() => fail(netError("hung", "The control map network did not start")), NET_HUNG);
        else if (m.stage) onProgress(m.stage, m.part);
        else if (m.error) fail(netError(m.code, m.error));
        else ok(m.px);
      };
      worker.postMessage({ px, w, h }, [px]);
    });
    g.putImageData(new ImageData(new Uint8ClampedArray(out), w, h), 0, 0);
  } catch (e) {
    NETS.stop = null;
    if (e.code !== "nobody") freeNets();
    throw e;
  } finally {
    clearTimeout(watch);
    NETS.stop = null;
    if (NETS.worker) NETS.timer = setTimeout(freeNets, NET_IDLE);
  }
  return c;
}

// ---- The worker ----

function netWorker() {
  let ort, type, ready; // ready: a promise of the sessions, in the order of NET_FILES
  const say = (stage, part) => postMessage({ stage, part });

  async function load(urls, threads) {
    ort = await import(new URL("vendor/ort/ort.wasm.min.mjs", location.href).href);
    ort.env.wasm.wasmPaths = new URL("vendor/ort/", location.href).href;
    // Threads need the COOP and COEP headers. Half of the logical processors: all of them are only a quarter faster and slow the PC.
    ort.env.wasm.numThreads = !self.crossOriginIsolated ? 1 : threads || Math.min(8, Math.max(1, navigator.hardwareConcurrency >> 1));
    const list = [];
    for (let i = 0; i < urls.length; i++) {
      const data = await read(urls[i], (p) => say("load", (i + p * 0.7) / urls.length));
      if (ort.env.wasm.numThreads > 1) postMessage({ making: true });
      list.push(await ort.InferenceSession.create(data, { executionProviders: ["wasm"] }));
      say("load", (i + 1) / urls.length);
    }
    return list;
  }

  async function read(url, onPart) {
    const r = await fetch(url), size = +r.headers.get("Content-Length");
    if (!r.ok) throw new Error("Cannot read " + url + ": HTTP " + r.status);
    if (!size || !r.body) return new Uint8Array(await r.arrayBuffer());
    const out = new Uint8Array(size), from = r.body.getReader();
    let at = 0;
    for (let k = await from.read(); !k.done; k = await from.read()) {
      out.set(k.value, at);
      at += k.value.length;
      onPart(at / size);
    }
    if (at !== size) throw new Error("Cannot read all of " + url);
    return out;
  }

  // The picture drawn with `draw` on a cw x ch canvas, as planes of floats: (value - mean) / std.
  function tensor(cw, ch, back, draw, order, mean, std) {
    const g = new OffscreenCanvas(cw, ch).getContext("2d", { willReadFrequently: true });
    g.fillStyle = back;
    g.fillRect(0, 0, cw, ch);
    g.imageSmoothingQuality = "high";
    draw(g);
    const px = g.getImageData(0, 0, cw, ch).data, n = cw * ch, out = new Float32Array(3 * n);
    for (let c = 0; c < 3; c++) for (let i = 0; i < n; i++) out[c * n + i] = (px[i * 4 + order[c]] - mean[c]) / std[c];
    return new ort.Tensor("float32", out, [1, 3, ch, cw]);
  }

  async function run(session, input) {
    const out = await session.run({ [session.inputNames[0]]: input });
    return session.outputNames.map((n) => out[n]);
  }

  const RGB = [0, 1, 2], BGR = [2, 1, 0], MEAN = [123.675, 116.28, 103.53], STD = [58.395, 57.12, 57.375];

  // ---- Depth ----

  // The network was trained at 518 x 518; the same area in the picture's shape, sides a multiple of 14.
  async function depth([net], pic, w, h) {
    const k = 518 / Math.sqrt(w * h), side = (v) => Math.max(14, Math.round((v * k) / 14) * 14), cw = side(w), ch = side(h);
    const [t] = await run(net, tensor(cw, ch, "#000", (g) => g.drawImage(pic, 0, 0, cw, ch), RGB, MEAN, STD));
    const d = t.data;
    let lo = Infinity, hi = -Infinity;
    for (const v of d) { if (v < lo) lo = v; if (v > hi) hi = v; }
    const out = new Uint8ClampedArray(w * h * 4), gain = 255 / (hi - lo || 1);
    for (let y = 0; y < h; y++) {
      const fy = Math.min(ch - 1, Math.max(0, ((y + 0.5) * ch) / h - 0.5)), y0 = Math.floor(fy), a = y0 * cw, b = Math.min(ch - 1, y0 + 1) * cw, ty = fy - y0;
      for (let x = 0; x < w; x++) {
        const fx = Math.min(cw - 1, Math.max(0, ((x + 0.5) * cw) / w - 0.5)), x0 = Math.floor(fx), x1 = Math.min(cw - 1, x0 + 1), tx = fx - x0;
        const v = (d[a + x0] * (1 - tx) + d[a + x1] * tx) * (1 - ty) + (d[b + x0] * (1 - tx) + d[b + x1] * tx) * ty, i = (y * w + x) * 4;
        out[i] = out[i + 1] = out[i + 2] = (v - lo) * gain;
        out[i + 3] = 255;
      }
    }
    return out;
  }

  // ---- Pose ----

  const PEOPLE = 8, SURE = 0.3;

  // Boxes of people [x0, y0, x1, y1, score], the largest first.
  async function people(net, pic, w, h) {
    const S = 640, k = Math.min(S / w, S / h);
    const [t] = await run(net, tensor(S, S, "rgb(114,114,114)", (g) => g.drawImage(pic, 0, 0, w * k, h * k), BGR, [0, 0, 0], [1, 1, 1]));
    const d = t.data, row = t.dims[2], found = [];
    let at = 0;
    for (const step of [8, 16, 32]) {
      for (let y = 0; y < S / step; y++) {
        for (let x = 0; x < S / step; x++, at += row) {
          const score = d[at + 4] * d[at + 5]; // an object, and of class 0: a person
          if (score < SURE) continue;
          const cx = (d[at] + x) * step, cy = (d[at + 1] + y) * step, bw = Math.exp(d[at + 2]) * step, bh = Math.exp(d[at + 3]) * step;
          found.push([Math.max(0, (cx - bw / 2) / k), Math.max(0, (cy - bh / 2) / k), Math.min(w, (cx + bw / 2) / k), Math.min(h, (cy + bh / 2) / k), score]);
        }
      }
    }
    const area = (b) => Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1]), keep = [];
    for (const b of found.sort((p, q) => q[4] - p[4])) {
      const same = keep.some((c) => {
        const both = area([Math.max(b[0], c[0]), Math.max(b[1], c[1]), Math.min(b[2], c[2]), Math.min(b[3], c[3])]);
        return both / (area(b) + area(c) - both) > 0.45;
      });
      if (!same) keep.push(b);
    }
    return keep.sort((p, q) => area(q) - area(p)).slice(0, PEOPLE);
  }

  // The 133 points [x, y, score] of the person in the box: 17 body, 6 feet, 68 face, 21 left hand, 21 right hand.
  async function points(net, pic, box) {
    const W = 288, H = 384, cx = (box[0] + box[2]) / 2, cy = (box[1] + box[3]) / 2;
    const bw = Math.max(box[2] - box[0], ((box[3] - box[1]) * W) / H) * 1.25, k = W / bw, x0 = cx - bw / 2, y0 = cy - H / k / 2;
    const [tx, ty] = await run(net, tensor(W, H, "#000", (g) => {
      g.setTransform(k, 0, 0, k, -x0 * k, -y0 * k);
      g.drawImage(pic, 0, 0);
    }, RGB, MEAN, STD));
    const top = (t, i) => {
      const n = t.dims[2], at = i * n;
      let m = 0;
      for (let j = 1; j < n; j++) if (t.data[at + j] > t.data[at + m]) m = j;
      return [m / 2, t.data[at + m]]; // two bins a pixel
    };
    return Array.from({ length: tx.dims[1] }, (_, i) => {
      const [x, sx] = top(tx, i), [y, sy] = top(ty, i);
      return [x / k + x0, y / k + y0, Math.min(sx, sy)];
    });
  }

  // The look that pose ControlNets are trained on: the numbers are those of OpenPose and DWPose, the code is ours.
  const LIMBS = [[1, 2], [1, 5], [2, 3], [3, 4], [5, 6], [6, 7], [1, 8], [8, 9], [9, 10], [1, 11], [11, 12], [12, 13], [1, 0], [0, 14], [14, 16], [0, 15], [15, 17]];
  const COLOURS = [[255, 0, 0], [255, 85, 0], [255, 170, 0], [255, 255, 0], [170, 255, 0], [85, 255, 0], [0, 255, 0], [0, 255, 85], [0, 255, 170],
    [0, 255, 255], [0, 170, 255], [0, 85, 255], [0, 0, 255], [85, 0, 255], [170, 0, 255], [255, 0, 255], [255, 0, 170], [255, 0, 85]];
  const BODY = [0, -1, 6, 8, 10, 5, 7, 9, 12, 14, 16, 11, 13, 15, 2, 1, 4, 3]; // OpenPose's 18 points in COCO's order; -1 = neck

  function skeletons(all, w, h) {
    const g = new OffscreenCanvas(w, h).getContext("2d", { willReadFrequently: true }), k = Math.min(w, h) / 512; // sizes are for a short side of 512
    const dot = (p, r, colour) => { g.fillStyle = colour; g.beginPath(); g.arc(p[0], p[1], r * k, 0, 7); g.fill(); };
    const rgb = (c, m) => "rgb(" + c.map((v) => Math.round(v * m)).join() + ")", ok = (...ps) => ps.every((p) => p[2] >= SURE);
    g.fillRect(0, 0, w, h);
    const bodies = all.map((p) => BODY.map((i) => i >= 0 ? p[i] : [(p[5][0] + p[6][0]) / 2, (p[5][1] + p[6][1]) / 2, Math.min(p[5][2], p[6][2])]));
    LIMBS.forEach(([a, b], i) => {
      for (const p of bodies) {
        const A = p[a], B = p[b];
        if (!ok(A, B)) continue;
        g.fillStyle = rgb(COLOURS[i], 0.6);
        g.beginPath();
        g.ellipse((A[0] + B[0]) / 2, (A[1] + B[1]) / 2, Math.hypot(A[0] - B[0], A[1] - B[1]) / 2, 4 * k, Math.atan2(B[1] - A[1], B[0] - A[0]), 0, 7);
        g.fill();
      }
    });
    COLOURS.forEach((c, i) => { for (const p of bodies) if (ok(p[i])) dot(p[i], 4, rgb(c, 1)); });
    // A hand or a face smaller than 20 would be a blob that tells nothing, so it is left out.
    const large = (list) => {
      const on = list.filter((p) => ok(p)), size = (c) => Math.max(...on.map((p) => p[c])) - Math.min(...on.map((p) => p[c]));
      return on.length > 1 && Math.max(size(0), size(1)) >= 20 * k;
    };
    g.lineWidth = 2 * k;
    for (const p of all) {
      for (const hand of [p.slice(91, 112), p.slice(112, 133)].filter(large)) {
        for (let i = 0; i < 20; i++) { // five fingers of four bones, from the wrist
          const A = hand[i % 4 ? i : 0], B = hand[i + 1];
          if (!ok(A, B)) continue;
          g.strokeStyle = "hsl(" + i * 18 + " 100% 50%)";
          g.beginPath(); g.moveTo(A[0], A[1]); g.lineTo(B[0], B[1]); g.stroke();
        }
        for (const q of hand) if (ok(q)) dot(q, 4, "#00f");
      }
    }
    for (const p of all) for (const q of large(p.slice(23, 91)) ? p.slice(23, 91) : []) if (ok(q)) dot(q, 3, "#fff");
    return g.getImageData(0, 0, w, h).data;
  }

  async function pose([finder, net], pic, w, h) {
    const boxes = await people(finder, pic, w, h), all = [];
    say("run", 0.3);
    for (const b of boxes) {
      const p = await points(net, pic, b);
      if (p.slice(0, 17).filter((q) => q[2] >= SURE).length >= 5) all.push(p);
      say("run", 0.3 + (0.7 * (all.length || 1)) / boxes.length);
    }
    if (!all.length) throw netError("nobody", "No person was found in the picture");
    return skeletons(all, w, h);
  }

  self.onmessage = async ({ data: m }) => {
    if (m.urls) {
      type = m.type;
      ready = load(m.urls, m.threads);
      ready.catch(() => {}); // reported by the job that waits for it
      return;
    }
    try {
      const nets = await ready, pic = new OffscreenCanvas(m.w, m.h);
      pic.getContext("2d").putImageData(new ImageData(new Uint8ClampedArray(m.px), m.w, m.h), 0, 0);
      say("run", 0);
      const px = (await (type === "depth" ? depth : pose)(nets, pic, m.w, m.h)).buffer;
      postMessage({ px }, [px]);
    } catch (e) {
      postMessage({ error: String((e && e.message) || e), code: (e && e.code) || "failed" });
    }
  };
}

if (typeof document === "undefined") netWorker();
