"use strict";

// Control maps made here from any picture, without a neural network: soft edges, line art, scribble, straight lines.
// (Canny and Gray are in app.js.) All are white on black, as ControlNets are trained. Each takes RGBA pixels and
// returns one byte a pixel; toMap() turns that into a canvas.

function luma(px, n) {
  const g = new Float32Array(n);
  for (let i = 0; i < n; i++) g[i] = 0.299 * px[i * 4] + 0.587 * px[i * 4 + 1] + 0.114 * px[i * 4 + 2];
  return g;
}

// Gaussian blur, two passes; the border pixel is repeated.
function blurred(a, w, h, sigma) {
  const r = Math.max(1, Math.ceil(sigma * 3)), k = new Float32Array(2 * r + 1);
  let sum = 0;
  for (let i = -r; i <= r; i++) sum += k[i + r] = Math.exp(-(i * i) / (2 * sigma * sigma));
  for (let i = 0; i < k.length; i++) k[i] /= sum;
  const pass = (src, len, lines, step, jump) => {
    const out = new Float32Array(src.length);
    for (let l = 0; l < lines; l++) {
      const at = l * jump;
      for (let i = 0; i < len; i++) {
        let v = 0;
        for (let j = -r; j <= r; j++) v += k[j + r] * src[at + Math.min(len - 1, Math.max(0, i + j)) * step];
        out[at + i * step] = v;
      }
    }
    return out;
  };
  return pass(pass(a, w, h, 1, w), h, w, w, 1);
}

// Sobel gradient: size and direction.
function gradient(a, w, h) {
  const mag = new Float32Array(w * h), dir = new Float32Array(w * h);
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const i = y * w + x;
      const gx = a[i - w + 1] + 2 * a[i + 1] + a[i + w + 1] - a[i - w - 1] - 2 * a[i - 1] - a[i + w - 1];
      const gy = a[i + w - 1] + 2 * a[i + w] + a[i + w + 1] - a[i - w - 1] - 2 * a[i - w] - a[i - w + 1];
      mag[i] = Math.hypot(gx, gy);
      dir[i] = Math.atan2(gy, gx);
    }
  }
  return { mag, dir };
}

// The value below which the share p of the numbers lies.
function percentile(a, p) {
  const s = Float32Array.from(a).sort();
  return s[Math.min(s.length - 1, Math.floor(p * s.length))];
}

// Soft edge (for the HED type): the gradients of three blurs added up, so big outlines stay strong and texture fades.
function softEdges(px, w, h) {
  const g = luma(px, w * h), sum = new Float32Array(w * h), unit = Math.max(w, h) / 512;
  for (const s of [1, 2, 4]) {
    const { mag } = gradient(blurred(g, w, h, s * unit), w, h);
    for (let i = 0; i < sum.length; i++) sum[i] += mag[i] * s;
  }
  const top = Math.max(40, percentile(sum, 0.985)), out = new Uint8ClampedArray(w * h);
  for (let i = 0; i < out.length; i++) out[i] = 255 * Math.pow(Math.min(1, Math.max(0, sum[i] / top - 0.08) / 0.92), 1.1);
  return out;
}

// Line art. A drawing (mostly light paper) keeps its own dark lines; a photo gives its longer outlines, thin and without texture:
// a busy map of a night street was not followed at all (home, 2026-12-25).
// "long": only the long outlines (littered below).
function lineArt(px, w, h, long) {
  const n = w * h, g = luma(px, n), unit = Math.max(w, h) / 512;
  if (percentile(g, 0.5) < 200) return blurredBytes(long ? strokes(px, w, h, 2.2, 0.88, 90, 0.7, 60) : strokes(px, w, h, 1.5, 0.88, 26, 0.7), w, h, 0.6 * unit);
  const near = blurred(g, w, h, 0.7 * unit), far = blurred(g, w, h, 4 * unit), out = new Uint8ClampedArray(n);
  for (let i = 0; i < n; i++) out[i] = Math.max(0, far[i] - near[i] - 4) * 5;
  return out;
}
const blurredBytes = (a, w, h, sigma) => Uint8ClampedArray.from(blurred(a, w, h, sigma), (v) => v * 1.5);

// Scribble: few, thick, plain strokes: the strong soft edges cut at a level, small specks dropped, then widened.
const scribbleMap = (px, w, h) => strokes(px, w, h, 2.2, 0.9, 24, 1.5);
// The outlines after a blur, stronger than the share "level" of the picture, at least "long" pixels and "span" from end to end, drawn "wide" to each side.
function strokes(px, w, h, blur, level, long, wide, span = 0) {
  const n = w * h, unit = Math.max(w, h) / 512, out = new Uint8ClampedArray(n), r = Math.max(1, Math.round(wide * unit));
  for (const list of outlines(px, w, h, blur, level, long)) {
    if (span && spanOf(list, w) < span * unit) continue;
    for (const i of list) {
      const x0 = i % w, y0 = (i - x0) / w;
      for (let y = Math.max(0, y0 - r); y <= Math.min(h - 1, y0 + r); y++)
        for (let x = Math.max(0, x0 - r); x <= Math.min(w - 1, x0 + r); x++) if ((x - x0) ** 2 + (y - y0) ** 2 <= r * r + 0.5) out[y * w + x] = 255;
    }
  }
  return out;
}
// Each outline is the list of its pixels.
function outlines(px, w, h, blur, level, long) {
  const n = w * h, unit = Math.max(w, h) / 512, { mag } = gradient(blurred(luma(px, n), w, h, blur * unit), w, h);
  const cut = Math.max(24, percentile(mag, level)), on = new Uint8Array(n), seen = new Uint8Array(n), all = [];
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const i = y * w + x;
      on[i] = mag[i] > cut && ((mag[i] >= mag[i - 1] && mag[i] >= mag[i + 1]) || (mag[i] >= mag[i - w] && mag[i] >= mag[i + w])) ? 1 : 0;
    }
  }
  for (let s = 0; s < n; s++) {
    if (!on[s] || seen[s]) continue;
    const list = [s];
    seen[s] = 1;
    for (let q = 0; q < list.length; q++) {
      for (const d of [-w - 1, -w, -w + 1, -1, 1, w - 1, w, w + 1]) {
        const j = list[q] + d;
        if (on[j] && !seen[j]) { seen[j] = 1; list.push(j); }
      }
    }
    if (list.length >= long * unit) all.push(list);
  }
  return all;
}
// A photo whose outlines are mostly scraps: Ideogram 4.6 painted the reflections of a wet night street on the road as white strokes, so
// a model with "long_lines" in its rules gets only the long outlines of such a photo. Not of every photo: a face loses its features.
// On 28 pictures (home, 2026-12-30) wet and night streets had 85-119 scraps and 0.47-0.59 of the length in them, faces at most
// 81 and 0.44, animals 78 and 0.46. Counted at 512, for the area of 512x512.
function littered(img, w, h) {
  const k = 512 / Math.max(w, h), a = Math.max(3, Math.round(w * k)), b = Math.max(3, Math.round(h * k)), c = document.createElement("canvas");
  c.width = a;
  c.height = b;
  const g = c.getContext("2d", { willReadFrequently: true });
  g.drawImage(img, 0, 0, a, b);
  let scraps = 0, inScraps = 0, all = 0;
  for (const list of outlines(g.getImageData(0, 0, a, b).data, a, b, 1.5, 0.88, 26)) {
    all += list.length;
    if (list.length < 60 || spanOf(list, a) < 40) { scraps++; inScraps += list.length; }
  }
  return scraps > 80 * (a * b) / (512 * 512) && inScraps > 0.45 * all;
}
function spanOf(list, w) {
  let x0 = w, x1 = 0, y0 = Infinity, y1 = 0;
  for (const i of list) {
    const x = i % w, y = (i - x) / w;
    x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y);
  }
  return Math.hypot(x1 - x0, y1 - y0);
}

// Straight lines (for the MLSD type): neighbouring pixels whose gradients point the same way are grown into regions; a long
// and thin region is a line segment (the idea of LSD, Grompone von Gioi et al., 2010, much simplified).
function straightLines(px, w, h) {
  const n = w * h, unit = Math.max(w, h) / 512, { mag, dir } = gradient(blurred(luma(px, n), w, h, unit), w, h);
  const cut = Math.max(18, percentile(mag, 0.8)), order = [], used = new Uint8Array(n), segs = [];
  for (let i = 0; i < n; i++) if (mag[i] > cut) order.push(i);
  order.sort((a, b) => mag[b] - mag[a]);
  for (const s of order) {
    if (used[s]) continue;
    const list = [s];
    let c = Math.cos(dir[s]), d = Math.sin(dir[s]);
    used[s] = 1;
    for (let q = 0; q < list.length; q++) {
      const len = Math.hypot(c, d);
      for (const o of [-w - 1, -w, -w + 1, -1, 1, w - 1, w, w + 1]) {
        const j = list[q] + o;
        if (j < 0 || j >= n || used[j] || mag[j] <= cut) continue;
        const cj = Math.cos(dir[j]), dj = Math.sin(dir[j]);
        if ((c * cj + d * dj) / len < 0.94) continue; // 20 degrees
        used[j] = 1;
        c += cj; d += dj;
        list.push(j);
      }
    }
    if (list.length < 30 * unit) continue;
    let W = 0, mx = 0, my = 0, xx = 0, yy = 0, xy = 0;
    for (const i of list) { const m = mag[i], x = i % w, y = (i - x) / w; W += m; mx += m * x; my += m * y; }
    mx /= W; my /= W;
    for (const i of list) { const m = mag[i], x = (i % w) - mx, y = (i - (i % w)) / w - my; xx += m * x * x; yy += m * y * y; xy += m * x * y; }
    const a = 0.5 * Math.atan2(2 * xy, xx - yy), ux = Math.cos(a), uy = Math.sin(a);
    let lo = 0, hi = 0, side = 0;
    for (const i of list) {
      const x = (i % w) - mx, y = (i - (i % w)) / w - my, t = x * ux + y * uy;
      lo = Math.min(lo, t); hi = Math.max(hi, t); side += Math.abs(y * ux - x * uy);
    }
    if (hi - lo < 28 * unit || side / list.length > 2.2 * unit + (hi - lo) * 0.012) continue; // short, or not straight
    segs.push([mx + lo * ux, my + lo * uy, mx + hi * ux, my + hi * uy]);
  }
  const g = new OffscreenCanvas(w, h).getContext("2d");
  g.fillRect(0, 0, w, h);
  g.strokeStyle = "#fff";
  g.lineWidth = Math.max(1, unit);
  for (const [x0, y0, x1, y1] of segs) { g.beginPath(); g.moveTo(x0, y0); g.lineTo(x1, y1); g.stroke(); }
  const d = g.getImageData(0, 0, w, h).data, out = new Uint8ClampedArray(n);
  for (let i = 0; i < n; i++) out[i] = d[i * 4];
  return out;
}

const MAPS = { hed: softEdges, lineart: lineArt, scribble: scribbleMap, mlsd: straightLines };

// The map of img as a canvas of w x h.
function makeMap(type, img, w, h, long = false) {
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  const g = c.getContext("2d", { willReadFrequently: true });
  g.drawImage(img, 0, 0, w, h);
  const px = g.getImageData(0, 0, w, h), v = MAPS[type](px.data, w, h, type === "lineart" && long && littered(img, w, h));
  for (let i = 0; i < v.length; i++) {
    px.data[i * 4] = px.data[i * 4 + 1] = px.data[i * 4 + 2] = v[i];
    px.data[i * 4 + 3] = 255;
  }
  g.putImageData(px, 0, 0);
  return c;
}

// Is the picture a ready map of this type (a preprocessor's, or one saved before)? Lines: black and white, mostly black. Soft
// edges: the same with grey around them. Pose: coloured bones on pure black. Depth: no colour at all and no fine texture.
function looksLikeMap(px, type) {
  const n = px.length / 4, side = Math.round(Math.sqrt(n));
  let black = 0, dark = 0, gray = 0, rough = 0;
  for (let i = 0; i < px.length; i += 4) {
    const a = px[i], b = px[i + 1], c = px[i + 2], top = Math.max(a, b, c);
    if (top < 10) black++;
    if (top < 40) dark++;
    if (top - Math.min(a, b, c) < 12) gray++;
    if ((i / 4) % side) rough += Math.abs(a - px[i - 4]);
  }
  if (type === "pose") return black / n > 0.75;
  if (type === "gray" || type === "tile" || gray / n < 0.97) return false;
  return type === "depth" ? rough / n < 4 : dark / n > (type === "hed" ? 0.5 : 0.6);
}
