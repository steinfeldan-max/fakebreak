// Prepares a photo for the photo engine: decode, WhatsApp-like copy, and the engine's two 448x448 views.
// The page loads this file as a script, and also starts it as a background worker, so that the screen doesn't freeze:
// a 12-megapixel photo froze a phone for about 6 seconds.
// Worker messages: { id, source: Blob or ImageData, isJpeg } -> { id, ok, data } or { id, ok: false, error, tooBig }.
const Pixels = (() => {
  const GT_RES = 448;
  const newCanvas = (w, h) => {
    if (typeof document === 'undefined') return new OffscreenCanvas(w, h);
    return Object.assign(document.createElement('canvas'), { width: w, height: h });
  };

  // Images as plain RGB pixel arrays { w, h, px: Uint8Array(w*h*3) }. The engine is sensitive to how an image
  // is shrunk: with the browser's own canvas scaling it caught 71 of 100 AI WhatsApp photos instead of 93, so
  // we resize exactly like the Pillow library it was trained with (pilResize below).
  function rgbPixels({ data: rgba, width: w, height: h }) {
    const px = new Uint8Array(w * h * 3);
    for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) { px[j] = rgba[i]; px[j + 1] = rgba[i + 1]; px[j + 2] = rgba[i + 2]; }
    return { w, h, px };
  }

  // Decode without colour management (Pillow ignores colour profiles too). With `max`, the picture is also shrunk to that
  // long side. It is read in strips: a 48-megapixel iPhone photo took about 700 MB when it was read at once.
  async function blobPixels(blob, max = Infinity) {
    const bmp = await createImageBitmap(blob, { colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
    // Crafted or giant pictures: resizing a 1x1600 strip needs about 1 GB, and so does a 200-megapixel photo.
    if (bmp.width * bmp.height > 110e6 || Math.max(bmp.width, bmp.height) > 25 * Math.min(bmp.width, bmp.height)) {
      bmp.close();
      throw Object.assign(new Error('picture too big or too narrow'), { tooBig: true });
    }
    const { width: w, height: h } = bmp, k = Math.min(1, max / Math.max(w, h));
    const outW = Math.max(1, Math.round(w * k)), outH = Math.max(1, Math.round(h * k));
    const px = new Uint8Array(outW * h * 3), rows = Math.min(h, 512);
    const canvas = newCanvas(w, rows), ctx = canvas.getContext('2d', { willReadFrequently: true });
    for (let y = 0; y < h; y += rows) {
      const n = Math.min(rows, h - y);
      ctx.clearRect(0, 0, w, rows);
      ctx.drawImage(bmp, 0, -y);
      px.set(pilResize(rgbPixels(ctx.getImageData(0, 0, w, n)), outW, n, 'lanczos').px, y * outW * 3);
    }
    bmp.close();
    canvas.width = canvas.height = 0; // Safari keeps a canvas's memory for a while otherwise
    return { ...pilResize({ w: outW, h, px }, outW, outH, 'lanczos'), shrunk: k < 1 };
  }

  // Port of Pillow's resampling (Resample.c): separable, antialiased, horizontal pass then vertical, 8-bit
  // fixed-point coefficients with rounding and clipping after each pass. Filters: bicubic (a = -0.5), lanczos.
  const PIL_FILTERS = {
    bicubic: { support: 2, f: x => { const a = -0.5; x = Math.abs(x); return x < 1 ? ((a + 2) * x - (a + 3)) * x * x + 1 : x < 2 ? (((x - 5) * x + 8) * x - 4) * a : 0; } },
    lanczos: { support: 3, f: x => { const s = v => v === 0 ? 1 : Math.sin(Math.PI * v) / (Math.PI * v); return x > -3 && x < 3 ? s(x) * s(x / 3) : 0; } }
  };
  const PIL_PRECISION = 22;

  function pilCoeffs(inSize, outSize, filter) {
    const scale = inSize / outSize, fscale = Math.max(1, scale), support = filter.support * fscale;
    const ksize = Math.ceil(support) * 2 + 1;
    const bounds = new Int32Array(outSize * 2), kk = new Int32Array(outSize * ksize);
    for (let xx = 0; xx < outSize; xx++) {
      const center = (xx + 0.5) * scale;
      const xmin = Math.max(0, Math.trunc(center - support + 0.5));
      const xmax = Math.min(inSize, Math.trunc(center + support + 0.5)) - xmin;
      const k = new Float64Array(xmax);
      let ww = 0;
      for (let x = 0; x < xmax; x++) { k[x] = filter.f((x + xmin - center + 0.5) / fscale); ww += k[x]; }
      for (let x = 0; x < xmax; x++) {
        const v = ww ? k[x] / ww : 0;
        kk[xx * ksize + x] = Math.trunc(v < 0 ? v * (1 << PIL_PRECISION) - 0.5 : v * (1 << PIL_PRECISION) + 0.5);
      }
      bounds[xx * 2] = xmin;
      bounds[xx * 2 + 1] = xmax;
    }
    return { ksize, bounds, kk };
  }

  function pilResize(img, outW, outH, filterName) {
    const filter = PIL_FILTERS[filterName];
    const clip = v => (v < 0 ? 0 : v > 255 ? 255 : v);
    let { w, h, px } = img;
    if (outW !== w) {
      const { ksize, bounds, kk } = pilCoeffs(w, outW, filter);
      const out = new Uint8Array(outW * h * 3);
      for (let y = 0; y < h; y++) {
        for (let xx = 0; xx < outW; xx++) {
          const xmin = bounds[xx * 2], xmax = bounds[xx * 2 + 1], ko = xx * ksize;
          let s0 = 1 << (PIL_PRECISION - 1), s1 = s0, s2 = s0;
          for (let x = 0; x < xmax; x++) {
            const k = kk[ko + x], p = (y * w + x + xmin) * 3;
            s0 += px[p] * k; s1 += px[p + 1] * k; s2 += px[p + 2] * k;
          }
          const o = (y * outW + xx) * 3;
          out[o] = clip(Math.floor(s0 / (1 << PIL_PRECISION)));
          out[o + 1] = clip(Math.floor(s1 / (1 << PIL_PRECISION)));
          out[o + 2] = clip(Math.floor(s2 / (1 << PIL_PRECISION)));
        }
      }
      px = out;
      w = outW;
    }
    if (outH !== h) {
      const { ksize, bounds, kk } = pilCoeffs(h, outH, filter);
      const out = new Uint8Array(w * outH * 3);
      for (let yy = 0; yy < outH; yy++) {
        const ymin = bounds[yy * 2], ymax = bounds[yy * 2 + 1], ko = yy * ksize;
        for (let x = 0; x < w; x++) {
          let s0 = 1 << (PIL_PRECISION - 1), s1 = s0, s2 = s0;
          for (let y = 0; y < ymax; y++) {
            const k = kk[ko + y], p = ((y + ymin) * w + x) * 3;
            s0 += px[p] * k; s1 += px[p + 1] * k; s2 += px[p + 2] * k;
          }
          const o = (yy * w + x) * 3;
          out[o] = clip(Math.floor(s0 / (1 << PIL_PRECISION)));
          out[o + 1] = clip(Math.floor(s1 / (1 << PIL_PRECISION)));
          out[o + 2] = clip(Math.floor(s2 / (1 << PIL_PRECISION)));
        }
      }
      px = out;
      h = outH;
    }
    return { w, h, px };
  }

  // A WhatsApp-like copy (long side at most 1600 with Lanczos, JPEG quality 75), decoded again.
  // A JPEG that is already that small (e.g. one forwarded on WhatsApp) is used as it is: compressing it a
  // second time wiped out the traces (a Nano Banana photo went from "fake" to "real" in our test).
  async function whatsappCopy(img, isJpeg) {
    const long = Math.max(img.w, img.h);
    if (isJpeg && long <= 1600 && !img.shrunk) return img;
    const k = Math.min(1, 1600 / long);
    const small = k < 1 ? pilResize(img, Math.max(1, Math.round(img.w * k)), Math.max(1, Math.round(img.h * k)), 'lanczos') : img;
    const canvas = newCanvas(small.w, small.h);
    const ctx = canvas.getContext('2d');
    const data = ctx.createImageData(small.w, small.h);
    for (let i = 0, j = 0; j < small.px.length; i += 4, j += 3) {
      data.data[i] = small.px[j]; data.data[i + 1] = small.px[j + 1]; data.data[i + 2] = small.px[j + 2]; data.data[i + 3] = 255;
    }
    ctx.putImageData(data, 0, 0);
    const blob = canvas.convertToBlob ? await canvas.convertToBlob({ type: 'image/jpeg', quality: 0.75 })
      : await new Promise(res => canvas.toBlob(res, 'image/jpeg', 0.75));
    return blobPixels(blob);
  }

  // The engine's two views as the data of one [2, 3, 448, 448] tensor in -1..1: centre crop after a bicubic short-side
  // resize, and the whole image squashed to 448×448 (bicubic), exactly as in the model's detector.py.
  function gtViews(img) {
    const N = GT_RES, s = N / Math.min(img.w, img.h);
    const r = pilResize(img, Math.max(N, Math.round(img.w * s)), Math.max(N, Math.round(img.h * s)), 'bicubic');
    const cx = (r.w - N) >> 1, cy = (r.h - N) >> 1;
    const full = pilResize(img, N, N, 'bicubic');
    const data = new Float32Array(2 * 3 * N * N);
    for (let y = 0; y < N; y++) {
      for (let x = 0; x < N; x++) {
        const i = y * N + x, pc = ((y + cy) * r.w + x + cx) * 3, pf = i * 3;
        for (let c = 0; c < 3; c++) {
          data[c * N * N + i] = r.px[pc + c] / 127.5 - 1;
          data[3 * N * N + c * N * N + i] = full.px[pf + c] / 127.5 - 1;
        }
      }
    }
    return data;
  }

  // `source` is a Blob (an uploaded file) or ImageData (a video frame). Throws { stage: 'open' } if it can't be decoded.
  async function prepare(source, isJpeg) {
    let pixels;
    try {
      pixels = source instanceof Blob ? await blobPixels(source, 1600) : rgbPixels(source);
    } catch (e) {
      throw Object.assign(new Error('open: ' + (e && e.message || e)), { stage: 'open', tooBig: !!(e && e.tooBig) });
    }
    return gtViews(await whatsappCopy(pixels, isJpeg));
  }

  return { prepare };
})();

if (typeof document === 'undefined') {
  self.onmessage = async ({ data: m }) => {
    try {
      const data = await Pixels.prepare(m.source, m.isJpeg);
      self.postMessage({ id: m.id, ok: true, data }, [data.buffer]);
    } catch (e) {
      self.postMessage({ id: m.id, ok: false, tooBig: !!(e && e.tooBig), error: String(e && e.message || e) });
    }
  };
}
