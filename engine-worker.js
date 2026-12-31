// Runs a detection engine on the processor in the background, for phones without WebGPU: the screen never freezes,
// and several cores are used when the page is cross-origin isolated (sw.js adds the headers for that).
// Messages: { id, init: { bytes, single } } then { id, run: { feeds: { name: { type, data, dims } } } }.
// Every reply carries the same id.
import * as ort from './ort/ort.wasm.min.mjs';

let session;

const int64s = values => new Uint8Array(BigInt64Array.from(values.map(BigInt)).buffer);

function find(bytes, pattern, from) {
  for (let i = bytes.indexOf(pattern[0], from); i >= 0; i = bytes.indexOf(pattern[0], i + 1)) {
    let k = 1;
    while (k < pattern.length && bytes[i + k] === pattern[k]) k++;
    if (k === pattern.length) return i;
  }
  return -1;
}

// The photo engine is exported for two views at a time. This turns it into one view at a time, in place: the
// leading 2 of its shape constants, and of its declared input and output shapes, becomes 1.
function toSingleView(bytes) {
  for (const rest of [[16, 1024, 64], [1025, 3, 16, 64], [1025, 1024], [-1, -1]]) {
    const pattern = int64s([2, ...rest]);
    for (let i = find(bytes, pattern, 0); i >= 0; i = find(bytes, pattern, i + pattern.length)) bytes[i] = 1;
  }
  const declared = [
    [0x12, 0x12, 0x0a, 2, 0x08, 2, 0x0a, 2, 0x08, 3], // input pixel_values [2, 3, ...]
    [0x12, 0x04, 0x0a, 2, 0x08, 2],                   // output logit [2]
    [0x12, 0x09, 0x0a, 2, 0x08, 2, 0x0a, 3]           // output mask [2, ...]
  ];
  for (const pattern of declared) {
    const at = find(bytes, pattern, bytes.length - 100);
    if (at < 0) throw new Error('unexpected photo engine file');
    bytes[at + 5] = 1;
  }
}
self.onmessage = async ({ data: m }) => {
  try {
    if (m.init) {
      const bytes = new Uint8Array(m.init.bytes);
      if (m.init.single) toSingleView(bytes);
      session = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'], logSeverityLevel: 3 });
      self.postMessage({ id: m.id, ok: true, inputNames: session.inputNames, outputNames: session.outputNames, threads: ort.env.wasm.numThreads });
      return;
    }
    const feeds = {};
    for (const [name, f] of Object.entries(m.run.feeds)) feeds[name] = new ort.Tensor(f.type, f.data, f.dims);
    const name = session.outputNames[0];
    const out = await session.run(feeds, [name]);
    self.postMessage({ id: m.id, ok: true, data: out[name].data.slice() });
  } catch (e) {
    self.postMessage({ id: m.id, ok: false, error: String(e && e.message || e) });
  }
};
