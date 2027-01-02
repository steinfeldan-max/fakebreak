// Runs a detection engine in the background, so the screen doesn't freeze: on the graphics card (init.gpu is the address
// of the WebGPU build of ONNX Runtime), or on the processor for phones without WebGPU, where several cores are used when
// the page is cross-origin isolated (sw.js adds the headers for that).
// Messages: { id, vad: { bytes, audio } } finds speech; or { id, init: { bytes, single, gpu } } then { id, run: { feeds: { name: { type, data, dims } } } }.
// Every reply carries the same id.
let ort, session;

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
// Speech probability for every 32 ms of 16 kHz audio (Silero v5: 512 samples + 64 samples of context).
async function speechProbs({ bytes, audio }) {
  const vad = await ort.InferenceSession.create(new Uint8Array(bytes), { executionProviders: ['wasm'], logSeverityLevel: 3 });
  let state = new ort.Tensor('float32', new Float32Array(256), [2, 1, 128]);
  const sr = new ort.Tensor('int64', BigInt64Array.from([16000n]), []);
  const probs = [];
  for (let s = 0; s + 512 <= audio.length; s += 512) {
    const chunk = new Float32Array(576);
    if (s) chunk.set(audio.subarray(s - 64, s), 0);
    chunk.set(audio.subarray(s, s + 512), 64);
    const out = await vad.run({ input: new ort.Tensor('float32', chunk, [1, 576]), state, sr });
    probs.push(out.output.data[0]);
    state = out.stateN;
  }
  return probs;
}

self.onmessage = async ({ data: m }) => {
  try {
    // The runtime from another site must be exactly the file we tested.
    if (!ort && m.init && m.init.gpu) await (await fetch(m.init.gpu, { integrity: m.init.gpuHash })).arrayBuffer();
    if (!ort) ort = await import(m.init && m.init.gpu || './ort/ort.wasm.min.mjs');
    if (m.vad) {
      ort.env.wasm.numThreads = 1; // tiny model: more cores only cost memory
      self.postMessage({ id: m.id, ok: true, probs: await speechProbs(m.vad) });
      return;
    }
    if (m.init) {
      const bytes = new Uint8Array(m.init.bytes);
      if (m.init.single) toSingleView(bytes);
      if (m.init.gpu || m.init.oneCore) ort.env.wasm.numThreads = 1;
      session = await ort.InferenceSession.create(bytes, { executionProviders: [m.init.gpu ? 'webgpu' : 'wasm'], logSeverityLevel: 3 });
      self.postMessage({ id: m.id, ok: true, inputNames: session.inputNames, outputNames: session.outputNames, threads: ort.env.wasm.numThreads });
      return;
    }
    const feeds = {};
    for (const [name, f] of Object.entries(m.run.feeds)) feeds[name] = new ort.Tensor(f.type, f.data, f.dims);
    const name = session.outputNames[0], mask = m.run.mask && session.outputNames.includes('mask');
    const out = await session.run(feeds, mask ? [name, 'mask'] : [name]);
    self.postMessage({ id: m.id, ok: true, data: out[name].data.slice(), mask: mask ? out.mask.data.slice() : undefined });
  } catch (e) {
    self.postMessage({ id: m.id, ok: false, error: String(e && e.message || e) });
  }
};
