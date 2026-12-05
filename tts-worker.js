/* tts-worker.js — Kokoro TTS runs in a Web Worker so the page never freezes.
   The voice model (~88 MB) still downloads once and is cached, but inference
   happens off the main thread, so scrolling and buttons stay responsive.

   Protocol (postMessage):
   main -> {type:"ping"}              worker -> {type:"pong"}
   main -> {type:"load"}              worker -> {type:"progress", pct, mb, totalMb}
                                      ... then {type:"ready"} | {type:"error", message}
   main -> {type:"generate", id, text, voice, speed}
                                      worker -> {type:"chunk", id, index, total} per chunk
                                      ... then {type:"done", id, samples, sampleRate}
                                      | {type:"cancelled", id} | {type:"error", message}
   main -> {type:"cancel"}            (flag checked between chunks)
   main -> {type:"mp3", samples, sampleRate}
                                      worker -> {type:"mp3done", buffer} | {type:"error", message}
*/
import { KokoroTTS } from "./kokoro.web.js";

let tts = null;
let loadPromise = null;
let cancelRequested = false;
const fileProgress = {};

function overallProgress() {
  let loaded = 0, total = 0;
  for (const k of Object.keys(fileProgress)) {
    loaded += fileProgress[k].loaded || 0;
    total += fileProgress[k].total || 0;
  }
  return total > 0 ? (loaded / total) * 100 : 0;
}

function loadModel() {
  if (tts) return Promise.resolve(tts);
  if (loadPromise) return loadPromise;
  loadPromise = (async () => {
    const model = await KokoroTTS.from_pretrained(
      "onnx-community/Kokoro-82M-v1.0-ONNX",
      {
        dtype: "q8",
        device: "wasm",
        progress_callback: (p) => {
          if (p && p.status === "progress" && p.file) {
            fileProgress[p.file] = { loaded: p.loaded || 0, total: p.total || 0 };
            const pct = overallProgress();
            let mb = 0, totMb = 0;
            for (const k of Object.keys(fileProgress)) {
              mb += (fileProgress[k].loaded || 0) / 1048576;
              totMb += (fileProgress[k].total || 0) / 1048576;
            }
            self.postMessage({ type: "progress", pct, mb, totalMb: totMb });
          }
        }
      }
    );
    tts = model;
    return model;
  })();
  loadPromise.catch(() => { loadPromise = null; for (const k of Object.keys(fileProgress)) delete fileProgress[k]; });
  return loadPromise;
}

function splitText(text, maxLen) {
  const clean = text.replace(/\s+/g, " ").trim();
  const sentences = clean.match(/[^.!?…।]+[.!?…।]+["'”’)]*\s*|[^.!?…।]+$/g) || [clean];
  const chunks = [];
  let cur = "";
  const re = new RegExp(".{1," + maxLen + "}(?=\\s)|.{1," + maxLen + "}$", "g");
  sentences.forEach((s) => {
    s = s.trim();
    if (!s) return;
    if (s.length > maxLen) {
      if (cur) { chunks.push(cur); cur = ""; }
      const parts = s.match(re) || [s];
      parts.forEach((p) => chunks.push(p.trim()));
      return;
    }
    if ((cur + " " + s).trim().length <= maxLen) { cur = (cur + " " + s).trim(); }
    else { if (cur) chunks.push(cur); cur = s; }
  });
  if (cur) chunks.push(cur);
  return chunks.filter(Boolean);
}

self.onmessage = async (ev) => {
  const msg = ev.data || {};
  try {
    if (msg.type === "ping") { self.postMessage({ type: "pong" }); return; }
    if (msg.type === "cancel") { cancelRequested = true; return; }
    if (msg.type === "load") {
      await loadModel();
      self.postMessage({ type: "ready" });
      return;
    }
    if (msg.type === "generate") {
      cancelRequested = false;
      const model = await loadModel();
      const chunks = splitText(String(msg.text || ""), 200);
      const voice = msg.voice || "af_heart";
      const speed = typeof msg.speed === "number" ? msg.speed : 1;
      const all = [];
      let totalLen = 0, rate = 24000;
      for (let i = 0; i < chunks.length; i++) {
        if (cancelRequested) {
          self.postMessage({ type: "cancelled", id: msg.id });
          return;
        }
        const audio = await model.generate(chunks[i], { voice, speed });
        rate = audio.sampling_rate || 24000;
        all.push(audio.audio);
        totalLen += audio.audio.length;
        self.postMessage({ type: "chunk", id: msg.id, index: i, total: chunks.length });
      }
      const merged = new Float32Array(totalLen);
      let pos = 0;
      for (const a of all) { merged.set(a, pos); pos += a.length; }
      self.postMessage({ type: "done", id: msg.id, samples: merged, sampleRate: rate }, [merged.buffer]);
      return;
    }
    if (msg.type === "mp3") {
      const m = await import("https://cdn.jsdelivr.net/npm/@breezystack/lamejs@1.2.7/+esm");
      const E = m.Mp3Encoder || (m.default && m.default.Mp3Encoder) || m.default;
      if (!E) throw new Error("MP3 encoder load nahi hua");
      const samples = msg.samples;
      const sampleRate = msg.sampleRate || 24000;
      const enc = new E(1, sampleRate, 128);
      const parts = [];
      const block = 1152;
      for (let i = 0; i < samples.length; i += block) {
        const chunk = samples.subarray(i, Math.min(samples.length, i + block));
        const int16 = new Int16Array(chunk.length);
        for (let j = 0; j < chunk.length; j++) {
          const v = Math.max(-1, Math.min(1, chunk[j]));
          int16[j] = v < 0 ? v * 0x8000 : v * 0x7fff;
        }
        const d = enc.encodeBuffer(int16);
        if (d && d.length) parts.push(new Uint8Array(d));
      }
      const end = enc.flush();
      if (end && end.length) parts.push(new Uint8Array(end));
      const blob = new Blob(parts, { type: "audio/mpeg" });
      const buffer = await blob.arrayBuffer();
      self.postMessage({ type: "mp3done", buffer }, [buffer]);
      return;
    }
  } catch (err) {
    self.postMessage({ type: "error", message: (err && err.message) ? String(err.message) : "Worker error" });
  }
};
