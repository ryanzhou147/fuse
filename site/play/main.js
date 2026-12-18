// The play page: the world model runs on this computer's GPU through ONNX Runtime Web (WebGPU),
// the game rules and bots in fuse_web.wasm, and game.js joins them as tools/play.py does
// for one person: where the model loses a bomber or draws one wrong, game.js copies the game into
// those tiles, so bombers die only in the game. Each bomber plays for itself, and a round ends when
// you die, when one bomber or none is left, or at the end of the clock.
import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.webgpu.min.mjs";
import {BOMB, BOT, LiveGame, VIEW, TILE, atlases, loadWasm, roundResult} from "./game.js";

const LATENT_MS = 100;  // game time of one step: 2 frames, 20 frames a second
const ROUND_PAUSE_MS = 3000;  // the end of a round and its reason stay on show before the next one
const AFTER_STEPS = 10;  // steps (1 s) a decided round plays on, so the blast that ended it shows
const TOKENS = 17 * 17, PATCH = 2 * 16 * 16 * 3;
const KEYS = {ArrowUp: 1, KeyW: 1, ArrowDown: 2, KeyS: 2, ArrowLeft: 3, KeyA: 3,
              ArrowRight: 4, KeyD: 4};  // e.code: the physical key, so Shift does not change it
const TOUCH = matchMedia("(pointer: coarse)").matches;  // phones: no keys, so watch only
const DEBUG = new URLSearchParams(location.search).has("debug");

const $ = id => document.getElementById(id);
const header = $("h"), status = $("s"), canvas = $("c"), ctx2d = canvas.getContext("2d");
const win = $("win"), head = $("head"), headCtx = head.getContext("2d");
let seat = TOUCH ? 0 : 1;  // the bomber you play, 0 to watch all 4
const held = [];  // move keys in press order; the newest one wins
let bomb = false;  // a bomb press waits for the next step, so it is never lost

function help() {
  header.textContent = TOUCH ? "Watching: playing needs a keyboard."
    : "Arrows or WASD to move. Space to place a bomb. 1 to 4 to select bomber characters. 0 to spectate.";
}

addEventListener("keydown", e => {
  if (e.ctrlKey || e.metaKey || e.altKey) return;  // Ctrl+2 switches tabs, not bombers
  const k = KEYS[e.code];
  if (k && !held.includes(k)) held.push(k);
  if (e.code === "Space" && !e.repeat) bomb = true;
  if (/^Digit[0-4]$/.test(e.code) && !e.repeat) { seat = Number(e.code.slice(5)); held.length = 0; if (!canvas.hidden) help(); }
  if (k || e.code === "Space") e.preventDefault();
});
addEventListener("keyup", e => { const i = held.indexOf(KEYS[e.code]); if (i >= 0) held.splice(i, 1); });
addEventListener("blur", () => { held.length = 0; });  // no keyup comes after a focus loss

async function fetchBytes(url, onProgress, size = 0) {  // size: Vercel sends no Content-Length
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  if (!onProgress || !size || !r.body) return r.arrayBuffer();
  const out = new Uint8Array(size);
  let at = 0;
  for (const reader = r.body.getReader(); ;) {
    const {done, value} = await reader.read();
    if (done) break;
    out.set(value, at);
    at += value.length;
    onProgress(at / size);
  }
  return out.buffer;
}

/** n standard normal numbers (Marsaglia's polar method). */
function gaussian(n) {
  const out = new Float32Array(n);
  for (let k = 0; k < n;) {
    const u = 2 * Math.random() - 1, v = 2 * Math.random() - 1, s = u * u + v * v;
    if (s >= 1 || s === 0) continue;
    const f = Math.sqrt(-2 * Math.log(s) / s);
    out[k++] = u * f;
    if (k < n) out[k++] = v * f;
  }
  return out;
}

function draw(views) {
  const grid = seat === 0, w = grid ? 2 * VIEW : VIEW, h = grid ? 2 * (TILE + VIEW) : TILE + VIEW;
  if (canvas.width !== w) { canvas.width = w; canvas.height = h; }
  const img = ctx2d.createImageData(w, h);
  for (const [i, v] of views.entries()) {
    if (!grid && i !== seat - 1) continue;
    const ox = grid ? (i % 2) * VIEW : 0, oy = grid ? (i >> 1) * (TILE + VIEW) : 0;
    for (let y = 0; y < TILE + VIEW; y++) {
      for (let x = 0; x < VIEW; x++) {
        const p = (y * VIEW + x) * 3, q = ((oy + y) * w + ox + x) * 4;
        img.data[q] = v[p]; img.data[q + 1] = v[p + 1]; img.data[q + 2] = v[p + 2]; img.data[q + 3] = 255;
      }
    }
  }
  ctx2d.putImageData(img, 0, 0);
}

// Each bomber's key pad (4 arrows, then the bomb button), lit by the action its last step played.
const PAD = '<polygon points="32,2 22,22 42,22"/><polygon points="32,62 22,42 42,42"/>' +
  '<polygon points="2,32 22,22 22,42"/><polygon points="62,32 42,22 42,42"/><circle cx="82" cy="32" r="10"/>';
const padEls = [0, 1, 2, 3].map(() => {
  const el = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  el.setAttribute("viewBox", "0 0 96 64");
  el.classList.add("pad");
  el.style.display = "none";
  el.innerHTML = PAD;
  $("pads").append(el);
  return el;
});

/** The pads of the views on show, at each view's lower left: act is UP 1 .. RIGHT 4, BOMB 5. */
function pads(act) {
  const grid = seat === 0;
  padEls.forEach((el, i) => {
    el.style.display = grid || i === seat - 1 ? "" : "none";
    el.style.width = grid ? "16%" : "32%";
    el.style.left = `${grid ? (i % 2) * 50 + 1.5 : 3}%`;
    el.style.bottom = `${grid ? (1 - (i >> 1)) * 50 + 1.5 : 3}%`;
    [...el.children].forEach((c, k) => c.classList.toggle("on", act[i] === k + 1));
  });
}

const sleep = ms => new Promise(r => setTimeout(r, ms));

/** The banner over the game at the end of a round: the winner's HUD head, the title and why. */
function showResult(r, atl) {
  $("who").textContent = r.title;
  $("why").textContent = r.why;
  head.hidden = r.seat < 0;
  if (r.seat >= 0) {
    const img = headCtx.createImageData(TILE, TILE), src = atl.head.subarray(r.seat * 2 * TILE * TILE * 3);
    for (let p = 0; p < TILE * TILE; p++) img.data.set([src[3 * p], src[3 * p + 1], src[3 * p + 2], 255], 4 * p);
    headCtx.putImageData(img, 0, 0);
  }
  win.hidden = false;
}

/** The GPU, or null. The first request can come back empty while the GPU process starts. */
async function adapter() {
  for (let k = 0; k < 3 && navigator.gpu; k++) {
    const a = await navigator.gpu.requestAdapter({powerPreference: "high-performance"});
    if (a) return a;
    await sleep(500);
  }
  return null;
}

async function main() {
  const gpu = await adapter();
  if (!gpu) {
    $("load").hidden = true;
    // Chrome on Linux turns WebGPU off by default; with only the first flag it gives a CPU adapter.
    const linux = /Linux/.test(navigator.userAgent) && !/Android/.test(navigator.userAgent);
    header.innerHTML = "This demo runs the model on your GPU, and this browser has no WebGPU. " +
      (linux ? "In Chrome on Linux, open chrome://flags, turn on \"Unsafe WebGPU Support\" and " +
        "\"Vulkan\", then relaunch Chrome. " : "Try Chrome or Edge on a computer. ") +
      "<a href=\"/\">Back to the video</a>";
    return;
  }
  const what = $("what"), bar = $("bar");
  what.textContent = "Downloading the model (68 MB)";
  ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
  ort.env.wasm.numThreads = 1;  // threads need cross-origin isolation; the GPU does the work
  ort.env.webgpu.adapter = gpu;
  const meta = await new Response(await fetchBytes("meta.json")).json();
  const [wasmBytes, atlasBytes, onnx] = await Promise.all([fetchBytes("fuse_web.wasm"),
    fetchBytes("atlas.bin"), fetchBytes("fuse.onnx", p => { bar.value = p; }, meta.onnx_bytes)]);
  what.textContent = "Starting the model on the GPU";
  bar.removeAttribute("value");
  const session = await ort.InferenceSession.create(onnx, {executionProviders: ["webgpu"]});
  const times = {noise: 0, run: 0, step: 0, n: 0};  // ?debug: ms per step in the console
  const model = async (ctx, c, into) => {
    const t0 = performance.now();
    const noise = gaussian(TOKENS * PATCH);
    const t1 = performance.now();
    const r = await session.run({
      ctx: new ort.Tensor("uint8", ctx, [c, 2, 272, 272, 3]),
      into: new ort.Tensor("int64", BigInt64Array.from(into, BigInt), [c + 1, 4]),
      noise: new ort.Tensor("float32", noise, [1, 1, TOKENS, PATCH]),
    });
    times.noise += t1 - t0; times.run += performance.now() - t1;
    return {frames: r.frames.data, shown: r.shown.data};
  };
  const w = await loadWasm(wasmBytes, atlasBytes, meta);
  const atl = atlases(atlasBytes, meta);
  const newGame = () => new LiveGame(w, model, meta, atl, (Math.random() * 2 ** 32) >>> 0);
  // The first steps of a game have 1 to window - 1 context latents: compile each size now.
  const warm = newGame();
  for (let c = 1; c < meta.window && !warm.done; c++) {
    what.textContent = `Starting the model on the GPU (${c} of ${meta.window - 1})`;
    await warm.step([BOT, BOT, BOT, BOT]);
  }
  $("load").hidden = true;
  canvas.hidden = false;
  help();

  let game = newGame(), ended = null, result = null, endAt = 0, endMe = -1, rate = 0, shown = 0;
  for (;;) {
    if (document.hidden) { await sleep(250); continue; }  // a hidden tab plays no steps
    const tic = performance.now();
    if (ended !== null) {
      if (tic - ended < ROUND_PAUSE_MS) { await sleep(50); continue; }
      win.hidden = true;  // first: a failed new game must not leave the old result up
      game = newGame(); ended = null; result = null; bomb = false;
    }
    const me = seat && game.alive()[seat - 1] ? seat - 1 : -1;  // -1 when watching: also a dead seat you pick
    const keys = [0, 1, 2, 3].map(i => i !== me ? BOT : bomb ? BOMB : game.steer(i, held));
    bomb = false;
    const frames = await game.step(keys);
    times.step += performance.now() - tic;
    if (DEBUG && ++times.n % 50 === 0) {
      console.log(`ms per step: all ${(times.step / 50).toFixed(1)}, model run ${(times.run / 50).toFixed(1)}, noise ${(times.noise / 50).toFixed(1)}`);
      times.noise = times.run = times.step = 0;
    }
    const alive = game.alive();
    const over = game.done || alive.filter(a => a).length <= 1 || (me >= 0 && !alive[me]);
    if (over && result === null) {
      result = roundResult(alive, me);
      endAt = game.steps + AFTER_STEPS;
      endMe = me;  // a seat key in the play-on must not change whose round it was
      if (DEBUG) console.log(`round over at step ${game.steps}, alive ${alive}`);
    }
    const n = ++shown;  // frame 1 half a step later, while the next step runs
    pads(game.into.at(-1));  // the 4 actions the step played, bots included
    draw(frames[0]);
    const half = Math.max(LATENT_MS, performance.now() - tic) / 2;
    setTimeout(() => { if (n === shown) draw(frames[1]); }, half);
    if (result !== null && (game.done || game.steps >= endAt)) {  // the play-on is over: who is left wins
      ended = performance.now();
      result = roundResult(game.alive(), endMe);
      showResult(result, atl);
    }
    await sleep(Math.max(0, tic + LATENT_MS - performance.now()));
    const r = 1000 / (performance.now() - tic);
    rate = rate ? 0.9 * rate + 0.1 * r : r;
    status.textContent = ended === null && rate < 8  // the banner alone tells a round's end
      ? "Your GPU is slower than the game, so it plays in slow motion." : "";
  }
}

main().catch(e => {
  $("load").hidden = true; canvas.hidden = true; $("pads").hidden = true;
  header.textContent = `The demo stopped: ${e.message}`;
  console.error(e);
});
