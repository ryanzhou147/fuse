// Plays one game with site/play/game.js and fuse_web.wasm for tests/test_web.py: the "model"
// draws the true arena, as tests/test_wm_play.py's TrueArena. Reads {wasm, atlas, meta, seed,
// plan, resync, hide, hidden, lost, flaky, wrong, snap, snapped, edge, cellsnap, cover, covered,
// worn, speckle, drift, wore, ghost} as JSON on stdin;
// prints one JSON line per step: the actions, hashes of the views and of the model's context,
// the tracked bombers, the misses and the cells fixed.
import {createHash} from "node:crypto";
import {readFileSync} from "node:fs";
import {BOMB, BOT, LiveGame, atlases, loadWasm} from "../site/play/game.js";

const job = JSON.parse(readFileSync(0, "utf8"));
const meta = JSON.parse(readFileSync(job.meta, "utf8"));
const atlasBytes = readFileSync(job.atlas).buffer;
const w = await loadWasm(readFileSync(job.wasm), atlasBytes, meta);
const sha = (...parts) => {
  const h = createHash("sha1");
  for (const p of parts) h.update(p);
  return h.digest("hex");
};

let game;
const S = 272;
const within = ([a, b]) => a <= game.steps && game.steps < b;
const NEAR = v => v ^ 32;  // a near colour: 32 levels off in each channel, under DIFF
const speckle = (arena, [x, y], seat, n, paint = v => 255 - v) => {  // the seat's first n opaque px inverted
  for (const p of game.sprites[seat * 4].at.subarray(0, n)) {
    const o = ((y - 8 + (p >> 4)) * S + x - 8 + (p & 15)) * 3;
    for (let c = 0; c < 3; c++) arena[o + c] = paint(arena[o + c]);
  }
};
const stamp = (arena, x0, y0, {at, rgb}) => {  // a sprite with its top left at px (x0, y0)
  at.forEach((p, k) => {
    const r = y0 + (p >> 4), c = x0 + (p & 15);
    if (r >= 0 && c >= 0 && r < S && c < S) arena.set(rgb.subarray(3 * k, 3 * k + 3), (r * S + c) * 3);
  });
};
const dot = (arena, [x, y], dx, paint = (v, c) => c === 1 ? 0 : 255) => {  // one px (magenta) dx px
  const o = (y * S + (x + dx < S ? x + dx : x - dx)) * 3;  // right of (x, y), or left at the edge
  for (let c = 0; c < 3; c++) arena[o + c] = paint(arena[o + c], c);
};
const blank = (arena, [x, y]) => {  // a black tile over px (x, y)
  for (let r = Math.max(0, y - 8); r < Math.min(S, y + 8); r++) {
    arena.fill(0, (r * S + Math.max(0, x - 8)) * 3, (r * S + Math.min(S, x + 8)) * 3);
  }
};
// the true arena, with the bombers drawn wrong as test_web.py's TrueArena draws them
const model = async () => {
  const out = new Uint8Array(2 * S * S * 3);
  for (let f = 0; f < 2; f++) {
    const arena = game.trueArena(f), px = game.truePx(f);
    if (within(job.hide)) speckle(arena, px[job.hidden], job.hidden, job.lost);
    if (within(job.drift)) {  // too far, and a wrong box at its place
      if (f === 0) blank(arena, px[2]); else speckle(arena, px[2], 2, job.wore);
      stamp(arena, px[2][0] - 8, px[2][1] - 16 - 8 * f, game.sprites[2 * 4]);
    }
    if (within(job.worn) && f === 0) speckle(arena, px[3], 3, job.speckle);
    if (within(job.flaky) && f === 1) speckle(arena, px[3], 3, job.wrong);
    if (within(job.edge) && f === 0) dot(arena, px[0], 70);
    if (game.steps >= job.ghost) {  // a bomber the game killed is drawn alive at its place
      game.alive().forEach((a, seat) => {
        const [x, y] = game.truePx(f)[seat];
        if (!a) stamp(arena, x - 8, y - 8, game.sprites[seat * 4]);
      });
    }
    out.set(arena, f * S * S * 3);
  }
  const snap = within(job.snap), worn = within(job.worn), cellsnap = within(job.cellsnap);
  if (!snap && !worn && !cellsnap) return out;
  const shown = out.slice();
  if (cellsnap) dot(shown, game.truePx(0)[0], 32, NEAR);  // only the screen is off, a near colour
  if (snap) speckle(shown, game.truePx(0)[job.snapped], job.snapped, 1, NEAR);  // the same
  if (worn) speckle(shown, game.truePx(0)[3], 3, job.speckle);  // inverts it back: only the raw is off
  return {frames: out, shown};
};
game = new LiveGame(w, model, meta, atlases(atlasBytes, meta), job.seed);
const trueArena = game.trueArena.bind(game);
game.trueArena = f => {  // bot job.covered is not drawn in the true arena in job.cover steps
  const arena = trueArena(f);
  if (within(job.cover)) blank(arena, game.truePx(f)[job.covered]);
  return arena;
};
for (const [k, held] of job.plan.entries()) {
  // LiveGame (play.py) stops 10 steps after one bomber or none is left, game.js on the clock. Seed
  // 9 keeps 3 bombers to the end of the plan, so this test does not compare the round end.
  if (game.done || game.alive().filter(a => a).length <= 1) break;
  if (k === job.resync) game.resync();
  const person = held === "bomb" ? BOMB : game.steer(0, held);
  const frames = await game.step([person, BOT, BOT, BOT]);
  console.log(JSON.stringify({
    act: game.into.at(-1),
    views: sha(...frames.flat()), ctx: sha(game.ctx), bombers: game.bombers,
    misses: game.misses, fixed: game.fixed,
  }));
}
// patch() alone, after the plan: a live bomber tracked 6 px below its true place, its screen right
// but for one px of frame 1 under its tracked sprite, below the boxes at its true places
const seat = game.alive().indexOf(true), places = [0, 1].map(f => game.truePx(f));
const raws = places.map((_, f) => game.trueArena(f)), newest = game.latents.at(-1), FR = S * S * 3;
const screen = new Uint8Array(2 * FR), [x, y] = places[1][seat];
raws.forEach((r, f) => screen.set(r, f * FR));
const p = [...Array(32).keys()].map(k => 14 * 16 + k).find(k => game.cover[k]);
screen[FR + ((y - 2 + (p >> 4)) * S + x - 8 + (p & 15)) * 3] ^= 255;
game.bombers = game.bombers.map((b, i) => i === seat ? [x, y + 6] : b);
const far = game.patch(screen, places, raws, [0, 1].map(f => newest.subarray(f * FR, (f + 1) * FR)), 0);
console.log(JSON.stringify({tracked_patch: far.includes(seat)}));
