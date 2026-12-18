// Live play in the browser: the JavaScript port of bomberwm.wm.play.LiveGame (with
// wm/canvas.py's tracker, fog and last-seen memory, and env/views.py's HUD). The game rules, the
// bots and the true arena come from fuse_web.wasm; the model is any async function, so node can
// test this file without a GPU. Frames are uint8 RGB, 272 x 272 for the arena. The context goes
// to the model as uint8 frames, where LiveGame keeps the model's float output: a difference of
// at most half a colour level.

export const S = 272, F = 2, TILE = 16, VIEW = 144, HALF = 72, QPX = 4;
export const STOP = 0, UP = 1, DOWN = 2, LEFT = 3, RIGHT = 4, BOMB = 5, NO_ACTION = 6, BOT = -1;
const HUD_MISS = 1;  // ticks a seat may stay unfound and still show as alive (play.py)
const COVER_REACH = 4, LOOSE = 0.08, PATCH = 8, FIX_PCT = 0, DIFF = 48, BOX_PCT = 0;  // play.py
const CELLS = S / TILE;
const GIVE_UP = 16, SEARCH = 8, STEP = 4, MISS = 0.05;  // canvas.py
const STEER = 2, CELL = 16 * QPX;
const AXIS = {[UP]: [1, -1], [DOWN]: [1, 1], [LEFT]: [0, -1], [RIGHT]: [0, 1]};
const HEAD_X = [2, 20, 108, 126], CLOCK_X = (VIEW - 36) / 2, ORANGE = [247, 130, 0];
const FRAME = S * S * 3, LATENT = F * FRAME;
/** px q (its RGB offset in ref) of img, from offset o, is more than d levels off ref in a channel. */
const differs = (img, o, ref, q, d) => Math.abs(img[o + q] - ref[q]) > d ||
  Math.abs(img[o + q + 1] - ref[q + 1]) > d || Math.abs(img[o + q + 2] - ref[q + 2]) > d;

/** fuse_web.wasm with the atlases from atlas.bin (tools/export_web.py) in its memory. */
export async function loadWasm(wasmBytes, atlasBytes, meta) {
  const {instance} = await WebAssembly.instantiate(wasmBytes, {});
  const w = instance.exports;
  const ptr = w.atlas_buffer(atlasBytes.byteLength);
  new Uint8Array(w.memory.buffer, ptr, atlasBytes.byteLength).set(new Uint8Array(atlasBytes));
  const at = meta.atlas;
  w.set_atlas(at.ground[0], at.item[0], at.flame[0], at.bomb[0], at.agent[0]);
  return w;
}

/** The atlases the page draws with: [offset, shape] in meta.atlas -> Uint8Array views. */
export function atlases(atlasBytes, meta) {
  const out = {};
  for (const [name, [at, shape]] of Object.entries(meta.atlas)) {
    out[name] = new Uint8Array(atlasBytes, at, shape.reduce((a, b) => a * b, 1));
  }
  return out;
}

/** The 4 facings of each seat as the tracker compares them: for each of the 16 sprites the
 * offsets (y * 16 + x) of its opaque pixels and their RGB. canvas.bomber_sprites. */
function bomberSprites(agent) {
  const out = [];
  for (let k = 1; k <= 16; k++) {  // index 0 is the empty sprite
    const at = [], rgb = [];
    for (let p = 0; p < TILE * TILE; p++) {
      const q = (k * TILE * TILE + p) * 4;
      if (agent[q + 3] > 0) { at.push(p); rgb.push(agent[q], agent[q + 1], agent[q + 2]); }
    }
    out.push({at: Int32Array.from(at), rgb: Int32Array.from(rgb)});
  }
  return out;
}

/** canvas.find_bombers for one arena: each seat's sprite within reach[i] px (Chebyshev) of its
 * last place, the best facing at each offset, offsets in row order (dy, then dx) and the first
 * best kept. Errors are mean squared [0, 1] colours over the sprite's opaque pixels, outside the
 * arena black. A seat whose best error is above MISS keeps its last place. */
export function findBombers(arena, last, reach, sprites, miss = MISS) {
  const px = [], found = [];
  for (let i = 0; i < 4; i++) {
    const [lx, ly] = last[i], r = reach[i];
    let best = Infinity, mx = 0, my = 0;
    for (let dy = -r; dy <= r; dy++) {
      for (let dx = -r; dx <= r; dx++) {
        const top = ly + dy - TILE / 2, left = lx + dx - TILE / 2;
        for (let f = 0; f < 4; f++) {
          const {at, rgb} = sprites[i * 4 + f];
          const scale = 255 * 255 * at.length * 3;
          // only a match at or below miss counts, and only one better than the best so far
          const stop = Math.min(best, miss) * scale;
          let sum = 0, k = 0;
          for (; k < at.length; k++) {
            const y = top + (at[k] >> 4), x = left + (at[k] & 15);
            const inside = y >= 0 && x >= 0 && y < S && x < S;
            const o = (y * S + x) * 3;
            for (let c = 0; c < 3; c++) {
              const d = (inside ? arena[o + c] : 0) - rgb[3 * k + c];
              sum += d * d;
            }
            if (sum > stop) break;
          }
          if (k === at.length && sum / scale < best) { best = sum / scale; mx = dx; my = dy; }
        }
      }
    }
    found.push(best <= miss);
    px.push(best <= miss ? [lx + mx, ly + my] : [lx, ly]);
  }
  return {px, found};
}

/** canvas.track over the F frames of a latent: the px of each bomber in each frame, and the
 * misses for the next latent. A seat that is not found but was within 1 tile of a found bomber is
 * hidden behind it and moves with it; else its search grows by STEP a tick up to GIVE_UP. */
export function track(frames, start, misses, sprites) {
  let px = start.map(p => [...p]);
  misses = [...misses];
  const out = [];
  for (const arena of frames) {
    const reach = misses.map(m => m <= GIVE_UP ? SEARCH + STEP * m : SEARCH);
    const {px: next, found} = findBombers(arena, px, reach, sprites);
    const now = [];
    for (let i = 0; i < 4; i++) {
      let near = Infinity, j = -1;
      for (let k = 0; k < 4; k++) {
        const gap = Math.max(Math.abs(px[i][0] - px[k][0]), Math.abs(px[i][1] - px[k][1]));
        if (k !== i && found[k] && gap <= TILE && gap < near) { near = gap; j = k; }
      }
      const hidden = !found[i] && misses[i] === 0 && j >= 0;
      now.push(hidden ? [px[i][0] + next[j][0] - px[j][0], px[i][1] + next[j][1] - px[j][1]]
                      : next[i]);
      misses[i] = found[i] || hidden ? 0 : misses[i] + 1;
    }
    px = now;
    out.push(px);
  }
  return {px: out, misses};
}

/** frames.in_view: the arena pixels inside at least one of the 4 views at px, as a mask. */
export function inView(px) {
  const mask = new Uint8Array(S * S);
  for (const [x, y] of px) {
    const x0 = Math.max(0, x - HALF), x1 = Math.min(S, x + HALF);
    for (let r = Math.max(0, y - HALF); r < Math.min(S, y + HALF); r++) {
      mask.fill(1, r * S + x0, r * S + Math.max(x0, x1));
    }
  }
  return mask;
}

/** The frame with black (the fog) outside the views at px, as training sees it. */
function fog(frame, px) {
  const mask = inView(px), out = new Uint8Array(FRAME);
  for (let p = 0; p < S * S; p++) {
    if (mask[p]) { out[3 * p] = frame[3 * p]; out[3 * p + 1] = frame[3 * p + 1]; out[3 * p + 2] = frame[3 * p + 2]; }
  }
  return out;
}

/** canvas.last_seen, one frame at a time: each pixel's newest sight (a channel above 0: pure
 * black keeps the older value, as in training) and the frame that showed it. */
export class LastSeen {
  constructor() { this.value = new Uint8Array(FRAME); this.at = new Int32Array(S * S).fill(-1); }

  add(frame, k) {
    for (let p = 0; p < S * S; p++) {
      const o = 3 * p;
      if (frame[o] | frame[o + 1] | frame[o + 2]) {
        this.value[o] = frame[o]; this.value[o + 1] = frame[o + 1]; this.value[o + 2] = frame[o + 2];
        this.at[p] = k;
      }
    }
  }

  /** The memory picture: pixels last seen at frame `since` or later, else fog. */
  since(since, out) {
    for (let p = 0; p < S * S; p++) {
      const o = 3 * p, keep = this.at[p] >= since;
      out[o] = keep ? this.value[o] : 0; out[o + 1] = keep ? this.value[o + 1] : 0;
      out[o + 2] = keep ? this.value[o + 2] : 0;
    }
  }
}

/** A round's result from the bombers alive at its end, after the play-on: the winner's seat (-1
 * for none), a title and the reason. me: your seat, or -1 when watching. So a bomber that a blast
 * of the play-on catches does not win. */
export function roundResult(alive, me) {
  const left = [0, 1, 2, 3].filter(i => alive[i]);
  if (me >= 0 && !alive[me]) return {seat: -1, title: "You lose", why: "a blast caught you"};
  if (left.length === 1) {
    const [w] = left;
    return w === me ? {seat: w, title: "You win", why: "you are the last bomber standing"}
      : {seat: w, title: `Bomber ${w + 1} wins`, why: "the last one standing"};
  }
  if (!left.length) return {seat: -1, title: "Draw", why: "no bomber is left"};
  return {seat: -1, title: "Time up", why: `a draw, with ${left.length} bombers left`};
}

/** views.view_hud: (16, 144, 3) with the 4 heads (grey when dead) and the clock. */
export function hud(tick, alive, atl, game) {
  const bar = new Uint8Array(TILE * VIEW * 3);
  for (let p = 0; p < TILE * VIEW; p++) bar.set(ORANGE, 3 * p);
  for (let a = 0; a < 4; a++) {
    const head = (a * 2 + (alive[a] ? 0 : 1)) * TILE * TILE * 3;
    for (let y = 0; y < TILE; y++) {
      bar.set(atl.head.subarray(head + y * TILE * 3, head + (y + 1) * TILE * 3), (y * VIEW + HEAD_X[a]) * 3);
    }
  }
  const maxS = Math.floor(game.max_ticks / game.ticks_per_second);
  const sec = Math.min(Math.max(Math.floor((game.max_ticks - tick) / game.ticks_per_second), 0), maxS);
  for (let y = 0; y < 14; y++) {
    const row = (sec * 14 + y) * 36 * 3;
    bar.set(atl.clock.subarray(row, row + 36 * 3), ((y + 1) * VIEW + CLOCK_X) * 3);
  }
  return bar;
}

/** frames.crop_views for one bomber under the HUD: (160, 144, 3), black outside the arena. */
export function view(arena, [x, y], bar) {
  const out = new Uint8Array((TILE + VIEW) * VIEW * 3);
  out.set(bar);
  for (let r = 0; r < VIEW; r++) {
    const ay = y - HALF + r;
    if (ay < 0 || ay >= S) continue;
    const x0 = Math.max(0, x - HALF), x1 = Math.min(S, x + HALF);
    if (x1 <= x0) continue;
    out.set(arena.subarray((ay * S + x0) * 3, (ay * S + x1) * 3), ((TILE + r) * VIEW + x0 - (x - HALF)) * 3);
  }
  return out;
}

/** One game. step(keys) -> the F frames of the new latent, each the 4 views (160, 144, 3).
 * keys: an action per seat, or BOT. model(ctx, C, into) -> the new latent's frames, where ctx
 * holds C latents of F uint8 frames and into the (C + 1) x 4 actions into each latent. */
export class LiveGame {
  constructor(w, model, meta, atl, seed) {
    this.w = w; this.model = model; this.meta = meta; this.atl = atl;
    this.window = meta.window; this.memory = meta.memory;
    this.sprites = bomberSprites(atl.agent);
    this.cover = new Uint8Array(TILE * TILE);  // any bomber's sprite pixels
    for (const {at} of this.sprites) for (const p of at) this.cover[p] = 1;
    this.steps = 0;
    w.new_game(seed >>> 0);
    this.resync();
  }

  get done() { return this.w.done() === 1; }

  /** The true game's newest latent: frame f's arena (copied out of wasm memory) and px. */
  trueArena(f) {
    const ptr = this.w.render(f);
    return new Uint8Array(this.w.memory.buffer, ptr, FRAME).slice();
  }

  truePx(f) { return [0, 1, 2, 3].map(i => [this.w.pos(f, i, 0) >> 2, this.w.pos(f, i, 1) >> 2]); }

  /** The cells (16 px) that a frame shows wrong take the true arena: fogged in the newest latent,
   * unfogged on the screen (LiveGame._fix_cells, FIX_PCT). Only px in view at the true places of
   * that frame (where the screen cuts it) count, a cell with any of them counts, and the px under
   * a live bomber's sprite neither count nor change. The screen frames count too, by screenDiff
   * (patch). Returns the count of cells. */
  fixCells(screen, places, raws, truths, screenDiff) {
    const newest = this.latents[this.latents.length - 1], at = places[F - 1], alive = this.alive();
    const cover = new Uint8Array(S * S);
    for (const [x, y] of [...at.filter((_, i) => alive[i]), ...this.bombers.filter((_, i) => alive[i])]) {
      for (let p = 0; p < TILE * TILE; p++) {
        const r = y - TILE / 2 + (p >> 4), c = x - TILE / 2 + (p & 15);
        if (this.cover[p] && r >= 0 && c >= 0 && r < S && c < S) cover[r * S + c] = 1;
      }
    }
    const bad = new Set();
    for (let f = 0; f < F; f++) {
      const seen = inView(places[f]), o = f * FRAME;
      const open = new Int32Array(CELLS * CELLS), differ = new Int32Array(CELLS * CELLS);
      for (let p = 0; p < S * S; p++) {
        if (!seen[p] || cover[p]) continue;
        const k = Math.floor(p / S / TILE) * CELLS + Math.floor((p % S) / TILE), q = 3 * p;
        open[k]++;
        if (differs(newest, o, truths[f], q, DIFF) || differs(screen, o, raws[f], q, screenDiff)) differ[k]++;
      }
      for (let k = 0; k < CELLS * CELLS; k++) if (differ[k] * 100 > FIX_PCT * open[k]) bad.add(k);
    }
    for (let f = 0; f < F && bad.size; f++) {
      const raw = raws[f], fogged = truths[f];
      for (const k of bad) {
        const r0 = Math.floor(k / CELLS) * TILE, c0 = (k % CELLS) * TILE;
        for (let r = r0; r < r0 + TILE; r++) {
          for (let p = r * S + c0; p < r * S + c0 + TILE; p++) {
            if (cover[p]) continue;
            const q = 3 * p, to = f * FRAME + q;
            newest[to] = fogged[q]; newest[to + 1] = fogged[q + 1]; newest[to + 2] = fogged[q + 2];
            screen[to] = raw[q]; screen[to + 1] = raw[q + 1]; screen[to + 2] = raw[q + 2];
          }
        }
      }
    }
    return bad.size;
  }

  /** (4,) the bombers alive in the true game. */
  alive() { return [0, 1, 2, 3].map(i => this.w.alive(F - 1, i) === 1); }

  /** Start the model from the true game's newest latent: its context and the bombers. */
  resync() {
    const latent = new Uint8Array(LATENT);
    for (let f = 0; f < F; f++) latent.set(fog(this.trueArena(f), this.truePx(f)), f * FRAME);
    this.latents = [latent];  // the newest window - 1, as LiveGame's context
    this.total = 1;  // latents since the start
    this.seen = new LastSeen();
    this.memAt = -1;  // the latent whose memory picture this.mem holds
    this.mem = new Uint8Array(LATENT);
    this.bombers = this.truePx(F - 1);
    const alive = this.alive();
    this.misses = alive.map(a => a ? 0 : GIVE_UP + 1);  // never take a dead seat as hidden
    this.into = [[NO_ACTION, NO_ACTION, NO_ACTION, NO_ACTION]];
  }

  /** The action for a person's held move keys (newest last), with corner help: LiveGame.steer. */
  steer(seat, held) {
    if (!held.length) return STOP;
    const w = this.w, want = held[held.length - 1];
    if (w.moves(seat, want, 0, want)) return want;
    const axis = 1 - AXIS[want][0];
    const pos = w.pos(F - 1, seat, axis);
    const [lo, hi] = axis === 0 ? [LEFT, RIGHT] : [UP, DOWN];
    const mod = (a, b) => ((a % b) + b) % b;
    const gap = {[lo]: mod(pos - CELL / 2, CELL), [hi]: mod(CELL / 2 - pos, CELL)};
    const leads = [want, ...[lo, hi].filter(k => gap[k] > 0 && gap[k] <= CELL / 2)
      .sort((a, b) => gap[a] - gap[b])];
    for (let n = 1; n <= STEER; n++) {
      for (const lead of leads) if (w.moves(seat, lead, n, want)) return lead;
    }
    for (let k = held.length - 2; k >= 0; k--) if (w.moves(seat, held[k], 0, held[k])) return held[k];
    return want;
  }

  /** A live bomber that is unfound takes its true place, found, when the true arena (truth)
   * does not show it either or the model's frame (drawn) shows it there worn: LiveGame._uncover.
   * alive: the seats alive in the true game. */
  uncover(last, misses, truth, drawn, alive) {
    const at = this.truePx(F - 1), reach = [0, 1, 2, 3].map(() => COVER_REACH);
    const {found: shown} = findBombers(truth, at, reach, this.sprites);
    const {found: worn} = findBombers(drawn, at, reach, this.sprites, LOOSE);
    const covered = misses.map((m, i) => m > 0 && alive[i] && (!shown[i] || worn[i]));
    return {last: last.map((p, i) => covered[i] ? at[i] : p),
            misses: misses.map((m, i) => covered[i] ? 0 : m)};
  }

  /** A live bomber that the model lost, or draws more than PATCH px from its true place, goes
   * back to it: in the newest latent, the cells under its sprite at its tracked and at its true
   * place take the true arena, fogged as at a resync, and the tracker takes the true place, found:
   * LiveGame._patch. A bomber that died in the true game gets the same patch at its death, and
   * again whenever the model draws it again (found), then counts as dead. A live bomber whose box
   * the model draws wrong in a frame (BOX_PCT) gets the same patch, over its true places in both
   * frames: the boxes at its true places and at its tracked place, as fixCells leaves the px under
   * them to the patch. The screen frames get the same pixels. Returns the patched seats.
   * screenDiff: the levels a screen px may be off; 0 when the screen frames hold only sprite
   * colours (export_web.py), as some are under DIFF apart: a near colour shows as a flashing px. */
  patch(screen, places, raws, truths, screenDiff) {
    const at = places[F - 1], alive = this.alive(), newest = this.latents[this.latents.length - 1];
    const off = i => Math.max(Math.abs(this.bombers[i][0] - at[i][0]), Math.abs(this.bombers[i][1] - at[i][1]));
    const boxOff = (img, f, ref, [x, y], d) => {  // more than BOX_PCT % of the 16 px box is off
      let n = 0, bad = 0;
      for (let r = Math.max(0, y - TILE / 2); r < Math.min(S, y + TILE / 2); r++) {
        for (let c = Math.max(0, x - TILE / 2); c < Math.min(S, x + TILE / 2); c++, n++) {
          if (differs(img, f * FRAME, ref, 3 * (r * S + c), d)) bad++;
        }
      }
      return bad * 100 > BOX_PCT * n;
    };
    // the screen shows each px at its nearest sprite colour (export_web.py), so a raw px near the
    // true colour can show a far one: both count (play.py has no snap, its screen is the raw frame)
    const boxes = i => [...places.map(p => p[i]), this.bombers[i]];
    const wrong = i => places.some((_, f) => boxes(i).some(b => boxOff(newest, f, truths[f], b, DIFF) ||
      boxOff(screen, f, raws[f], b, screenDiff)));
    const far = [0, 1, 2, 3].filter(i => alive[i]
      ? (this.misses[i] === 0 && off(i) > PATCH) || this.misses[i] > HUD_MISS || wrong(i)
      : this.misses[i] <= GIVE_UP);  // died now, or drawn again: a ghost
    if (!far.length) return far;
    const cells = v => [Math.floor((v - TILE / 2) / TILE) * TILE, (Math.floor((v + TILE / 2 - 1) / TILE) + 1) * TILE];
    for (let f = 0; f < F; f++) {
      const truth = truths[f];
      for (const [x, y] of far.flatMap(i => [this.bombers[i], ...places.map(p => p[i])])) {
        const [r0, r1] = cells(y).map(v => Math.min(S, Math.max(0, v)));
        const [c0, c1] = cells(x).map(v => Math.min(S, Math.max(0, v)));
        for (let r = r0; r < r1; r++) {
          const row = truth.subarray((r * S + c0) * 3, (r * S + c1) * 3), to = f * FRAME + (r * S + c0) * 3;
          newest.set(row, to);
          screen.set(row, to);
        }
      }
    }
    this.bombers = this.bombers.map((p, i) => far.includes(i) ? at[i] : p);
    this.misses = this.misses.map((m, i) => !far.includes(i) ? m : alive[i] ? 0 : GIVE_UP + 1);
    return far;
  }

  /** The window's first latent: each pixel at its last sight over up to `memory` latents before
   * (rollout.memory_latent), from the oldest context latent's 2 frames. */
  memoryLatent(p) {
    if (p !== this.memAt) {
      for (let q = this.memAt + 1; q <= p; q++) {  // p grows by at most 1 a step
        const latent = this.latents[q - (this.total - this.latents.length)];
        for (let f = 0; f < F; f++) {
          this.seen.add(latent.subarray(f * FRAME, (f + 1) * FRAME), q * F + f);
          if (q === p) this.seen.since(Math.max(0, p - this.memory) * F, this.mem.subarray(f * FRAME));
        }
      }
      this.memAt = p;
    }
    return this.mem;
  }

  async step(keys) {
    if (this.done) throw new Error("the game is over: start a new one");
    const w = this.w, alive = this.alive();
    // a dead seat plays STOP, as in the data
    const act = keys.map((k, i) => !alive[i] ? STOP : k === BOT ? w.bot(i) : k);
    w.step(...act);
    this.steps++;
    const into = [...this.into, act].slice(-this.window);
    into[0] = [NO_ACTION, NO_ACTION, NO_ACTION, NO_ACTION];  // as in training
    const c = this.latents.length;  // context latents, at most window - 1
    const ctx = new Uint8Array(c * LATENT);
    if (this.memory) ctx.set(this.memoryLatent(this.total - c));
    else ctx.set(this.latents[0]);
    for (let k = 1; k < c; k++) ctx.set(this.latents[k], k * LATENT);
    this.ctx = ctx;  // for the tests
    // the model's frames, and the same frames for the screen (export_web.py: sprite colours):
    // one draw, as LiveGame.step
    const now = this.alive();
    const out = await this.model(ctx, c, Int32Array.from(into.flat()));
    const raw = out.frames ?? out, screen = out.shown ?? raw;
    const frames = [0, 1].map(f => raw.subarray(f * FRAME, (f + 1) * FRAME));
    const tracked = track(frames, this.bombers, this.misses, this.sprites), px = tracked.px;
    let last = px[F - 1], misses = tracked.misses;
    if (misses.some((m, i) => m > 0 && now[i])) {  // the true arena only when it can matter
      ({last, misses} = this.uncover(last, misses, this.trueArena(F - 1), frames[F - 1], now));
    }
    const shown = [0, 1].map(f => screen.subarray(f * FRAME, (f + 1) * FRAME));
    this.bombers = last;
    this.misses = misses;
    const fogged = new Uint8Array(LATENT);
    for (let f = 0; f < F; f++) fogged.set(fog(frames[f], px[f]), f * FRAME);
    this.latents = [...this.latents, fogged].slice(-(this.window - 1));
    this.total++;
    this.into = into.slice(-(this.window - 1));
    const places = [...Array(F).keys()].map(f => this.truePx(f));  // the true arena, as patch and fixCells see it
    const raws = places.map((_, f) => this.trueArena(f)), truths = raws.map((r, f) => fog(r, places[f]));
    const screenDiff = out.shown ? 0 : DIFF;  // shown holds only sprite colours: compare it exactly
    this.patch(screen, places, raws, truths, screenDiff);  // the screen shows the patch at once: no blink
    this.fixed = this.fixCells(screen, places, raws, truths, screenDiff);
    const heads = this.misses.map(m => m <= HUD_MISS);  // after patch, as play.py _hud
    const ticks = [Math.max(2 * this.steps - 1, 0), 2 * this.steps];
    return shown.map((arena, f) => {  // after patch and fixCells: shown is a view of screen
      const bar = hud(ticks[f], heads, this.atl, this.meta.game);
      return [0, 1, 2, 3].map(i => view(arena, places[f][i], bar));  // at the true places, as play.py
    });
  }
}
