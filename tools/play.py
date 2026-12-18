"""Up to 4 people play physics Bomberman inside the world model, each in their own browser.

Open http://HOST:PORT/?seat=1 (seats 1 to 4) to play a bomber, or /?seat=0 to watch all 4 views. On
any page, keys 1 to 4 hop into that seat and 0 leaves it; the 4-view page keeps all 4 views. Arrows
or WASD move, space lays a bomb, R starts a new game, T shows the true game and the whole board
beside the model (a check: by default the page shows only the model). A seat with no key for KEEP s
goes back to the rule bots. The keys get corner help (LiveGame.steer). Where the model loses a
bomber or draws one wrong, LiveGame._patch copies the true game into those tiles. The game steps at
10 latents per second when the GPU keeps up, and shows each latent's 2 frames (20 per second). A
seat belongs to one page (its random id) while that page sends keys. At most MAX_VIEWERS pages
watch at once.

Run: uv run python tools/play.py CKPT [--host 100.x.y.z for Tailscale]
"""

import argparse
import io
import re
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import torch
from PIL import Image

from bomberwm.env.config import BOMB
from bomberwm.env.views import frame_grid
from bomberwm.wm.model import load
from bomberwm.wm.play import BOT, LiveGame

GAP = 8  # pixels between the model image and the true image
LATENT_S = 0.1  # game time of one latent
KEEP = 2.0  # s a seat stays with its person after the last key report
WAIT = 1.0  # s a /frame request waits for a new frame (none comes after a game ends)
HELD = 4  # move keys: codes 1 to 4, so at most 4 held at once
MAX_VIEWERS = 20  # pages that may watch at once: 20 frames of 12 to 24 KB a second each
VIEWER_S = 3.0  # s a page counts as watching after its last /frame request
PAGE_ID = re.compile(r"[a-z0-9]{8,32}")  # the random id of a page
FULL = b"The demo is full. Try again in a minute."

PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Fuse multiplayer</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>body{background:#000;color:#efefef;font:15px/1.5 Inter,system-ui,sans-serif;margin:0;
padding:16px;display:grid;justify-items:center;gap:10px;text-align:center}
img{image-rendering:pixelated;display:block;height:auto;width:min(100%,900px)}
#f{width:min(100%,calc(78vh * 288 / 320))}.truth #f{width:min(100%,calc(78vh * 584 / 320))}
p{margin:0;color:rgb(239 239 239 / .75)}</style>
</head><body><p id="h"></p><img id="f"><p id="s"></p>
<p id="bc" hidden>Whole board. Left: the model (it invents what nobody saw). Right: the game.</p>
<img id="b" hidden><script>
let seat = Number(new URLSearchParams(location.search).get("seat") || 0);
const grid = seat === 0;  // the 4-view page: it keeps all 4 views when you hop in
const view = () => grid ? 0 : seat;  // the seat whose views /frame sends, 0 for all 4
let truth = false;  // T: the true game and the whole board beside the model, as a check
const me = (Math.random().toString(36).slice(2) + Date.now().toString(36)).slice(0, 20);
let taken = 0;  // the seat that another page holds, after a refused key
let lastKey = Date.now();  // a seat with no key press for IDLE_MS, or a hidden tab, goes back
const IDLE_MS = 30000;
const TOUCH = matchMedia("(pointer: coarse)").matches;  // phones: no keys, so watch only
const KEYS_HELP = "Arrows or WASD move, space lays a bomb, R starts a new game.";
const header = () => document.getElementById("h").textContent =
  (taken ? `Bomber ${taken} is taken. ` : "") + (seat
  ? `You are bomber ${seat}. ${KEYS_HELP} 0 gives it back.`
  : TOUCH ? "Watching live. Playing needs a keyboard."
  : "Press 1, 2, 3 or 4 to play that bomber (1 2 on top, 3 4 below).") +
  (truth ? " Right: the real game. T hides it." : " T shows the real game.");
header();
// e.code names the physical key, so Shift and Caps Lock do not change it.
const KEYS = {ArrowUp: 1, KeyW: 1, ArrowDown: 2, KeyS: 2,
              ArrowLeft: 3, KeyA: 3, ArrowRight: 4, KeyD: 4};
const held = [];  // move keys in press order; the newest one wins
const send = (keys) => {
  const s = seat;
  fetch("/key", {method: "POST", body: `${me},${s},${keys}`}).then(r => {
    if (r.status === 409 && seat === s) { taken = s; seat = 0; held.length = 0; header(); }
  }).catch(() => {});
};
const moves = () => {  // all held keys, oldest first; the sends also keep the seat
  if (seat && (document.hidden || Date.now() - lastKey > IDLE_MS)) {
    seat = 0; held.length = 0; header();  // the bomber goes back to its bot after KEEP
  }
  if (seat) send(held.join(",") || 0);
};
addEventListener("keydown", e => {
  lastKey = Date.now();
  const k = KEYS[e.code];
  if (k && !held.includes(k)) { held.push(k); moves(); }  // now, not at the next interval
  if (e.code === "Space" && !e.repeat && seat) send(BOMB);
  if (/^Digit[0-4]$/.test(e.code) && !e.repeat) {  // the old seat stands, then a bot takes it
    held.length = 0; moves(); seat = Number(e.code.slice(5)); taken = 0; header();
  }
  if (e.code === "KeyR" && !e.repeat) fetch("/reset", {method: "POST"});
  if (e.code === "KeyT" && !e.repeat) {
    truth = !truth; header(); document.body.classList.toggle("truth", truth);
    if (!truth) for (const id of ["b", "bc"]) document.getElementById(id).hidden = true;
  }
  if (k || e.code === "Space") e.preventDefault();
});
addEventListener("blur", () => { held.length = 0; });  // no keyup comes after a focus loss
addEventListener("keyup", e => {
  const i = held.indexOf(KEYS[e.code]);
  if (i >= 0) { held.splice(i, 1); moves(); }
});
setInterval(moves, 50);
let step = -1;  // the server holds /frame until a frame newer than this one
let boarding = false;  // one /board fetch at a time, so an old board never comes last
async function show(id, r) {
  const url = URL.createObjectURL(await r.blob());
  const img = document.getElementById(id);
  img.onload = () => URL.revokeObjectURL(url);
  img.src = url;
}
async function loop() {
  if (document.hidden) return setTimeout(loop, 1000);  // a hidden tab takes no frames
  let wait = 0;
  try {
    const r = await fetch(`/frame?seat=${view()}&after=${step}&truth=${Number(truth)}&id=${me}`);
    if (!r.ok) throw new Error(await r.text());
    step = Number(r.headers.get("X-Step"));
    if (r.status === 200) show("f", r).catch(() => {});  // 204: no new frame, keep the last
    if (truth && !boarding) {
      boarding = true;
      fetch(`/board?id=${me}`).then(async b => {  // 503 before the first step
        if (b.ok && truth) {
          await show("b", b);
          for (const id of ["b", "bc"]) document.getElementById(id).hidden = false;
        }
      }).catch(() => {}).finally(() => { boarding = false; });
    }
    document.getElementById("s").textContent = r.headers.get("X-Done") === "1"
      ? "Game over. Press R for a new game."
      : `${r.headers.get("X-People")} of 4 playing, ${2 * r.headers.get("X-Rate")} frames ` +
        "per second";
  } catch (e) {
    document.getElementById("s").textContent = "Error: " + e.message;
    wait = 2000;
  }
  setTimeout(loop, wait);
}
loop();
</script></body></html>""".replace("BOMB", str(BOMB))


class Lobby:
    """The game and the people's keys. A thread steps the game; requests read and write under
    one lock, because LiveGame is not thread safe. The frame on show has its own lock, so a page
    gets a frame while the next step runs."""

    def __init__(self, new_game):
        self.new_game, self.lock = new_game, threading.Lock()
        self.changed = threading.Condition()  # a new frame on show
        self.count = 0  # frames shown so far, so a page can wait for the next one
        self.game, self.views, self.boards = new_game(), None, None  # the frame on show
        self.done, self.made, self.last = False, 0, -1  # steps made; the newest frame shown
        self.move = [[] for _ in range(4)]  # the held move keys of each seat, oldest first
        self.bomb = [False] * 4  # a bomb press waits for the next step, so it is never lost
        self.seen = [-np.inf] * 4
        self.owner = [""] * 4  # the page id that holds each seat while it sends keys
        self.viewers, self.viewer_lock = {}, threading.Lock()  # page id: time of its last /frame
        self.cache, self.cache_at = {}, -1  # PNGs of the frame on show, by (seat, truth) or board
        self.sent = {}  # (page id, "frame" or "board"): (count, time) of the last frame sent
        self.rate = 0.0
        self.error = ""  # the traceback that stopped the step thread

    def key(self, seat: int, keys: list[int], who: str) -> bool:
        """Take the keys of page `who` for a seat, unless another page holds it."""
        with self.lock:
            now = time.monotonic()
            if self.owner[seat] != who and now - self.seen[seat] < KEEP:
                return False
            self.owner[seat], self.seen[seat] = who, now
            if keys == [BOMB]:
                self.bomb[seat] = True
            else:
                self.move[seat] = [k for k in keys if k]
            return True

    def watch(self, who: str) -> bool:
        """Count page `who` as watching, unless MAX_VIEWERS pages watch already."""
        with self.viewer_lock:
            now = time.monotonic()
            self.viewers = {k: t for k, t in self.viewers.items() if now - t < VIEWER_S}
            if who not in self.viewers and len(self.viewers) >= MAX_VIEWERS:
                return False
            self.viewers[who] = now
            return True

    def reset(self) -> None:
        with self.lock:
            self.game = self.new_game()  # the old views stay until its first step: no 503
            self.bomb = [False] * 4  # a press on the game-over screen must not drop a bomb

    def people(self) -> list[bool]:
        return [time.monotonic() - t < KEEP for t in self.seen]

    def run(self) -> None:
        try:
            self._loop()
        except Exception:  # the pages show it: a remote player cannot read the server log
            self.error = traceback.format_exc()
            raise

    def _loop(self) -> None:
        while True:
            tic = time.monotonic()
            self._tick()
            time.sleep(max(0.0, tic + LATENT_S - time.monotonic()))

    def _tick(self) -> None:
        """One step of the game, its frames put on show 1 tick apart while the next step runs."""
        tic = time.monotonic()
        with self.lock:
            game, out = self.game, None
            if not game.done:
                keys = [
                    BOT if not p else BOMB if b else game.steer(i, m)
                    for i, (p, b, m) in enumerate(
                        zip(self.people(), self.bomb, self.move, strict=True)
                    )
                ]
                self.bomb = [False] * 4
                fake, true = game.step(keys)
                out = (fake, true, game.boards, game.done)
        took = time.monotonic() - tic
        self.rate = 0.9 * self.rate + 0.1 / max(took, LATENT_S)
        for f in range(len(out[0]) if out else 0):
            seq = self.made * len(out[0]) + f
            threading.Timer(f * LATENT_S / len(out[0]), self._show, (game, seq, f, *out)).start()
        self.made += out is not None

    def _show(self, game, seq: int, f: int, fake, true, boards, over: bool) -> None:
        """Put frame f of a step on show, unless a newer frame or a new game came first."""
        with self.changed:
            if self.game is not game or seq <= self.last:
                return
            self.last, self.done = seq, over and f == len(fake) - 1
            self.views = fake[f], true[f]
            self.boards = None if boards is None else (boards[0][f], boards[1][f])
            self.count += 1
            self.changed.notify_all()

    def image(
        self, seat: int, after: int, truth: bool, who: str = ""
    ) -> tuple[bytes | None, bool, int]:
        """PNG of a seat's model views (seat 0: all 4), with the true ones right if `truth`, once
        there is a frame newer than `after` and than the last one sent to page `who`, or None
        after WAIT s with no such frame; whether the game is over; the frame count."""
        with self.changed:
            if not self._wait(who, "frame", after):
                return None, self.done, self.count
            views, done, count = self.views, self.done, self.count
            if views is None:
                return b"", done, count

            def make():
                fake, true = views
                if seat:
                    fake, true = fake[seat - 1], true[seat - 1]
                else:
                    fake, true = frame_grid(fake[None])[0], frame_grid(true[None])[0]
                return side_by_side(fake, true if truth else None)

            return self._cached((seat, truth), make), done, count

    def board(self, who: str = "") -> bytes:
        """PNG of the whole arena, the model's left and the true one right, once per frame for
        page `who` (as image); b"" before the first step."""
        with self.changed:
            boards = self.boards if self._wait(who, "board", -1) else None
            return b"" if boards is None else self._cached("board", lambda: side_by_side(*boards))

    def _wait(self, who: str, kind: str, after: int) -> bool:
        """Wait (under self.changed) up to WAIT s for a frame newer than `after` and than the last
        one of this kind sent to page `who`, and count it as sent; False if none came. A page
        gets each frame once, so a script with many requests at once gets 20 a second at most."""
        key = (who, kind)  # self.sent[key]: the count and time of the last one sent
        new = self.changed.wait_for(
            lambda: self.count > max(after, self.sent.get(key, (-1,))[0]), WAIT
        )
        now = time.monotonic()
        if not new and now - self.sent.get(key, (-1, -WAIT))[1] < WAIT:
            return False  # the same frame again at most once per WAIT s (T after a game over)
        if who:
            if len(self.sent) > 50 * MAX_VIEWERS:  # pages that left: they just get 1 frame again
                self.sent = {}
            self.sent[key] = (self.count, now)
        return True

    def _cached(self, key, make) -> bytes:
        """make() of the frame on show, made once per frame for all the pages that wake together
        (under self.changed, which the caller holds)."""
        if self.cache_at != self.count:
            self.cache, self.cache_at = {}, self.count
        if key not in self.cache:
            self.cache[key] = make()
        return self.cache[key]


def side_by_side(fake: np.ndarray, true: np.ndarray | None) -> bytes:
    """PNG of the model image, and the true image right of it with a dark gap if given."""
    if true is not None:
        fake = np.concatenate([fake, np.full((fake.shape[0], GAP, 3), 16, np.uint8), true], 1)
    buf = io.BytesIO()
    Image.fromarray(fake).save(buf, "PNG")
    return buf.getvalue()


def handler(lobby: Lobby, page: str):
    class Handler(BaseHTTPRequestHandler):
        timeout = 5  # s: a client that sends nothing must not hold a thread forever

        def _send(self, code: int, body: bytes, kind: str, headers=()) -> None:
            try:
                self.send_response(code)
                self.send_header("Content-Type", kind)
                for k, v in headers:
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(body)
            except ConnectionError:  # the page left during a long poll: no traceback in the log
                pass

        def do_GET(self):
            url = urlparse(self.path)
            if url.path == "/":
                return self._send(200, page.encode(), "text/html; charset=utf-8")
            query = parse_qs(url.query)
            who = query.get("id", [""])[0]
            if url.path == "/board":
                if not PAGE_ID.fullmatch(who):
                    return self._send(400, b"id must be 8 to 32 of a-z and 0-9", "text/plain")
                if not lobby.watch(who):
                    return self._send(503, FULL, "text/plain")
                img = lobby.board(who)
                if not img:
                    return self._send(503, b"no whole arena: no step yet", "text/plain")
                return self._send(200, img, "image/png")
            if url.path != "/frame":
                return self._send(404, b"not found", "text/plain")
            try:
                seat = int(query.get("seat", ["0"])[0])
                after = int(query.get("after", ["-1"])[0])
            except ValueError:
                seat, after = -1, -1
            if not 0 <= seat <= 4 or not PAGE_ID.fullmatch(who):
                msg = b"seat must be 0 to 4, after an integer, id 8 to 32 of a-z and 0-9"
                return self._send(400, msg, "text/plain")
            if lobby.error:
                return self._send(500, lobby.error.encode(), "text/plain")
            if not lobby.watch(who):
                return self._send(503, FULL, "text/plain")
            truth = query.get("truth") == ["1"]
            img, done, count = lobby.image(seat, after, truth, who)
            headers = [("X-Done", str(int(done))), ("X-Rate", f"{lobby.rate:.1f}"),
                       ("X-Step", str(count)), ("X-People", str(sum(lobby.people())))]  # fmt: skip
            if img is None:  # no new frame for this page in WAIT s (a game over, or a script)
                return self._send(204, b"", "image/png", headers)
            if not img:
                return self._send(503, b"the first latent is not ready", "text/plain")
            self._send(200, img, "image/png", headers)

        def do_POST(self):
            origin = self.headers.get("Origin")
            if origin is not None and urlparse(origin).netloc != self.headers.get("Host"):
                return self._send(403, b"requests from other pages are refused", "text/plain")
            try:  # a negative length would read until the client closes and hold a thread
                size = max(0, min(int(self.headers.get("Content-Length") or 0), 64))
            except ValueError:
                return self._send(400, b"bad Content-Length", "text/plain")
            body = self.rfile.read(size)
            if self.path == "/reset":
                lobby.reset()
                return self._send(200, b"ok", "text/plain")
            if self.path != "/key":
                return self._send(404, b"not found", "text/plain")
            try:
                who, *nums = body.decode("ascii").split(",")
                seat, *keys = (int(v) for v in nums)
            except (UnicodeDecodeError, ValueError):
                who, seat, keys = "", -1, []
            moves = keys == [0] or all(1 <= k <= HELD for k in keys)
            ok = 1 <= seat <= 4 and 1 <= len(keys) <= HELD and (moves or keys == [BOMB])
            if not ok or not PAGE_ID.fullmatch(who):
                msg = b"body must be 'id,seat,keys': seat 1 to 4, then 0, 5, or held moves 1 to 4"
                return self._send(400, msg, "text/plain")
            if not lobby.key(seat - 1, keys, who):
                return self._send(409, b"another page plays this bomber", "text/plain")
            self._send(200, b"ok", "text/plain")

        def log_message(self, *args):  # a line per request would flood the terminal
            pass

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("ckpt", type=Path, help="world model checkpoint")
    ap.add_argument("--steps", type=int, help="denoising steps per latent (default: 2)")
    ap.add_argument("--host", default="127.0.0.1", help="127.0.0.1, or the Tailscale address")
    ap.add_argument("--port", type=int, default=8767)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--compile", action="store_true", help="CUDA graphs on the step")
    args = ap.parse_args()
    if args.steps is not None and args.steps < 1:
        ap.error("--steps must be >= 1")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, state = load(args.ckpt, dev)
    window = int(state["args"]["clip"])
    del state  # the optimizer state holds GPU memory
    # 2 steps per latent scored as well as 4 in the eval; 1 step scored worse
    steps = 2 if args.steps is None else args.steps
    if args.compile:
        model.step = torch.compile(model.step, mode="reduce-overhead", fullgraph=True)
        model.context = torch.compile(model.context, fullgraph=True)
    seeds = iter(range(args.seed, args.seed + 10**6))
    lobby = Lobby(lambda: LiveGame(model, window, steps, next(seeds), dev))
    threading.Thread(target=lobby.run, daemon=True).start()
    server = ThreadingHTTPServer((args.host, args.port), handler(lobby, PAGE))
    print(f"open http://{args.host}:{args.port}/?seat=1 (seats 1 to 4, 0 to watch)")
    server.serve_forever()


if __name__ == "__main__":
    main()
