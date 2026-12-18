"""The in-browser demo (site/play) against LiveGame: site/play/game.js with fuse_web.wasm and a
model that draws the true arena gives the same actions (bots and corner help), views, model
context (fog and memory), tracked bombers, misses and fixed cells. Skips without node or the
wasm32 Rust target."""

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from bomberwm.env.config import BOMB, DOWN, LEFT, RIGHT, UP
from bomberwm.env.views import GameConfig
from bomberwm.wm.canvas import GIVE_UP, bomber_sprites
from bomberwm.wm.model import WMConfig, WorldModel, patchify_views, unpatchify_views
from bomberwm.wm.play import BOT, HUD_MISS, LiveGame
from bomberwm.wm.rollout import next_frame

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import export_web  # noqa: E402

TARGET = "wasm32-unknown-unknown"
RESYNC = 70  # the step before which both start again from the true game
# Steps in which the model draws a bomber wrong. speckle() inverts a bomber's first sprite px:
# LOST is above LOOSE, so the tracker loses it. WRONG px in the last frame, or one px (SPECKLE) in
# frame 0 only, is a wrong box (BOX_PCT 0), so a copy that reads one frame or lets a px pass fails.
# shortcut: with BOX_PCT 0, HIDE and DRIFT also trip the box rule, so game.js's lost and too-far
# rules have no parity case alone; add one if a case makes the tracker follow another bomber.
HIDE, HIDDEN, LOST = (30, 50), 2, 20  # bot 2 unfound: lost, patched back
FLAKY, WRONG = (55, 60), 26  # bot 3 wrong in the last frame: a wrong box
# game.js: bot 1 right in the raw frames, one px a near colour (under DIFF) on frame 0's screen
SNAP, SNAPPED = (60, 66), 1
# one magenta px in frame 0, 70 px right (or left) of bomber 0: near its view's edge (it stands
# still here; step 41 and COVER pin the views that fixCells reads); game.js: on
# frame 0's screen only, a near colour 32 px right (or left) of it, so game.js fixes one cell more
EDGE, CELLSNAP = (66, 70), (72, 76)
COVER, COVERED = (90, 110), 1  # the true arena too does not show bot 1
# bot 3 with one wrong px in raw frame 0 only (game.js's screen is right): patched; it crosses a
# cell between its frames at steps 110 and 111
WORN, SPECKLE = (110, 118), 1
DRIFT, WORE = (122, 124), 14  # bot 2 drawn 8 then 16 px up, blank then worn at its place: too far
GHOST = 126  # from this step on, the model draws each bomber the game killed alive at its place


def stamp(arena, f, x0, y0, rgb, mask) -> None:
    """Draw a sprite (rgb in 0..1, mask) with its top left at px (x0, y0) in frame f of arena."""
    for dy, dx in zip(*np.nonzero(mask[..., 0]), strict=True):
        if 0 <= y0 + dy < arena.shape[1] and 0 <= x0 + dx < arena.shape[2]:
            arena[f, y0 + dy, x0 + dx] = torch.as_tensor((rgb[dy, dx] * 255).round())


def speckle(arena, px, seat, n) -> None:
    """The first n opaque px of the seat's sprite (facing 0) inverted at each frame's px (F, 2)."""
    at = np.flatnonzero(bomber_sprites("cpu")[1][seat, 0, ..., 0].numpy())[:n]
    for f, (bx, by) in enumerate(px):
        ys, xs = by - 8 + at // 16, bx - 8 + at % 16
        arena[f, ys, xs] = 255 - arena[f, ys, xs]


def dot(arena, px, dx) -> None:
    """One magenta px in arena (S, S, 3), dx px right of px (x, y), or left at the right edge."""
    x, y = (int(v) for v in px)
    x = x + dx if x + dx < arena.shape[1] else x - dx
    arena[y, x] = torch.tensor([255, 0, 255], dtype=arena.dtype)


def blank(arena, px) -> None:
    """A black tile over each frame's px (F, 2) in arena (F, S, S, 3)."""
    for f, (bx, by) in enumerate(px):
        arena[f, max(0, by - 8) : by + 8, max(0, bx - 8) : bx + 8] = 0


class TrueArena:  # tests/test_wm_play.py's TrueArena with a memory: it keeps the context it got
    cfg = WMConfig(memory=48)

    def __init__(self):
        self.session, self.ctx = None, None

    def __call__(self, x, t, actions):
        frames = unpatchify_views(x[:, :-1], self.cfg)[0, :, :, 0]
        self.ctx = ((frames + 1) * 127.5).round().clamp(0, 255).byte().numpy()
        s, n = self.session, len(self.session.actions)
        arena, pos = s.draw.arena(s._true_latent()), s._true_latent()["pos"] // 4  # (F, S, S, 3)
        if HIDE[0] <= n < HIDE[1]:
            speckle(arena, pos[:, HIDDEN], HIDDEN, LOST)
        if DRIFT[0] <= n < DRIFT[1]:  # too far, and a wrong box at its place
            blank(arena[:1], pos[:1, 2])
            speckle(arena[1:], pos[1:, 2], 2, WORE)
            rgb, mask = (v[2, 0].numpy() for v in bomber_sprites("cpu"))
            for f, (bx, by) in enumerate(pos[:, 2]):
                stamp(arena, f, bx - 8, by - 16 - 8 * f, rgb, mask)
        if WORN[0] <= n < WORN[1]:
            speckle(arena[:1], pos[:1, 3], 3, SPECKLE)
        if FLAKY[0] <= n < FLAKY[1]:
            speckle(arena[-1:], pos[-1:, 3], 3, WRONG)
        if EDGE[0] <= n < EDGE[1]:
            dot(arena[0], pos[0, 0], 70)
        if n >= GHOST:
            rgb, mask = (v[:, 0].numpy() for v in bomber_sprites("cpu"))
            for seat in np.flatnonzero(~s._true_latent()["alive"][-1]):
                for f, (bx, by) in enumerate(pos[:, seat]):
                    stamp(arena, f, bx - 8, by - 8, rgb[seat], mask[seat])
        arena = arena[None, None, :, None].float() / 127.5 - 1
        out = x.clone()
        out[:, -1] = patchify_views(arena, 16)[:, 0]
        return out


def wasm() -> Path:
    if not shutil.which("node") or not shutil.which("rustup"):
        pytest.skip("needs node and rustup")
    targets = subprocess.run(["rustup", "target", "list", "--installed"], capture_output=True,
                             text=True).stdout  # fmt: skip
    if TARGET not in targets:
        pytest.skip(f"needs the {TARGET} Rust target")
    subprocess.run(["cargo", "build", "-q", "--release", "--target", TARGET], cwd=ROOT / "fuse_web",
                   check=True)  # fmt: skip
    return ROOT / "fuse_web/target" / TARGET / "release/fuse_web.wasm"


def plan(steps: int) -> list:
    """Held move keys (newest last) or "bomb" for the person at seat 0, step by step: random
    keys held for 1 to 6 steps, so that turns come off the lanes and need corner help."""
    rng = np.random.default_rng(0)
    moves = [[RIGHT], [DOWN], [LEFT], [UP], [DOWN, RIGHT], [UP, LEFT], [RIGHT, UP], [], "bomb"]
    out = []
    while len(out) < steps:
        out += [moves[rng.integers(len(moves))]] * int(rng.integers(1, 7))
    return out[:steps]


def web_check(tmp_path, **more) -> list[dict]:
    """tests/web_check.mjs on seed 9 with a person's plan at seat 0 and the model's flaws: a
    JSON line per step, then the tracked-patch check."""
    cfg = GameConfig()
    game = {"max_ticks": cfg.max_ticks, "ticks_per_second": cfg.ticks_per_second}
    meta = {"window": export_web.PLAY_WINDOW, "memory": 48,
            "atlas": export_web.atlases(tmp_path / "atlas.bin"), "game": game}  # fmt: skip
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    job = {"wasm": str(wasm()), "atlas": str(tmp_path / "atlas.bin"),
           "meta": str(tmp_path / "meta.json"), "seed": 9, "plan": plan(160),
           "resync": RESYNC, "hide": HIDE, "hidden": HIDDEN, "lost": LOST,
           "flaky": FLAKY, "wrong": WRONG, "snap": SNAP, "snapped": SNAPPED,
           "edge": EDGE, "cellsnap": CELLSNAP,
           "cover": COVER, "covered": COVERED, "worn": WORN, "speckle": SPECKLE,
           "drift": DRIFT, "wore": WORE, "ghost": GHOST, **more}  # fmt: skip
    run = subprocess.run(["node", str(ROOT / "tests/web_check.mjs")], input=json.dumps(job),
                         capture_output=True, text=True, check=True)  # fmt: skip
    return [json.loads(line) for line in run.stdout.splitlines()]


def test_a_round_names_its_winner_from_the_bombers_left_after_the_play_on():
    if not shutil.which("node"):
        pytest.skip("needs node")
    cases = [  # (alive, your seat or -1) -> (winner seat, title)
        ([0, 0, 1, 0], -1, 2, "Bomber 3 wins"),
        ([0, 0, 0, 0], -1, -1, "Draw"),  # the last bomber died in the play-on
        ([1, 0, 1, 0], -1, -1, "Time up"),
        ([1, 0, 0, 0], 0, 0, "You win"),
        ([0, 1, 1, 0], 0, -1, "You lose"),
        ([1, 0, 1, 0], 0, -1, "Time up"),
    ]
    js = (f'import {{roundResult}} from "{ROOT}/site/play/game.js";'
          f"for (const [a, me] of {json.dumps([[c[0], c[1]] for c in cases])})"
          " console.log(JSON.stringify(roundResult(a.map(Boolean), me)));")  # fmt: skip
    run = subprocess.run(["node", "--input-type=module", "-e", js], capture_output=True, text=True,
                         check=True)  # fmt: skip
    got = [json.loads(line) for line in run.stdout.splitlines()]
    assert [(g["seat"], g["title"]) for g in got] == [(c[2], c[3]) for c in cases]


def test_the_browser_game_plays_as_live_game(tmp_path):
    seed, keys = 9, plan(160)
    *js, tracked = web_check(tmp_path, seed=seed, plan=keys)
    assert tracked == {"tracked_patch": True}  # patch() alone: a wrong px at the tracked place

    model = TrueArena()
    s = model.session = LiveGame(model, export_web.PLAY_WINDOW, 1, seed, "cpu")
    draw = s.draw.arena

    def covered(fr):  # the true arena, without bot COVERED in the COVER steps
        arena = draw(fr)
        if COVER[0] <= len(s.actions) < COVER[1]:
            blank(arena, fr["pos"][:, COVERED] // 4)
        return arena

    s.draw.arena = covered
    k, uncovered, seen, patched, back, ghosts = (
        0,
        0,
        {"flaky": 0, "worn": 0, "snap": 0, "edge": 0, "cellsnap": 0},
        0,
        0,
        0,
    )
    for k, held in enumerate(keys):
        if s.done:
            break
        if k == RESYNC:
            s.resync()
        views, _ = s.step([BOMB if held == "bomb" else s.steer(0, held), BOT, BOT, BOT])
        want = {
            "act": s.actions[-1].tolist(),
            "views": hashlib.sha1(views.tobytes()).hexdigest(),
            "ctx": hashlib.sha1(model.ctx.tobytes()).hexdigest(),
            "bombers": s.bombers[0].tolist(),
            "misses": s.misses[0].tolist(),
            "fixed": s.fixed,
        }
        if CELLSNAP[0] <= len(s.actions) < CELLSNAP[1]:
            want["fixed"] += 1  # game.js also fixes the cell of its screen-only px
        assert js[k] == want, f"step {k}"
        n, alive, misses = len(s.actions), s.alive(), s.misses[0]
        assert not ((misses > HUD_MISS).numpy() & alive).any()  # no live bomber is lost
        if HIDE[0] <= n < HIDE[1] and alive[HIDDEN]:  # unfound in each draw: patched back, found
            assert (
                misses[HIDDEN] == 0
                and s.bombers[0, HIDDEN].tolist()
                == (s._true_latent()["pos"][-1, HIDDEN] // 4).tolist()
            )
            back += 1
        if FLAKY[0] <= n < FLAKY[1] and alive[3]:  # unfound in the newest frame: patched back
            assert misses[3] == 0 and s.patched[3]
            seen["flaky"] += 1
        if SNAP[0] <= n < SNAP[1] and alive[SNAPPED]:  # same views: game.js patched its screen
            seen["snap"] += 1
        if EDGE[0] <= n < EDGE[1]:  # the px near the view's edge: its cell fixed on both sides
            assert s.fixed >= 1
            seen["edge"] += 1
        if CELLSNAP[0] <= n < CELLSNAP[1]:  # same views: game.js fixed its screen
            seen["cellsnap"] += 1
        if COVER[0] < n < COVER[1] and alive[COVERED]:  # unfound, but the true arena hides it too
            assert misses[COVERED] == 0
            uncovered += 1
        if WORN[0] < n < WORN[1] and alive[3]:  # one wrong px in frame 0: patched
            assert misses[3] == 0 and s.patched[3]
            seen["worn"] += 1
        if DRIFT[0] <= n < DRIFT[1] and alive[2]:  # found 16 px off: back at its true place
            assert s.patched[2]
            assert s.bombers[0, 2].tolist() == (s._true_latent()["pos"][-1, 2] // 4).tolist()
            patched += 1
        if n >= GHOST:  # each dead bomber the model draws alive is found, then patched away
            for seat in np.flatnonzero(~alive):
                assert misses[seat] == GIVE_UP + 1
                ghosts += 1
    assert len(js) == k + 1 and k > RESYNC and uncovered > 10 and patched and back > 10
    assert ghosts > 10 and sum(line["fixed"] for line in js) > 10  # cells fixed in both
    assert min(seen.values()) >= 4
    assert any(m > 0 for m in js[-1]["misses"])  # a bomber died: its seat was searched for


def test_the_exported_graph_makes_the_next_frame_as_rollout(tmp_path):
    """tools/export_web.py's graph against rollout.next_frame: same weights (fp16 as in the
    graph), context and noise; every shown pixel is a sprite colour."""
    ort = pytest.importorskip("onnxruntime")
    model = WorldModel(WMConfig(dim=64, depth=1, heads=2, grad_ckpt=False)).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0, 0.05, generator=torch.Generator().manual_seed(p.numel()))
            if p.numel() >= export_web.MIN_HALF:
                p.copy_(p.half().float())
    export_web.export(model, 5, tmp_path / "m.onnx")
    gen, c = torch.Generator().manual_seed(1), 1  # a game starts at C = 1; the export used 3
    ctx = torch.randint(0, 256, (c, 2, 272, 272, 3), dtype=torch.uint8, generator=gen)
    into = torch.randint(0, 7, (c + 1, 4), generator=gen)
    noise = torch.randn((1, 1, 289, 1536), generator=torch.Generator().manual_seed(2))
    x = patchify_views(ctx[None, :, :, None].float() / 127.5 - 1, 16)
    with torch.no_grad():
        want = next_frame(model, x, into[None], 2, torch.Generator().manual_seed(2))
    want = ((unpatchify_views(want, model.cfg)[0, 0, :, 0] + 1) * 127.5).round().clamp(0, 255)
    sess = ort.InferenceSession(str(tmp_path / "m.onnx"), providers=["CPUExecutionProvider"])
    frames, shown = sess.run(None, {"ctx": ctx.numpy(), "into": into.numpy(),
                                    "noise": noise.numpy()})  # fmt: skip
    assert np.abs(frames.astype(int) - want.numpy().astype(int)).max() <= 1
    pal, f = export_web.palette().astype(int), frames.reshape(-1, 3)[::16].astype(int)
    assert (pal[((f[:, None] - pal) ** 2).sum(-1).argmin(-1)] == shown.reshape(-1, 3)[::16]).all()
