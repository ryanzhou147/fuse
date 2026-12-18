"""Live play: up to 4 people play physics Bomberman inside the world model, each in their own
generated view. The rule bots play the seats with no person. The true game gets the same actions and
is replayed from its seed at each step (about 1 ms), so a page can show where the model drifts.
shortcut: the bots react to the true game, not to the model's views; make bot observations from the
views when they must react to the model.
"""

import numpy as np
import torch

import fuse_core
from bomberwm.data.clips import latent_ticks
from bomberwm.data.frames import ViewRenderer, crop_views, in_view
from bomberwm.env.config import BOMB, DOWN, LEFT, RIGHT, STOP, UP
from bomberwm.env.sprites import TILE
from bomberwm.env.views import QPX, GameConfig, view_hud
from bomberwm.wm.canvas import GIVE_UP, bomber_sprites, find_bombers, fog_latent
from bomberwm.wm.model import NO_ACTION, patchify_views, unpatchify_views
from bomberwm.wm.rollout import memory_latent, next_frame

BOT = -1  # a key that gives the seat to the rule bots
HUD_MISS = 1  # ticks a seat may stay unfound and still show as alive
COVER_REACH = 4  # px around a bomber's true place where the true arena must show its sprite
# A sprite error up to this at the true place is a worn bomber, but there (above MISS, the
# tracker's limit): on 256 new bot rounds 5.87 -> 5.45 resyncs a minute.
LOOSE = 0.08
# A found live bomber farther than this (px) from its true place goes back to it (_patch): the
# model's bomber falls behind the true one and then dies in flame there. On 256 new bot rounds
# 5.54 -> 4.47 resyncs a minute, with about 19 such small fixes a minute.
PATCH = 8
# A cell (16 px, one model token) in the views where a frame of the newest latent differs from the
# true game by more than DIFF levels on more than FIX_PCT % of its in-view pixels outside the
# bombers' sprites takes the true game there: the model drew a bomb, flame, block or item wrong, or
# one that is not there, or a cell came into view at an edge. X54 (64 bot rounds): the screen
# differs from the true game on 14.5% of view pixels mid-round without it. X58 (150 s watch on the
# page): with 20, frame 1 only and cells more than half in view, 12.6 px a view stayed wrong (71% in
# edge cells, 16% under 20%, 13% in frame 0 only); with 0, both frames and any cell in view, 0.06
# px, at 1.5 cells a step.
FIX_PCT, DIFF = 0, 48
# A live bomber whose 16 px box at its true place a frame of the newest latent shows wrong (more
# than DIFF levels on more than BOX_PCT % of its pixels) gets the patch: the model drew it speckled,
# facing the wrong way, merged into a near bomber, or not at all. On a 4 min watch recording (2322
# steps) the screen left out a bomber that the true game showed in 55% of steps with another bomber
# 4 to 8 px away (the tracker takes it as hidden). With 10 (last frame only), 28% of moving bomber
# steps still showed wrong px around the sprite in frame 0 (X58): 0 patches any wrong px.
BOX_PCT = 0
AFTER_STEPS = 10  # steps a decided round plays on, as the page (main.js), so its blast shows
STEER = 2  # steps (8 px, half a cell) a turn may come early: the bomber walks to the opening
CELL = 16 * QPX  # one cell in qpx
AXIS = {UP: (1, -1), DOWN: (1, 1), LEFT: (0, -1), RIGHT: (0, 1)}  # key: (axis of pos, sign)


class LiveGame:
    """One game. step(keys) -> (model views, true views), both (F, 4, 160, 144, 3) uint8: the F
    frames (1 tick apart) of the new latent. keys (4,): an action per seat, or BOT. The game is done
    on the clock, or AFTER_STEPS steps after one bomber or none is left, as on the page."""

    def __init__(self, model, window: int, steps: int, seed: int, dev):
        if window < 2:
            raise ValueError("window must be >= 2: one context latent and the new latent")
        self.model, self.window, self.steps, self.seed, self.dev = model, window, steps, seed, dev
        self.gen = torch.Generator(dev).manual_seed(seed)
        self.draw = ViewRenderer(GameConfig(), dev)
        self.actions = np.zeros((0, 4), np.int8)  # the steps played so far
        # the next step's bot actions; live play is a free-for-all (fuse_core Config.free_for_all)
        self.bots, self.done = fuse_core.bots(seed, self.actions, free_for_all=True)
        self.end_at = None  # the step at which a decided round ends
        self.sprites = bomber_sprites(dev)
        self.cover = (self.sprites[1][..., 0] > 0).any(0).any(0)  # (16, 16): any bomber's pixels
        self.boards = None  # (model arenas, true arenas) of the last step, F each
        self.resync()

    def resync(self) -> None:
        """Start the model from the true game's newest frame, as at the start of a game: its
        context and the tracked bombers."""
        first = self._true_latent()
        # (1, T, N, P): at most window - 1 latents, and cfg.memory more for a memory model
        self.latents = self._encode(first)
        # The bombers' px at the last frame and track's misses, as in a rollout
        self.bombers = torch.as_tensor(first["pos"][-1:], device=self.dev).long() // QPX
        # track's misses: 0 for the live, long unfound for the dead, so that track never takes a
        # dead seat as hidden behind a live bomber next to it (its HUD head would come back)
        alive = torch.as_tensor(first["alive"][-1:], device=self.dev)
        self.misses = (~alive).long() * (GIVE_UP + 1)
        self.into = torch.full((1, 1, 4), NO_ACTION, device=self.dev)  # into each latent
        self.patched = np.zeros(4, bool)  # the seats _patch fixed in the last step
        self.fixed = 0  # the cells _fix_cells fixed in the last step

    def _true_latent(self) -> dict:
        """The true game frames (2 ticks) of the newest latent."""
        f = fuse_core.replay(self.seed, self.actions, free_for_all=True)
        ticks = np.minimum(latent_ticks(len(self.actions), 1)[0], len(f["tick"]) - 1)
        return {k: v[ticks] for k, v in f.items()}  # a game can end on tick 1 of 2

    def steer(self, seat: int, held: list[int]) -> int:
        """The action for a person's held move keys (newest last), with corner help as in classic
        Bomberman. It gives the game only normal actions, so the model sees play like its data.
        The newest key wins when it moves the bomber now, or after a lead-in of up to STEER steps
        to the nearest lane where it can turn (an early turn). Else an older held key that moves
        the bomber wins."""
        if not held:
            return STOP
        want = held[-1]
        if self._moves(seat, want, 0, want):
            return want
        axis = 1 - AXIS[want][0]  # the lead-in goes along this axis
        pos = int(self._true_latent()["pos"][-1, seat, axis])
        lo, hi = (LEFT, RIGHT) if axis == 0 else (UP, DOWN)
        gap = {lo: (pos - CELL // 2) % CELL, hi: (CELL // 2 - pos) % CELL}  # qpx to a lane centre
        leads = [want, *sorted((k for k, g in gap.items() if 0 < g <= CELL // 2), key=gap.get)]
        for n in range(1, STEER + 1):  # the nearest opening first
            for lead in leads:
                if self._moves(seat, lead, n, want):
                    return lead
        return next((k for k in held[-2::-1] if self._moves(seat, k, 0, k)), want)

    def _moves(self, seat: int, lead: int, n: int, want: int) -> bool:
        """Does the bomber move in the direction of want on each of 2 steps after n steps of lead?
        Two steps, so a gap of one step (4 px) or less in front of a wall does not count."""
        plan = [lead] * n + [want] * 2
        # shortcut: people's seats are guessed as bots; pass their steered keys if 2 play close by
        rows = np.repeat(self.bots[None], len(plan), 0).astype(np.int8)
        rows[:, seat] = plan
        acts = np.concatenate([self.actions, rows])
        f = fuse_core.replay(self.seed, acts, free_for_all=True)
        pos, end = f["pos"][:, seat], latent_ticks(len(acts), 1)[0, -1]
        # as fuse_web's Live.moves: no help when the clock ends, or one bomber or none is left,
        # inside the plan (before its last tick)
        if end >= len(pos) or (f["alive"][2 * len(self.actions) + 1 : end].sum(1) <= 1).any():
            return False
        axis, sign = AXIS[want]
        return bool((np.diff(pos[[end - 4, end - 2, end], axis]) * sign > 0).all())

    def _encode(self, fr: dict) -> torch.Tensor:
        """The true frames of a latent as the model's input: the fogged arena."""
        arena = self.draw.arena(fr)
        px = torch.as_tensor(fr["pos"], device=self.dev).long() // QPX
        fogged = arena * in_view(px, arena.shape[1])[..., None]
        return patchify_views(fogged[None, None, :, None].float() / 127.5 - 1, self.model.cfg.patch)

    def _hud(self) -> torch.Tensor:
        """The model draws no HUD: draw it from the clock and the tracker. A seat counts as dead
        while track has not found it for more than HUD_MISS ticks; _patch gives a seat that dies in
        the true game such misses at once."""
        tick = latent_ticks(len(self.actions), 1)[0]  # (F,): the ticks of the latent's frames
        alive = (self.misses <= HUD_MISS).cpu().numpy().repeat(len(tick), 0)
        bar = view_hud({"tick": tick, "alive": alive}, self.draw.cfg)
        return torch.as_tensor(bar, device=self.dev)

    def _uncover(self, last, misses, alive, fr: dict, arena: torch.Tensor, drawn: torch.Tensor):
        """A live bomber that is unfound takes its true place, found, when no resync would show
        it better: the true arena does not show it either (another bomber stands in front of it),
        or the model draws it there, worn (sprite error up to LOOSE). last (1, 4, 2) px and misses
        (1, 4) of track, alive (1, 4) the seats alive in the true game, arena and drawn
        (S, S, 3) uint8 the true and the model's newest frame."""
        true_px = torch.as_tensor(fr["pos"][-1:], device=self.dev).long() // QPX
        reach = torch.full_like(misses, COVER_REACH)
        _, shown = find_bombers(arena[None], true_px, self.sprites, reach)
        _, worn = find_bombers(drawn[None], true_px, self.sprites, reach, LOOSE)
        covered = (misses > 0) & alive & (~shown | worn)
        return torch.where(covered[..., None], true_px, last), torch.where(covered, 0, misses)

    def _patch(self, fr: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """A live bomber that the model lost, or that it draws more than PATCH px from its true
        place, goes back to it: in the newest latent, the cells (the model's 16 px tokens) under its
        sprite at its tracked and at its true place take the true arena, fogged as at a resync, and
        the tracker takes the true place, found. So no bomber is lost after a step, and the game
        needs no resync, which would replace the whole picture. A bomber that died in the true game
        gets the same patch at its death, and again whenever the model draws it again (found), so
        the screen shows its death and no ghost; it then counts as dead (never hidden), as at a
        resync. A live bomber whose box the model draws wrong in a frame (BOX_PCT) gets the same
        patch, over its true places in both frames: the boxes at its true places and at its tracked
        place, as _fix_cells leaves the pixels under them to the patch. Returns the patched
        seats (4,), the patched pixels (S, S) and the fogged true frames (F, S, S, 3) uint8, or
        None."""
        places = torch.as_tensor(fr["pos"], device=self.dev).long() // QPX  # (F, 4, 2)
        true_px = places[-1:]  # (1, 4, 2)
        alive = torch.as_tensor(fr["alive"][-1:], device=self.dev)
        off = (self.bombers - true_px).abs().amax(-1)
        found = self.misses == 0
        dead = ~alive & (self.misses <= GIVE_UP)  # died now, or drawn again: a ghost
        cfg = self.model.cfg
        now = unpatchify_views(self.latents[:, -1:], cfg)[:, 0, :, 0]  # (1, F, S, S, 3)
        true = unpatchify_views(self._encode(fr), cfg)[:, 0, :, 0]
        now8, true8 = (((v[0] + 1) * 127.5).round().clamp(0, 255).int() for v in (now, true))
        differ = ((now8 - true8).abs() > DIFF).any(-1)  # (F, S, S)
        side = differ.shape[-1]

        def wrong_box(f: int, x: int, y: int) -> bool:  # BOX_PCT: is the 16 px box off in frame f?
            b = differ[
                f,
                max(0, y - TILE // 2) : min(side, y + TILE // 2),
                max(0, x - TILE // 2) : min(side, x + TILE // 2),
            ]
            return bool(b.sum() * 100 > BOX_PCT * b.numel())

        xy = places.tolist()
        boxes = [[p[i] for p in xy] + [self.bombers[0, i].tolist()] for i in range(4)]
        wrong = [any(wrong_box(f, *b) for f in range(len(xy)) for b in boxes[i]) for i in range(4)]
        wrong = torch.tensor(wrong, device=self.dev)[None]
        far = ((alive & ((found & (off > PATCH)) | (self.misses > HUD_MISS) | wrong)) | dead)[0]
        if not far.any():
            return None
        at = torch.arange(side, device=self.dev) // TILE  # the cell of each px row or column
        mask = torch.zeros(side, side, dtype=torch.bool, device=self.dev)
        for x, y in torch.cat([self.bombers[0, far], *places[:, far]]).tolist():
            rows = (at >= (y - TILE // 2) // TILE) & (at <= (y + TILE // 2 - 1) // TILE)
            cols = (at >= (x - TILE // 2) // TILE) & (at <= (x + TILE // 2 - 1) // TILE)
            mask |= rows[:, None] & cols[None, :]
        mixed = torch.where(mask[:, :, None], true, now)
        newest = patchify_views(mixed[:, None, :, None], cfg.patch)
        self.latents = torch.cat([self.latents[:, :-1], newest], 1)
        self.bombers = torch.where(far[None, :, None], true_px, self.bombers)
        self.misses = torch.where(far[None], torch.where(alive, 0, GIVE_UP + 1), self.misses)
        return far, mask, ((true[0] + 1) * 127.5).round().to(torch.uint8)

    def _fix_cells(self, fr: dict) -> tuple[torch.Tensor, int] | None:
        """The cells (16 px, one model token) that a frame of the newest latent shows wrong take
        the true fogged arena in the latent (FIX_PCT): only pixels inside the views at the true
        places of that frame (where the screen cuts it) count, a cell with any of them counts, and
        the pixels under a live bomber's sprite neither count nor change (its own patch handles
        it), so no bomber is cut. Returns the changed pixels (S, S) and the count of cells, or
        None."""
        cfg = self.model.cfg
        now = unpatchify_views(self.latents[:, -1:], cfg)[0, 0, :, 0]  # (F, S, S, 3)
        true = unpatchify_views(self._encode(fr), cfg)[0, 0, :, 0]
        now8, true8 = (((v + 1) * 127.5).round().clamp(0, 255).int() for v in (now, true))
        side = now.shape[1]
        places = torch.as_tensor(fr["pos"], device=self.dev).long() // QPX  # (F, 4, 2)
        cover = torch.zeros(side, side, dtype=torch.bool, device=self.dev)
        alive = torch.as_tensor(fr["alive"][-1], device=self.dev)
        for x, y in torch.cat([places[-1, alive], self.bombers[0, alive]]).tolist():
            x0, y0 = x - TILE // 2, y - TILE // 2
            ya, yb, xa, xb = max(0, y0), min(side, y0 + TILE), max(0, x0), min(side, x0 + TILE)
            if ya < yb and xa < xb:
                cover[ya:yb, xa:xb] |= self.cover[ya - y0 : yb - y0, xa - x0 : xb - x0]
        seen = in_view(places, side) & ~cover  # (F, S, S)
        differ = ((now8 - true8).abs() > DIFF).any(-1) & seen

        def per_cell(m: torch.Tensor) -> torch.Tensor:  # (F, S, S) -> (F, S / TILE, S / TILE)
            return m.long().reshape(len(m), side // TILE, TILE, side // TILE, TILE).sum((2, 4))

        bad = (per_cell(differ) * 100 > FIX_PCT * per_cell(seen)).any(0)
        if not bad.any():
            return None
        mask = bad.repeat_interleave(TILE, 0).repeat_interleave(TILE, 1) & ~cover
        mixed = torch.where(mask[None, :, :, None], true, now)
        newest = patchify_views(mixed[None, None, :, None], cfg.patch)
        self.latents = torch.cat([self.latents[:, :-1], newest], 1)
        return mask, int(bad.sum())

    def alive(self) -> np.ndarray:
        """(4,) the bombers alive in the true game."""
        return self._true_latent()["alive"][-1]

    @torch.no_grad()
    def step(self, keys) -> tuple[np.ndarray, np.ndarray]:
        if self.done:
            raise RuntimeError("the game is over: start a new session")
        keys = np.asarray(keys)
        if keys.shape != (4,) or ((keys < BOT) | (keys > BOMB)).any():
            raise ValueError(f"keys must be 4 actions from {BOT} (bot) to {BOMB}, got {keys}")
        act = np.where(keys == BOT, self.bots, keys).astype(np.int8)
        # a dead seat plays STOP, as in the data (the game ignores its keys)
        act = np.where(self._true_latent()["alive"][-1], act, STOP).astype(np.int8)
        self.actions = np.concatenate([self.actions, act[None]])
        self.bots, clock = fuse_core.bots(self.seed, self.actions, free_for_all=True)
        fr = self._true_latent()
        if self.end_at is None and fr["alive"][-1].sum() <= 1:
            self.end_at = len(self.actions) + AFTER_STEPS
        self.done = clock or len(self.actions) == self.end_at
        true = self.draw(fr)
        taken = torch.as_tensor(act, device=self.dev).long()[None, None]
        into = torch.cat([self.into, taken], 1)[:, -self.window :].clone()
        into[:, 0] = NO_ACTION  # the first latent of a window gets no action, as in training
        hist, memory = self.latents, self.model.cfg.memory
        ctx = hist[:, -(self.window - 1) :]
        if memory:  # the window's first latent is the last sight over memory latents before
            p = hist.shape[1] - ctx.shape[1]
            first = memory_latent(hist[:, max(0, p - memory) : p + 1], self.model.cfg)
            ctx = torch.cat([first, ctx[:, 1:]], 1)
        true_arena = self.draw.arena(fr)
        # one draw: a redraw while a bomber is unfound saved about 2 patches a minute on 64 bot
        # rounds, but made 1.5% of steps take 2 model runs, a visible stall (X53)
        new = next_frame(self.model, ctx, into, self.steps, self.gen)
        cfg = self.model.cfg
        fogged, px, misses = fog_latent(new, self.bombers, cfg, self.sprites, self.misses)
        arena = unpatchify_views(new, cfg)[0, 0, :, 0]  # (F, S, S, 3)
        arena = ((arena + 1) * 127.5).round().clamp(0, 255).to(torch.uint8)
        alive = torch.as_tensor(fr["alive"][-1:], device=self.dev)
        self.bombers, self.misses = self._uncover(
            px[:, -1], misses, alive, fr, true_arena[-1], arena[-1]
        )
        self.latents = torch.cat([hist, fogged], 1)
        self.latents = self.latents[:, -(self.window - 1 + memory) :]
        fixed = self._patch(fr)
        self.patched = np.zeros(4, bool) if fixed is None else fixed[0].cpu().numpy()
        if fixed is not None:  # the screen shows the patch at once: no blink
            arena = torch.where(fixed[1][None, :, :, None], fixed[2], arena)
        cells = self._fix_cells(fr)
        self.fixed = 0 if cells is None else cells[1]  # cells this step
        if cells is not None:  # the screen takes the unfogged truth: no fog inside a view's edge
            arena = torch.where(cells[0][None, :, :, None], true_arena, arena)
        self.into = into[:, -(self.window - 1) :]
        self.boards = (arena.cpu().numpy(), true_arena.cpu().numpy())
        # The views follow the true places, where the patch draws every live bomber (BOX_PCT 0): a
        # tracker that 2 bombers close together fool cannot move a camera. Under a drawn HUD.
        cut = crop_views(arena, torch.as_tensor(fr["pos"], device=self.dev).long() // QPX)
        img = torch.cat([self._hud()[:, None].expand(-1, 4, -1, -1, -1), cut], 2)
        return img.cpu().numpy(), true.cpu().numpy()
