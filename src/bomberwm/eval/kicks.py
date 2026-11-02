"""Kick check. A kick is a resting bomb that starts to slide. The bomb is followed in the true game,
and a sprite search finds it in the generated views: the search must land within NEAR px of the true
bomb in the latents after the kick."""

import numpy as np
import torch
import torch.nn.functional as F

import fuse_core
from bomberwm.data.clips import Clips, merge, replay_latents
from bomberwm.env.sprites import TILE, layer_atlases
from bomberwm.env.views import FUSE_LOOKS, QPX, VIEW
from bomberwm.eval.cells import camera_error, rate

SEARCH = 8  # px searched each way around the true bomb
NEAR = 4  # px: a found bomb this close to the true one is right
FOUND = 0.1  # of 0..255: the most root mean squared difference on a sprite that finds a bomb
START = 16  # qpx: the least first-tick move of a kick (KICK_SPEED is 24, a roll to centre is 4)


def _match(f: dict, t: int) -> np.ndarray:
    """(slots,) the slot at tick t - 1 of the bomb in each slot at tick t, or -1. Slots change
    order when a bomb blows up, so a bomb is known by its blast tick and nearest position."""
    pid = [f["tick"][u] + f["bfuse"][u].astype(np.int64) for u in (t, t - 1)]  # its blast tick
    same = f["bmask"][t][:, None] & f["bmask"][t - 1][None] & (pid[0][:, None] == pid[1][None])
    d = np.abs(f["bx"][t][:, None] - f["bx"][t - 1][None]) + np.abs(
        f["by"][t][:, None] - f["by"][t - 1][None]
    )
    d = np.where(same, d.astype(np.int64), np.iinfo(np.int64).max)
    return np.where(same.any(1), d.argmin(1), -1)


def kicks(f: dict, follow: int) -> list[tuple[int, np.ndarray]]:
    """Kicks in a whole replayed game: (kick tick, (ticks, 2) arena px (y, x) of the bomb centre
    from that tick on, for up to `follow` ticks or until the bomb blows up)."""
    out = []
    back = [None] + [_match(f, t) for t in range(1, len(f["tick"]))]
    for t in range(2, len(f["tick"])):
        for m in np.flatnonzero(f["bmask"][t]):
            p = back[t][m]
            if p < 0 or back[t - 1][p] < 0:
                continue
            q = back[t - 1][p]
            rest = f["bx"][t - 1, p] == f["bx"][t - 2, q] and f["by"][t - 1, p] == f["by"][t - 2, q]
            move = abs(f["bx"][t, m] - f["bx"][t - 1, p]) + abs(f["by"][t, m] - f["by"][t - 1, p])
            if rest and move >= START:
                out.append((t, _follow(f, t, m, follow, back)))
    return out


def _follow(f: dict, t: int, m: int, n: int, back: list) -> np.ndarray:
    path = [(f["by"][t, m], f["bx"][t, m])]
    for u in range(t + 1, min(t + n, len(f["tick"]))):
        nxt = np.flatnonzero(back[u] == m)
        if len(nxt) == 0:
            break
        m = int(nxt[0])
        path.append((f["by"][u, m], f["bx"][u, m]))
    return np.array(path, dtype=np.int64) // QPX


def kick_clips(clips: Clips, n: int, context: int, after: int, rng):
    """n clips, one kick per game, whose first generated latent (after `context` real ones) is
    the one before the kick: the frame dict, the actions, and the true bomb centre (n, after, 2)
    arena px (y, x) and flag (n, after) at the last tick of the `after` latents from the kick on."""
    out, bombs, alive = [], [], []
    for k in rng.permutation(clips.games):
        seed, game = clips.game(int(k))
        for t, path in kicks(fuse_core.replay(seed, game), 2 * after):
            j = (t + 1) // 2  # the latent of tick t (ticks 2j - 1 and 2j)
            clip = None
            if j >= context + 1:
                clip = replay_latents(seed, game, j - context - 1, context + 1 + after)
            if clip is not None:
                at = 2 * np.arange(j, j + after) - t  # into path, which starts at tick t
                out.append(clip)
                bombs.append(path[np.minimum(at, len(path) - 1)])
                alive.append(at < len(path))
                break
        if len(out) == n:
            return merge(out), torch.as_tensor(np.stack(bombs)), torch.as_tensor(np.stack(alive))
    raise ValueError(f"only {len(out)} of {n} games have a kick clip")


def bomb_search(views: torch.Tensor, centre: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """views (N, 144, 144, 3) uint8 without the HUD, centre (N, 2) the expected bomb centre (y, x)
    in view px, at least SEARCH + 8 px inside the view -> the found centre (N, 2) and found (N,):
    the best place by mean squared difference on the pixels of any bomb sprite."""
    sprites = torch.as_tensor(layer_atlases(FUSE_LOOKS)["bomb"][1:], device=views.device).float()
    sprites = sprites.permute(0, 3, 1, 2)  # (S, 4, 16, 16)
    mask = (sprites[:, 3:] > 0).float().expand(-1, 3, -1, -1)
    tpl = sprites[:, :3] * mask
    centre = centre.to(views.device)
    side = torch.arange(2 * SEARCH + TILE, device=views.device)
    span = centre[:, :, None] - TILE // 2 - SEARCH + side  # (N, 2, 32)
    n = torch.arange(len(views), device=views.device)[:, None, None]
    region = views[n, span[:, 0, :, None], span[:, 1, None]].permute(0, 3, 1, 2).float()
    # sum of mask * (x - t)^2 = conv(x^2, mask) - 2 conv(x, mask * t) + sum(mask * t^2)
    sq = (
        F.conv2d(region**2, mask)
        - 2 * F.conv2d(region, tpl)
        + (tpl**2).sum((1, 2, 3))[:, None, None]
    )
    err = (sq / mask.sum((1, 2, 3))[:, None, None]).amin(1).flatten(1)  # (N, 17 * 17)
    best, k = err.min(1)
    at = torch.stack([k // (2 * SEARCH + 1), k % (2 * SEARCH + 1)], 1) - SEARCH + centre
    return at, best <= (FOUND * 255) ** 2


def inside(centre: torch.Tensor) -> torch.Tensor:
    """(N, 2) view px -> (N,) the search region lies fully inside the view."""
    lo, hi = SEARCH + TILE // 2, VIEW - SEARCH - TILE // 2
    return ((centre >= lo) & (centre <= hi)).all(-1)


def kick_scores(real, fake, origin, bombs, alive) -> dict:
    """real and fake (B, L, 4, 144, 144, 3) uint8 without the HUD: the true and generated
    views of the latents after each clip's kick; origin (B, L, 4, 2) the true camera origins;
    bombs (B, L, 2) the true bomb centre in arena px (y, x); alive (B, L) the bomb still exists.
    A case is a seat whose true view shows the bomb where the search finds it. The generated
    camera is aligned by camera_error, as in the cell scores."""
    b, length = bombs.shape[:2]
    o_fake = origin + camera_error(real, fake, origin.shape)
    t_c = (bombs[:, :, None] - origin).flatten(0, 2)  # (B * L * 4, 2) in each view
    f_c = (bombs[:, :, None] - o_fake).flatten(0, 2)
    ok = alive[:, :, None].expand(b, length, 4).flatten() & inside(t_c) & inside(f_c)
    t_at, t_found = bomb_search(real.flatten(0, 2)[ok], t_c[ok])
    f_at, f_found = bomb_search(fake.flatten(0, 2)[ok], f_c[ok])
    case = t_found & ((t_at - t_c[ok]).abs().amax(1) <= NEAR)
    right = case & f_found & ((f_at - f_c[ok]).abs().amax(1) <= NEAR)
    per = torch.zeros((b * length * 4, 2))
    per[ok] = torch.stack([right, case], 1).float().cpu()
    per = per.view(b, -1, 2).sum(1).numpy()
    return {"kick_acc": rate(per), "kick_cases": int(per[:, 1].sum())}
