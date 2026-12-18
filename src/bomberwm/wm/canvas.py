"""The canvas: the world model predicts the whole arena once, and each bomber's view is
cut from it. A generated arena has no positions, so `find_bombers` finds each bomber's sprite
near its last place, and the views and the fog follow from there.
"""

import torch

from bomberwm.data.frames import in_view
from bomberwm.env.sprites import TILE, layer_atlases
from bomberwm.env.views import FUSE_LOOKS
from bomberwm.wm.model import patchify_views, unpatchify_views

SEARCH = 8  # px each way from the last place: a bomber moves at most 4 px per tick
STEP = 4  # more px each way for each tick a bomber stays unfound (hidden behind another)
GIVE_UP = 16  # ticks unfound after which a seat counts as dead: its search is SEARCH again
MISS = 0.05  # mean squared error (in [0, 1] colours) above which no sprite is found


def bomber_sprites(device) -> tuple[torch.Tensor, torch.Tensor]:
    """The 4 facings of each seat: RGB (4, 4, 16, 16, 3) in [0, 1] and the alpha mask."""
    atl = torch.as_tensor(layer_atlases(FUSE_LOOKS)["agent"][1:], device=device).float()
    atl = atl.view(4, 4, TILE, TILE, 4)
    return atl[..., :3] / 255, (atl[..., 3:] > 0).float()


def find_bombers(
    arena: torch.Tensor,
    last: torch.Tensor,
    sprites,
    reach: torch.Tensor | None = None,
    miss: float = MISS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """arena (B, S, S, 3) uint8, last (B, 4, 2) px (x, y) -> the new px (B, 4, 2) and found (B, 4):
    the best place of each seat's sprite within reach (B, 4) px of its last place (default
    SEARCH). A seat whose best error is above miss (dead, or hidden) keeps its last place."""
    rgb, mask = sprites
    b, side = arena.shape[:2]
    reach = torch.full(last.shape[:2], SEARCH, device=last.device) if reach is None else reach
    r = int(reach.max())
    pad = r + TILE // 2
    img = torch.nn.functional.pad(arena.float() / 255, (0, 0, pad, pad, pad, pad))
    span = 2 * r + TILE
    k = torch.arange(b, device=arena.device)[:, None, None, None]
    at = torch.arange(span, device=arena.device)
    # (B, 4, span, span, 3): the area around each seat's last place, in padded coordinates
    ys = last[..., 1, None, None] - r - TILE // 2 + pad + at[:, None]
    xs = last[..., 0, None, None] - r - TILE // 2 + pad + at[None, :]
    area = img[k, ys.clamp(0, side + 2 * pad - 1), xs.clamp(0, side + 2 * pad - 1)]
    area = area.permute(0, 1, 4, 2, 3).reshape(b, 12, span, span)  # seat-major channels
    # sum of mask * (tile - sprite)^2 per facing, as 2 grouped convolutions (1 group per seat)
    m = mask.permute(0, 1, 4, 2, 3).expand(4, 4, 3, TILE, TILE).reshape(16, 3, TILE, TILE)
    sprite = (rgb * mask).permute(0, 1, 4, 2, 3).reshape(16, 3, TILE, TILE)
    conv = torch.nn.functional.conv2d
    err = conv(area**2, m, groups=4) - 2 * conv(area, sprite, groups=4)
    err = err + (rgb**2 * mask).sum((-3, -2, -1)).view(1, 16, 1, 1)
    err = (err / (mask.sum((-3, -2, -1)) * 3).view(1, 16, 1, 1)).view(b, 4, 4, *err.shape[-2:])
    err = err.amin(2)  # (B, 4, n, n): the best facing at each offset
    off = torch.arange(-r, r + 1, device=arena.device).abs()
    near = torch.maximum(off[:, None], off[None, :]) <= reach[..., None, None]
    best, where = torch.where(near, err, torch.inf).flatten(2).min(-1)
    n = 2 * r + 1
    move = torch.stack([where % n, where // n], -1) - r
    found = best <= miss
    return torch.where(found[..., None], last + move, last), found


def track(
    arenas: torch.Tensor, start: torch.Tensor, sprites, misses: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """arenas (B, T, S, S, 3) uint8, 1 tick apart in time order, start (B, 4, 2) px before the
    first -> (B, T, 4, 2) px of each bomber in each arena, and the misses (B, 4): the ticks each
    seat has been unfound. A rollout passes the misses on to the next call, so tracking in parts
    gives the same as one call.

    A seat that is not found but was within 1 tile of a bomber that is found is hidden behind it:
    it moves with that bomber (bots often walk on top of each other). Else the search grows by
    STEP for each tick a seat stays unfound, for up to GIVE_UP ticks; a dead bomber is never
    found, and a full-arena search each tick would cost too much. (A search that also grows while
    a seat is hidden finds the bomber in front: 11 seat-frames off by more than 8 px against 3.)

    shortcut: pixels cannot tell hidden from dead, so a bomber that dies within 1 tile of a live
    one follows it for the rest of the rollout; none in 24 held-out clips, add an alive signal if
    the cell scores show such cases."""
    out, px = [], start
    if misses is None:
        misses = torch.zeros(start.shape[:2], dtype=torch.long, device=start.device)
    other = ~torch.eye(4, dtype=torch.bool, device=start.device)
    for k in range(arenas.shape[1]):
        reach = torch.where(misses <= GIVE_UP, SEARCH + STEP * misses, SEARCH)
        new, found = find_bombers(arenas[:, k], px, sprites, reach)
        gap = (px[:, :, None] - px[:, None, :]).abs().amax(-1).float()  # (B, 4, 4) at the last tick
        gap = torch.where(found[:, None, :] & other & (gap <= TILE), gap, torch.inf)
        near, j = gap.min(-1)  # the closest found bomber to each seat
        hidden = ~found & (misses == 0) & near.isfinite()
        moved = new.gather(1, j[..., None].expand(-1, -1, 2)) - px.gather(
            1, j[..., None].expand(-1, -1, 2)
        )
        px = torch.where(hidden[..., None], px + moved, new)
        misses = torch.where(found | hidden, 0, misses + 1)
        out.append(px)
    return torch.stack(out, 1), misses


def last_seen(frames: torch.Tensor, fog: float) -> torch.Tensor:
    """Fogged frames (B, T, S, S, 3) in time order, uint8 or in [-1, 1] -> (B, T, S, S, 3),
    each pixel at the last frame up to then that showed it, else fog. A pixel shows when a
    channel is half a colour level or more from fog: pure black in a view (sprite outlines, 0.7%
    of the arena) keeps the older value, the same in training and in a rollout, whose black has
    float error."""
    half = 0.5 / 127.5 if frames.is_floating_point() else 0.5
    mem = torch.full_like(frames[:, 0], fog)
    out = []
    for k in range(frames.shape[1]):
        shows = ((frames[:, k].float() - fog).abs() >= half).any(-1, keepdim=True)
        mem = torch.where(shows, frames[:, k], mem)
        out.append(mem)
    return torch.stack(out, 1)


def fog_latent(
    new: torch.Tensor, start: torch.Tensor, cfg, sprites, misses: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """A generated canvas latent (B, 1, N, P) -> the same latent fogged outside the 4 views of
    each of its frames, as in training, the bombers' px (B, F, 4, 2) at each of its F frames, and
    the misses of `track` for the next latent."""
    arena = unpatchify_views(new, cfg)[:, 0, :, 0]  # (B, F, S, S, 3) in [-1, 1]
    u8 = ((arena + 1) * 127.5).round().clamp(0, 255).byte()
    px, misses = track(u8, start, sprites, misses)
    seen = in_view(px.flatten(0, 1), arena.shape[2]).view(*arena.shape[:-1], 1)
    fogged = torch.where(seen, arena, torch.full_like(arena, -1.0))  # fog is black, as in training
    return patchify_views(fogged[:, None, :, None], cfg.patch), px, misses
