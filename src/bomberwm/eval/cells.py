"""Cell scores of generated views. A 16 x 16 arena cell that lies fully inside a view is cut from
the view at its camera position. Two cuts of one cell count as the same when their mean absolute
difference is at most TOL."""

import numpy as np
import torch

from bomberwm.env.sprites import TILE
from bomberwm.env.views import HALF, QPX, VIEW
from bomberwm.eval.score import mean_ci, view_shift

G = 17  # arena cells per side, border included
# Of the 0..255 range. Measured on floor: an item adds 0.22, fire 0.17, a bomber 0.16, a bomb
# 0.097 or more. shortcut: a bomber that turns changes its cell by only 0.052 and a fuse look by
# 0.13 at most, so TOL barely sees turns and misses some fuse looks; eval.kicks searches the bombs.
TOL = 0.05


def origins(pos) -> torch.Tensor:
    """(..., 2) bomber positions in qpx (x, y) -> (..., 2) arena px (y, x) of the view's corner."""
    return torch.as_tensor(np.asarray(pos)[..., ::-1] // QPX - HALF)


def cell_cuts(views: torch.Tensor, origin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """views (N, 144, 144, 3) uint8 without the HUD, origin (N, 2) -> cuts (N, G, G, 16, 16, 3)
    and inside (N, G, G): the cells that lie fully inside each view."""
    win = views.unfold(1, TILE, 1).unfold(2, TILE, 1)  # a view, no copy: (N, y, x, 3, 16, 16)
    edge = torch.arange(G, device=views.device) * TILE
    top = edge - origin[:, :1].to(views.device)  # (N, G)
    left = edge - origin[:, 1:].to(views.device)
    ok = lambda v: (v >= 0) & (v <= VIEW - TILE)  # noqa: E731
    inside = ok(top)[:, :, None] & ok(left)[:, None, :]
    t, s = top.clamp(0, VIEW - TILE), left.clamp(0, VIEW - TILE)
    n = torch.arange(len(views), device=views.device)[:, None, None]
    return win[n, t[:, :, None], s[:, None, :]].permute(0, 1, 2, 4, 5, 3), inside


def same(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a.float() - b.float()).abs().mean((-3, -2, -1)) <= TOL * 255


def camera_error(real: torch.Tensor, fake: torch.Tensor, shape) -> torch.Tensor:
    """(..., 2) the best shift from each true view to its generated view: the generated camera
    origin is the true one plus this, so the cell scores judge content apart from camera error."""
    return view_shift(real.flatten(0, -4), fake.flatten(0, -4)).view(shape).cpu()


def cell_scores(real, fake, origin, window: int) -> dict:
    """real (B, 1 + H, 4, 144, 144, 3) uint8 from the last real latent on, fake (B, H, 4, ...),
    origin (B, 1 + H, 4, 2) the true camera origins. `cell` scores, per seat, the cells inside the
    generated view, the true view and the last real view; changed cells differ from that last
    real view. `view_agree` compares the generated views of 2 seats on the cells that both show,
    where at least one is right (fog agrees with fog). `memory` scores the cells that come back
    into a view (`returns`), and `memory_long` those that come back after the window.
    `memory_self` and `memory_long_self` score those returns whose last sight was generated
    against the model's own cut there (`persist`); `*_self_true` is `memory` on the same cases.
    cell_by_latent: per clip and generated latent, the `cell` right, copy right and scored cell
    counts, for a drift curve. camera_px is the mean camera error in px on each axis.
    """
    b, h = fake.shape[:2]
    keys = ("cell", "copy", "changed", "agree", "camera", "memory", "memory_long")
    keys += ("memory_self", "memory_long_self", "memory_self_true", "memory_long_self_true")
    out = {k: np.zeros((b, 2)) for k in keys}
    events = events_long = 0
    by_latent = []  # per clip: (h, 3) right, copy right and scored cells at each latent (drift)
    for i in range(b):  # one clip at a time: about 0.6 GB with the float compare
        err = camera_error(real[i, 1:], fake[i], origin[i, 1:].shape)
        out["camera"][i] = err.abs().sum().item(), err.numel()
        o_fake = origin[i, 1:] + err
        tc, tin = cell_cuts(real[i].flatten(0, 1), origin[i].flatten(0, 1))
        fc, fin = cell_cuts(fake[i].flatten(0, 1), o_fake.flatten(0, 1))
        tc, tin = tc.view(h + 1, 4, *tc.shape[1:]), tin.view(h + 1, 4, G, G)
        fc, fin = fc.view(h, 4, *fc.shape[1:]), fin.view(h, 4, G, G)
        scored = fin & tin[1:] & tin[:1]
        right = same(fc, tc[1:]) & fin & tin[1:]
        changed = ~same(tc[1:], tc[:1].expand_as(tc[1:]))
        out["cell"][i] = (right & scored).sum().item(), scored.sum().item()
        out["copy"][i] = (~changed & scored).sum().item(), scored.sum().item()
        out["changed"][i] = (right & changed & scored).sum().item(), (changed & scored).sum().item()
        per = [(right & scored), (~changed & scored), scored]
        by_latent.append(torch.stack([m.sum((1, 2, 3)) for m in per], 1).tolist())
        for s, t in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)):
            # shortcut: 2 wrong cuts that differ are not counted; a sprite search would see them.
            both = fin[:, s] & fin[:, t] & (right[:, s] | right[:, t])
            agree = same(fc[:, s], fc[:, t]) & both
            out["agree"][i] += agree.sum().item(), both.sum().item()
        near = overlap(origin[i].flatten(0, 1)).view(h + 1, 4, G, G)
        back = returns(tin, near, window).to(tc.device)
        *out["memory"][i], n = memory(tc, tin, fc, fin, back)
        kept, true, m = persist(tc, tin, fc, fin, back)
        out["memory_self"][i], out["memory_self_true"][i] = (kept, m), (true, m)
        events += n
        back = returns(tin, near, window, long=True).to(tc.device)
        *out["memory_long"][i], n = memory(tc, tin, fc, fin, back)
        kept, true, m = persist(tc, tin, fc, fin, back)
        out["memory_long_self"][i], out["memory_long_self_true"][i] = (kept, m), (true, m)
        events_long += n
    return {
        "cell_acc": rate(out["cell"]),
        "copy_acc": rate(out["copy"]),
        "changed_acc": rate(out["changed"]),
        "view_agree": rate(out["agree"]),
        "shared_cells": int(out["agree"][:, 1].sum()),
        "camera_px": rate(out["camera"]),
        "memory_acc": rate(out["memory"]),
        "memory_cases": int(out["memory"][:, 1].sum()),
        "memory_events": events,
        "memory_long_acc": rate(out["memory_long"]),
        "memory_long_cases": int(out["memory_long"][:, 1].sum()),
        "memory_long_events": events_long,
        "memory_self_acc": rate(out["memory_self"]),
        "memory_long_self_acc": rate(out["memory_long_self"]),
        "memory_self_true_acc": rate(out["memory_self_true"]),
        "memory_long_self_true_acc": rate(out["memory_long_self_true"]),
        "cell_by_latent": by_latent,
        "memory_self_cases": int(out["memory_self"][:, 1].sum()),
        "memory_long_self_cases": int(out["memory_long_self"][:, 1].sum()),
    }


def rate(v: np.ndarray) -> dict:
    """(B, 2) right and total counts per clip -> mean_ci of the per-clip rates."""
    return mean_ci(v[:, 0] / np.where(v[:, 1] > 0, v[:, 1], np.nan))


def overlap(origin: torch.Tensor) -> torch.Tensor:
    """origin (N, 2) -> (N, G, G) the cells with at least one pixel inside each view."""
    edge = torch.arange(G) * TILE
    top, left = edge - origin[:, :1].cpu(), edge - origin[:, 1:].cpu()
    ok = lambda v: (v > -TILE) & (v < VIEW)  # noqa: E731
    return ok(top)[:, :, None] & ok(left)[:, None, :]


def returns(tin: torch.Tensor, near: torch.Tensor, window: int, long: bool = False) -> torch.Tensor:
    """tin (L, 4, G, G) the cells fully inside each true view, near the same for any pixel ->
    (L, G, G) the latent a cell was last fully seen, at each latent where it comes back fully
    into some view after it had no pixel in any view, inside the window; else -1. The model
    still holds its last sight. long: the returns after the window instead, which a
    model without memory no longer sees. shortcut: sights in the context before the last real
    latent are not known here, so returns to them are not counted."""
    vis, seen_any = tin.any(1).cpu(), near.any(1)
    seen = torch.full(vis.shape[1:], -1, dtype=torch.long)
    gone = torch.zeros(vis.shape[1:], dtype=torch.bool)
    out = torch.full(vis.shape, -1, dtype=torch.long)
    for k in range(1, len(vis)):
        seen = torch.where(vis[k - 1], k - 1, seen)
        gone = (gone & ~vis[k - 1]) | ~seen_any[k - 1]
        back = vis[k] & gone & (seen >= 0) & ((k - seen >= window) if long else (k - seen < window))
        out[k] = torch.where(back, seen, -1)
    return out


def memory(tc, tin, fc, fin, last) -> tuple[int, int, int]:
    """`memory` for one clip, cuts as in cell_scores and last = `returns`. A case is a seat whose
    view shows a returning cell whose true cut did not change while it was hidden: the generated
    cut must match it. -> right cases, cases and events (returning cells)."""
    k, r, c = (last[1:] >= 0).nonzero(as_tuple=True)  # k: the generated latent
    a = last[1:][k, r, c]
    before = tc[a, tin[a, :, r, c].int().argmax(1), r, c]  # a cut from a seat that saw it
    right = cases = 0
    for s in range(4):
        case = tin[k + 1, s, r, c] & fin[k, s, r, c] & same(tc[k + 1, s, r, c], before)
        right += (same(fc[k, s, r, c], tc[k + 1, s, r, c]) & case).sum().item()
        cases += case.sum().item()
    return right, cases, len(k)


def persist(tc, tin, fc, fin, last) -> tuple[int, int, int]:
    """The cases of `memory` whose last sight was a generated latent: is the generated cut on
    return the same as the model's own cut at that sight, right or wrong? (`memory` asks if it is
    true.) -> kept cases, true cases (as `memory`) and cases, all on the same cases. The own cut is
    the same seat's when its generated view had the cell, else the first seat's that had it.
    shortcut: the sight is the last full true sight, so a later full generated sight (camera
    error) is not the one compared; small while camera_px is near 0."""
    k, r, c = (last[1:] >= 0).nonzero(as_tuple=True)
    a = last[1:][k, r, c]
    own = a >= 1  # tc latent a is fc latent a - 1
    k, r, c, a = k[own], r[own], c[own], a[own]
    before = tc[a, tin[a, :, r, c].int().argmax(1), r, c]
    shown = fin[a - 1, :, r, c]
    first = fc[a - 1, shown.int().argmax(1), r, c]
    kept = true = cases = 0
    for s in range(4):
        case = shown.any(1) & tin[k + 1, s, r, c] & fin[k, s, r, c]
        case &= same(tc[k + 1, s, r, c], before)
        drawn = torch.where(shown[:, s, None, None, None], fc[a - 1, s, r, c], first)
        kept += (same(fc[k, s, r, c], drawn) & case).sum().item()
        true += (same(fc[k, s, r, c], tc[k + 1, s, r, c]) & case).sum().item()
        cases += case.sum().item()
    return kept, true, cases
