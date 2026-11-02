"""Binding in a moving view: a walk must scroll the walker's own view, so the view content must move
against the walk."""

import warnings

import numpy as np
import torch

from bomberwm.env.config import DOWN, LEFT, RIGHT, UP
from bomberwm.env.views import QPX

MAX_SHIFT = 7  # px searched each way: a walk moves 4 px per latent
# shortcut: a walk plus a knockback can pass 7 px and alias on the 16 px tile; widen if
# binding_true drops below 1.0 (0 of 194k random-action cases did).
MIN_MOVE = 2  # px the true camera must move on the walk's axis for a case to count
CHUNK = 512  # view pairs per comparison batch


def mean_ci(per_clip: np.ndarray) -> dict:
    """Mean and 95% interval over clips; a NaN clip (nothing to score) is left out. per_clip
    keeps every clip in order (NaN as None), for a paired test of 2 models on the same clips."""
    v = per_clip[~np.isnan(per_clip)]
    se = v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else float("nan")
    each = [None if np.isnan(x) else float(x) for x in per_clip]
    return {"mean": float(v.mean()) if len(v) else float("nan"), "ci95": float(1.96 * se),
            "clips": len(v), "per_clip": each}  # fmt: skip


def view_shift(prev: torch.Tensor, cur: torch.Tensor) -> torch.Tensor:
    """(N, H, W, 3) uint8 view pairs without the HUD -> (N, 2) the (dy, dx) camera move in px
    that best explains cur[y, x] = prev[y + dy, x + dx], by mean absolute difference."""
    m = MAX_SHIFT
    out = []
    for p, c in zip(prev.split(CHUNK), cur.split(CHUNK), strict=True):
        p, c = p.float(), c[:, m:-m, m:-m].float()
        h, w = c.shape[1:3]
        err = torch.stack([
            (p[:, m + dy : m + dy + h, m + dx : m + dx + w] - c).abs().mean((1, 2, 3))
            for dy in range(-m, m + 1) for dx in range(-m, m + 1)
        ], 1)  # fmt: skip
        best = err.argmin(1)
        out.append(torch.stack([best // (2 * m + 1) - m, best % (2 * m + 1) - m], 1))
    return torch.cat(out)


def walk_binding(views, pos, alive, actions) -> dict:
    """views (B, L, 4, H, W, 3) uint8: the last frame of each latent without the HUD; pos
    (B, L, 4, 2) the true bomber positions in qpx (x, y) at those frames; alive (B, L, 4) true;
    actions (B, L, 4) into each latent. A case: a move into latent k + 1 by a bomber alive in both
    latents whose true camera moved at least MIN_MOVE px on the move's axis. It is right when
    the estimated move has the true sign on that axis and is within MIN_MOVE on the other."""
    b, length = views.shape[:2]
    prev = views[:, :-1].flatten(0, 2)
    cur = views[:, 1:].flatten(0, 2)
    est = view_shift(prev, cur).cpu().numpy().reshape(b, length - 1, 4, 2)  # (dy, dx)
    cam = pos // QPX
    true = (cam[:, 1:] - cam[:, :-1])[..., ::-1]  # (dy, dx)
    act = actions[:, 1:]
    axis = np.where(np.isin(act, (UP, DOWN)), 0, 1)
    on_axis = lambda v: np.take_along_axis(v, axis[..., None], -1)[..., 0]  # noqa: E731
    moves = np.isin(act, (UP, DOWN, LEFT, RIGHT)) & alive[:, 1:] & alive[:, :-1]
    case = moves & (np.abs(on_axis(true)) >= MIN_MOVE)
    off = lambda v: np.take_along_axis(v, 1 - axis[..., None], -1)[..., 0]  # noqa: E731
    ok = (np.sign(on_axis(est)) == np.sign(on_axis(true))) & (
        np.abs(off(est) - off(true)) <= MIN_MOVE
    )
    right = np.where(case, ok, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # a clip with no case is NaN
        per_clip = np.nanmean(right.reshape(b, -1), 1)
    return {"walk_acc": mean_ci(per_clip), "cases": int(case.sum())}
