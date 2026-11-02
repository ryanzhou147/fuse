"""Autoregressive rollout: each new frame is denoised from pure noise with Euler steps while the
clean frames before it are context, then it joins the context."""

from itertools import pairwise

import torch

from bomberwm.data.frames import crop_views, in_view
from bomberwm.env.views import QPX, VIEW
from bomberwm.wm.canvas import bomber_sprites, fog_latent, last_seen
from bomberwm.wm.model import NO_ACTION, patchify_views, unpatchify_views


@torch.no_grad()
def next_frame(model, ctx, actions, steps: int = 10, generator=None):
    """ctx (B, C, N, P) clean patches, actions (B, C + 1, 4) into each frame -> (B, 1, N, P).

    The context is encoded once (WorldModel.context); each denoising step runs the new frame
    only. A model without that cache (a test stub) gets the whole window every step."""
    b = ctx.shape[0]
    x = torch.randn((b, 1, *ctx.shape[2:]), device=ctx.device, generator=generator)
    t_ctx = torch.zeros(ctx.shape[:2], device=ctx.device)
    levels = torch.linspace(1, 0, steps + 1).tolist()
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=ctx.is_cuda):
        cache = model.context(ctx, actions[:, :-1]) if hasattr(model, "context") else None
    for now, nxt in pairwise(levels):
        t = torch.full((b, 1), now, device=ctx.device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=ctx.is_cuda):
            if cache is not None:
                x_hat = model.step(x, t, actions[:, -1:], cache).float()
            else:
                t_all = torch.cat([t_ctx, t], 1)
                x_hat = model(torch.cat([ctx, x], 1), t_all, actions)[:, -1:].float()
        # x_t = (1 - t) x + t noise, so dx/dt = (x_t - x) / t; the last step lands on x_hat.
        x = x + (nxt - now) / now * (x - x_hat)
    return x.clamp(-1, 1)


def memory_latent(z: torch.Tensor, cfg) -> torch.Tensor:
    """Fogged latents (B, T, N, P) in time order -> (B, 1, N, P), the last latent's frames
    with each pixel at its last sight in z (canvas.last_seen), as training builds it."""
    frames = unpatchify_views(z, cfg)[:, :, :, 0].flatten(1, 2)  # (B, T * F, S, S, 3)
    return patchify_views(last_seen(frames, -1.0)[:, None, -cfg.frames :, None], cfg.patch)


@torch.no_grad()
def rollout(
    model, frames, actions, window: int = 16, steps: int = 10, generator=None, bombers=None
):
    """frames (B, C, N, P) real context, actions (B, C + H, 4) into each frame -> (B, H, N, P).

    The model sees at most `window` frames (the training clip length). The first frame of each
    window gets NO_ACTION, as the first frame of a training clip does. bombers (B, 4, 2), the px
    of the bombers at the last context frame: each new latent is then fogged outside the views of
    the bombers found in it (canvas.fog_latent), as in training, and the rollout also returns
    those px (B, H, 4, 2) at the last frame of each new latent. With bombers, a memory model
    gets, as the first latent of each window, the last sight of each pixel over up to
    cfg.memory latents before it (memory_latent), as in training."""
    context = frames.shape[1]
    seq = frames
    sprites = None if bombers is None else bomber_sprites(frames.device)
    at, misses = [], None
    memory = model.cfg.memory if bombers is not None else 0
    for k in range(context, actions.shape[1]):
        lo = max(0, k - window + 1)
        into = actions[:, lo : k + 1].clone()
        into[:, 0] = NO_ACTION
        ctx = seq[:, lo:k]
        if memory:
            first = memory_latent(seq[:, max(0, lo - memory) : lo + 1], model.cfg)
            ctx = torch.cat([first, ctx[:, 1:]], 1)
        new = next_frame(model, ctx, into, steps, generator)
        if bombers is not None:
            new, px, misses = fog_latent(new, bombers, model.cfg, sprites, misses)
            bombers = px[:, -1]
            at.append(bombers)
        seq = torch.cat([seq, new], 1)  # the clean frame joins: each step draws its own noise
    return seq[:, context:] if bombers is None else (seq[:, context:], torch.stack(at, 1))


def canvas_views(
    model, arena, pos, actions, window: int, steps: int, generator=None
) -> torch.Tensor:
    """A rollout as views. arena (B, C, F, S, S, 3) uint8 and pos (B, C, F, 4, 2) qpx are the
    true context; actions (B, C + H, 4). The context is fogged as in training. -> (B, H, 4, 144,
    144, 3) uint8: each bomber's view at the last frame of each new latent, cut where the rollout
    found the bombers in the generated arena."""
    b, c, f, side = arena.shape[:4]
    px = pos.long() // QPX
    seen = in_view(px.flatten(0, 2), side).view(b, c, f, side, side, 1)
    ctx = patchify_views((arena * seen)[:, :, :, None].float() / 127.5 - 1, model.cfg.patch)
    start = px[:, -1, -1]
    gen, at = rollout(model, ctx, actions, window, steps, generator, start)
    gen = ((unpatchify_views(gen, model.cfg)[:, :, -1, 0] + 1) * 127.5).round().clamp(0, 255).byte()
    h = gen.shape[1]
    return crop_views(gen.flatten(0, 1), at.flatten(0, 1)).view(b, h, 4, VIEW, VIEW, 3)
