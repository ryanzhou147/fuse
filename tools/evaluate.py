"""Rollout checks. Held-out clips get `--context` real latents, then the model rolls out twice:
`--horizon` latents with the game's own actions (cells, view agreement and memory: eval.cells) and
with random actions for every seat, which the true game also plays (binding: eval.score). Clips that
reach a kick give the kick score (eval.kicks). The GIF shows the data rollout: true 2 x 2 views
left, generated right.

Scores go to results/, and to the W&B run <run folder>_eval at the checkpoint's step.

Run: uv run python tools/evaluate.py runs/fuse/wm.pt
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from bomberwm import track
from bomberwm.data.clips import Clips, merge, replay_latents
from bomberwm.data.frames import ViewRenderer
from bomberwm.env.sprites import TILE
from bomberwm.env.views import VIEW, GameConfig, frame_grid
from bomberwm.eval.cells import cell_scores, origins
from bomberwm.eval.kicks import kick_clips, kick_scores
from bomberwm.eval.score import walk_binding
from bomberwm.wm.model import NO_ACTION, load
from bomberwm.wm.rollout import canvas_views

CHUNK = 4  # clips per rollout: 8 clips of 68 latents hold 1.2 GB of patches on the GPU
ARENA = (272, 272, 3)  # 17 x 17 cells of 16 px
BIND_HORIZON = 32  # binding latents: random bombs end most games before 64 (2 of 32 lasted)
TRIES = 20  # clips drawn per wanted clip: random bombs can end a game inside the horizon
KICK_AFTER = 10  # kick latents from the kick on
# args of a charted eval
DEFAULTS = ("clips", "context", "horizon", "steps", "seed", "kicks")


def random_clips(clips: Clips, n: int, context: int, horizon: int, rng):
    """n clips whose games last `horizon` latents past the context under random actions."""
    out = []
    for _ in range(n * TRIES):
        k, j0 = clips.pick(rng)
        seed, game = clips.game(k)
        rand = rng.integers(0, NO_ACTION, (horizon, 4)).astype(np.int8)
        clip = replay_latents(seed, np.concatenate([game[: j0 + context - 1], rand]), j0,
                              context + horizon)  # fmt: skip
        if clip is not None:
            out.append(clip)
        if len(out) == n:
            return merge(out)
    raise SystemExit(f"only {len(out)} of {n} clips lasted {horizon} latents")


def roll(model, window, fr, into, horizon, args, dev):
    """Render a clip set and roll the model out from its context, CHUNK clips at a time. Returns,
    for the last frame of each latent: the true views and the true pos and alive from the last
    context latent on, the generated views (horizon latents), and the actions from there on."""
    cfg, n, c = model.cfg, len(into), args.context
    length = c + horizon
    ticks = length * cfg.frames  # per clip
    draw, g = ViewRenderer(GameConfig(), dev), torch.Generator(dev).manual_seed(args.seed)
    reals, fakes = [], []
    for lo in range(0, n, CHUNK):  # the whole set as floats needs about 17 GB of RAM
        part = {k: v[lo * ticks : (lo + CHUNK) * ticks] for k, v in fr.items()}
        real = draw(part).view(-1, length, cfg.frames, 4, 160, 144, 3)
        act = torch.as_tensor(into[lo : lo + CHUNK], device=dev)
        reals.append(real[:, c - 1 :, -1].cpu())
        # the views are cut from the generated arena; the HUD stays black
        arena = draw.arena(part).view(-1, length, cfg.frames, *ARENA)
        pos = torch.as_tensor(part["pos"], device=dev).view(-1, length, cfg.frames, 4, 2)
        views = canvas_views(model, arena[:, :c], pos[:, :c], act, window, args.steps, g)
        fakes.append(torch.cat([views.new_zeros(*views.shape[:3], TILE, VIEW, 3), views], 3).cpu())
    last = lambda a: a.reshape(n, length, cfg.frames, *a.shape[1:])[:, c - 1 :, -1]  # noqa: E731
    return torch.cat(reals), torch.cat(fakes), last(fr["pos"]), last(fr["alive"]), into[:, c - 1 :]


def save_gif(real, fake, path: Path) -> None:
    """Rows of clips; each row shows the real frame left and the generated frame right."""
    rows = np.concatenate([np.concatenate([r, f], 2) for r, f in zip(real, fake, strict=True)], 1)
    imgs = [Image.fromarray(frame) for frame in rows]
    path.parent.mkdir(parents=True, exist_ok=True)
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=110, loop=0)


def no_hud(v: torch.Tensor) -> torch.Tensor:
    """(B, L, 4, 160, 144, 3) -> the views without the HUD."""
    return v[:, :, :, TILE:]


def grid(v: torch.Tensor) -> np.ndarray:
    """(B, L, 4, H, W, 3) -> (B, L, 2H, 2W, 3) 2 x 2 frames."""
    frames = frame_grid(v.flatten(0, 1).numpy())
    return frames.reshape(*v.shape[:2], *frames.shape[1:])


def scores(result: dict) -> dict:
    """The means and ci95 of a result and its case counts, flat, for W&B."""
    out = {}
    for k, v in result.items():
        v = v.get("walk_acc", v) if isinstance(v, dict) else v
        if isinstance(v, dict):
            out[k], out[f"{k}_ci95"] = v["mean"], v["ci95"]
        elif k.endswith(("cases", "events", "cells")):
            out[k] = v
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("ckpt", type=Path)
    ap.add_argument("--data", type=Path, default=Path("data/games"), help="its held-out games")
    ap.add_argument("--clips", type=int, default=32)
    ap.add_argument("--context", type=int, default=4, help="real latents before the rollout")
    ap.add_argument("--horizon", type=int, default=64)
    ap.add_argument("--steps", type=int, default=4, help="denoising steps per latent")
    ap.add_argument("--kicks", type=int, default=128, help="kick clips")
    ap.add_argument("--gif", type=int, default=2, help="clips in the GIF")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device")
    args = ap.parse_args()
    if args.clips < 2 or args.context < 1 or args.horizon < 1 or args.gif > args.clips:
        ap.error("need --clips >= 2, --context >= 1, --horizon >= 1 and --gif <= --clips")
    dev = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, state = load(args.ckpt, dev)
    window, n, c = int(state["args"]["clip"]), args.clips, args.context
    rng = np.random.default_rng(args.seed)

    data = Clips(args.data, c + args.horizon, held_out=True).sample(n, rng)
    real, fake, pos, _, _ = roll(model, window, *data, args.horizon, args, dev)
    cells = cell_scores(no_hud(real), no_hud(fake), origins(pos), window)
    rand = random_clips(Clips(args.data, c, held_out=True), n, c, BIND_HORIZON, rng)
    real_r, fake_r, pos_r, alive_r, acts_r = roll(model, window, *rand, BIND_HORIZON, args, dev)
    kick_data, bombs, bomb_alive = kick_clips(Clips(args.data, 2, held_out=True), args.kicks,
                                              c, KICK_AFTER, rng)  # fmt: skip
    real_k, fake_k, pos_k, _, _ = roll(model, window, *kick_data, 1 + KICK_AFTER, args, dev)
    kick = kick_scores(no_hud(real_k)[:, 2:], no_hud(fake_k)[:, 1:], origins(pos_k[:, 2:]),
                       bombs, bomb_alive)  # fmt: skip
    first = no_hud(real_r)[:, :1]
    gen_views = torch.cat([first, no_hud(fake_r)], 1)
    result = {"ckpt": str(args.ckpt), "step": state["step"], "clips": n, "context": c,
              "horizon": args.horizon, "denoise_steps": args.steps, "seed": args.seed,
              "kicks": args.kicks, **cells, **kick,
              "binding_random": walk_binding(gen_views, pos_r, alive_r, acts_r),
              "binding_true": walk_binding(no_hud(real_r), pos_r, alive_r, acts_r)}  # fmt: skip
    name = f"{args.ckpt.parent.name}_s{state['step']}_c{c}_h{args.horizon}_n{n}"
    name += f"_d{args.steps}_r{args.seed}"
    if args.kicks != ap.get_default("kicks"):
        name += f"_k{args.kicks}"
    out = Path("results") / f"eval_{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    if args.gif:
        gif = Path("outputs/eval") / f"{name}.gif"
        save_gif(grid(real[: args.gif, 1:]), grid(fake[: args.gif]), gif)
    if any(getattr(args, k) != ap.get_default(k) for k in DEFAULTS):
        print(json.dumps(result))  # only the default eval goes to the W&B chart
        return
    # shortcut: W&B drops a step at or below its last one; a re-eval updates only results/.
    folder = Path("runs") / f"{args.ckpt.parent.name}_eval"
    folder.mkdir(parents=True, exist_ok=True)
    run = track.start(folder, vars(args), "eval")
    run.log(scores(result), step=state["step"])
    run.finish()
    print(json.dumps(result))


if __name__ == "__main__":
    main()
