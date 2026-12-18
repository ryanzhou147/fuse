"""Export what the in-browser demo (site/play) needs: the model as one ONNX graph (fp16 weights,
fp32 maths) and the sprite atlases.

The graph makes one new latent: frames (2, 272, 272, 3) uint8 from the context latents as uint8
frames (C, 2, 272, 272, 3), C from 1 to window - 1, the actions into each latent (C + 1, 4) and
the start noise. It encodes the context once (WorldModel.context) and runs the 2 denoising steps
of rollout.next_frame. The context is uint8, not the float frames of LiveGame: 1/8 of the upload.
The browser plays with a window of PLAY_WINDOW latents, not the training clip, for speed.

Run: uv run python tools/export_web.py runs/fuse/wm.pt site/play
"""

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import numpy_helper
from torch import nn

from bomberwm.env.sprites import clock_atlas, ground_atlas, head_atlas, layer_atlases
from bomberwm.env.views import FUSE_LOOKS, GameConfig
from bomberwm.wm.model import load, patchify_views, unpatchify_views

STEPS = 2  # denoising steps per latent, as tools/play.py
MIN_HALF = 4096  # weights with at least this many numbers are stored as fp16
# Latents in the browser's window (C up to 4), not the training clip (20): about 87 ms a step on a
# mid-range GPU (20 fps) against 200 ms, with the same one-step error.
PLAY_WINDOW = 5


def palette() -> np.ndarray:
    """(K, 3) uint8: every colour of the sprites, and the black fog. The true arena has no other."""
    atl = layer_atlases(FUSE_LOOKS)
    cols = [ground_atlas().reshape(-1, 3), np.zeros((1, 3), np.uint8)]
    cols += [a[a[..., 3] > 0][:, :3] for a in atl.values()]
    return np.unique(np.concatenate(cols), axis=0)


class NextLatent(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.register_buffer("palette", torch.as_tensor(palette()).float(), persistent=False)

    def forward(self, ctx, into, noise):
        """ctx (C, F, S, S, 3) uint8, into (C + 1, 4) int64, noise (1, 1, N, P) float32 -> the
        new latent's frames (F, S, S, 3) uint8, as LiveGame makes them, and the same frames with
        each pixel at its nearest sprite colour, for the screen: the model leaves speckles of
        noise in the ground around a moving bomber (outputs/steps_check: 8 steps do not)."""
        m = self.model
        x_ctx = patchify_views(ctx[None, :, :, None].float() / 127.5 - 1, m.cfg.patch)
        cache = m.context(x_ctx, into[None, :-1])
        x, act = noise, into[None, -1:]
        levels = torch.linspace(1, 0, STEPS + 1).tolist()
        for now, nxt in zip(levels, levels[1:], strict=False):
            x_hat = m.step(x, torch.full((1, 1), now), act, cache)
            x = x + (nxt - now) / now * (x - x_hat)
        frames = unpatchify_views(x.clamp(-1, 1), m.cfg)[0, 0, :, 0]
        frames = ((frames + 1) * 127.5).round().clamp(0, 255)
        # nearest by |f - p|^2 = |f|^2 - 2 f.p + |p|^2, without a (..., K, 3) tensor
        near = (frames @ (-2 * self.palette.T) + (self.palette**2).sum(-1)).argmin(-1)
        return frames.to(torch.uint8), self.palette[near].to(torch.uint8)


def half_weights(path: Path) -> None:
    """Store the big fp32 weights as fp16 with a Cast to fp32 after each: half the download, the
    same fp32 maths (ORT folds the casts when it loads the graph)."""
    g = onnx.load(path)
    casts = []
    for init in g.graph.initializer:
        if init.data_type == onnx.TensorProto.FLOAT and np.prod(init.dims) >= MIN_HALF:
            name = init.name
            init.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(init).astype(np.float16),
                                                  name + "_fp16"))  # fmt: skip
            casts.append(onnx.helper.make_node("Cast", [name + "_fp16"], [name], to=1))
    nodes = [*casts, *g.graph.node]  # casts before their users: the order stays topological
    del g.graph.node[:]
    g.graph.node.extend(nodes)
    onnx.save(g, path)


def export(model, window: int, out: Path) -> None:
    cfg = model.cfg
    side = cfg.grid_h * cfg.patch
    c = 3  # an example size; C is dynamic
    ctx = torch.zeros((c, cfg.frames, side, side, 3), dtype=torch.uint8)
    into = torch.zeros((c + 1, 4), dtype=torch.int64)
    noise = torch.zeros((1, 1, cfg.tokens, cfg.patch_dim))
    ctx_dim = torch.export.Dim("C", min=1, max=window - 1)
    torch.onnx.export(
        NextLatent(model).eval(),
        (ctx, into, noise),
        out,
        input_names=["ctx", "into", "noise"],
        output_names=["frames", "shown"],
        dynamic_shapes={"ctx": {0: ctx_dim}, "into": {0: ctx_dim + 1}, "noise": None},
        opset_version=18,
        external_data=False,
    )
    half_weights(out)


def atlases(out: Path) -> dict:
    """One raw uint8 file of the atlases the page draws with; returns {name: [offset, shape]}."""
    cfg = GameConfig()
    atl = layer_atlases(FUSE_LOOKS)
    parts = {
        "ground": ground_atlas(),  # (5, 16, 16, 3) by ground code
        "item": atl["item"],  # RGBA, index 0 empty
        "flame": atl["flame"],
        "bomb": atl["bomb"],
        "agent": atl["agent"],
        "head": head_atlas(),  # (4, 2, 16, 16, 3): alive, dead
        "clock": clock_atlas(cfg.max_ticks // cfg.ticks_per_second),  # (91, 14, 36, 3)
    }
    index, at = {}, 0
    with open(out, "wb") as f:
        for name, a in parts.items():
            a = np.ascontiguousarray(a, np.uint8)
            index[name] = [at, list(a.shape)]
            f.write(a.tobytes())
            at += a.nbytes
    return index


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("ckpt", type=Path)
    ap.add_argument("out", type=Path, help="folder, e.g. site/play")
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    model, state = load(args.ckpt, "cpu")
    window = min(PLAY_WINDOW, int(state["args"]["clip"]))
    args.out.mkdir(parents=True, exist_ok=True)
    export(model, window, args.out / "fuse.onnx")
    cfg = GameConfig()
    meta = {
        "window": window,
        "onnx_bytes": (args.out / "fuse.onnx").stat().st_size,  # for the download bar
        "memory": model.cfg.memory,
        "atlas": atlases(args.out / "atlas.bin"),
        "game": {"max_ticks": cfg.max_ticks, "ticks_per_second": cfg.ticks_per_second},  # the HUD
    }
    (args.out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print("wrote", *sorted(p.name for p in args.out.iterdir()))


if __name__ == "__main__":
    main()
