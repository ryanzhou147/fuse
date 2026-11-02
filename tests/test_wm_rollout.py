import torch

from bomberwm.wm.model import NO_ACTION
from bomberwm.wm.rollout import canvas_views, rollout


def test_rollout_follows_the_actions_and_slides_the_window():
    seen = []

    def oracle(x, t, actions):
        # Predicts a new frame filled with the first agent's action into it.
        seen.append((x.shape[1], actions[:, 0].clone(), t.clone()))
        out = x.clone()
        out[:, -1] = actions[:, -1, 0, None, None].float() / 10
        return out

    b, context, horizon, window = 2, 3, 6, 4
    frames = torch.zeros(b, context, 5, 2)
    actions = torch.randint(0, NO_ACTION, (b, context + horizon, 4))
    out = rollout(oracle, frames, actions, window=window, steps=3)
    assert out.shape == (b, horizon, 5, 2)
    want = actions[:, context:, 0, None, None].float().expand(-1, -1, 5, 2) / 10
    assert torch.allclose(out, want)
    assert max(n for n, _, _ in seen) == window
    assert all((first == NO_ACTION).all() for _, first, _ in seen)
    assert all((t[:, :-1] == 0).all() and (t[:, -1] > 0).all() for _, _, t in seen)


def test_each_euler_step_stays_on_the_noise_to_frame_line():
    from bomberwm.wm.rollout import next_frame

    clean = torch.full((1, 1, 5, 2), 0.5)
    inputs = []

    def oracle(x, t, actions):
        inputs.append((x[:, -1].clone(), t[0, -1].item()))
        return clean.expand_as(x)  # a perfect prediction of the clean frame

    gen = torch.Generator().manual_seed(0)
    noise = torch.randn((1, 1, 5, 2), generator=torch.Generator().manual_seed(0))
    out = next_frame(
        oracle, torch.zeros(1, 2, 5, 2), torch.zeros(1, 3, 4, dtype=torch.long), 4, gen
    )
    for x, t in inputs:  # with a perfect x_hat, Euler must follow x_t = (1 - t) x + t noise
        assert torch.allclose(x, (1 - t) * clean[:, 0] + t * noise[:, 0], atol=1e-6)
    assert [t for _, t in inputs] == [1.0, 0.75, 0.5, 0.25]
    assert torch.allclose(out, clean)


def test_a_rollout_with_the_context_cache_matches_one_without():
    from bomberwm.wm.model import WMConfig, WorldModel

    torch.manual_seed(0)
    model = WorldModel(WMConfig(dim=48, depth=2, heads=4, grid_h=4, grid_w=3)).eval()
    for p in model.parameters():
        torch.nn.init.normal_(p, std=0.05)
    cfg = model.cfg
    frames = torch.randn(2, 3, cfg.tokens, cfg.patch_dim)
    actions = torch.randint(0, NO_ACTION, (2, 7, 4))

    def run(m):
        return rollout(
            m, frames, actions, window=4, steps=3, generator=torch.Generator().manual_seed(1)
        )

    uncached = run(lambda x, t, a: model(x, t, a))  # a plain callable has no .context
    assert torch.allclose(run(model), uncached, atol=1e-4)


def test_a_canvas_rollout_finds_the_bombers_and_fogs_each_latent(tmp_path):
    import numpy as np

    import fuse_core
    from bomberwm.data.clips import Clips
    from bomberwm.data.frames import ViewRenderer, in_view
    from bomberwm.env.views import QPX, GameConfig
    from bomberwm.wm.model import WMConfig, patchify_views

    np.savez(tmp_path / "games.npz", **fuse_core.play(3, 5))
    length, context = 8, 2
    fr, into = Clips(tmp_path, length).sample(1, np.random.default_rng(0))
    arena = ViewRenderer(GameConfig(), "cpu").arena(fr)
    px = torch.as_tensor(fr["pos"]).long() // QPX
    fog = in_view(px, arena.shape[1])[..., None]
    shape = (1, length, 2, 1, *arena.shape[1:])
    clean, fogged = (
        patchify_views(a.view(shape).float() / 127.5 - 1, 16) for a in (arena, arena * fog)
    )
    assert not torch.equal(clean, fogged)
    calls = []

    class Oracle:  # draws the true arena, fog and all: the rollout must fog it itself
        cfg = WMConfig()

        def __call__(self, x, t, actions):
            calls.append(1)
            out = x.clone()
            out[:, -1] = clean[:, context + len(calls) - 1]
            return out

    last = px.view(1, length, 2, 4, 2)[:, context - 1, -1]
    out, at = rollout(Oracle(), fogged[:, :context], torch.as_tensor(into), 4, 1, bombers=last)
    assert torch.equal(at, px.view(1, length, 2, 4, 2)[:, context:, -1])
    assert torch.allclose(out, fogged[:, context:], atol=1e-5)


def test_canvas_views_of_a_true_rollout_are_the_true_views(tmp_path):
    import numpy as np

    import fuse_core
    from bomberwm.data.clips import Clips
    from bomberwm.data.frames import ViewRenderer
    from bomberwm.env.sprites import TILE
    from bomberwm.env.views import GameConfig
    from bomberwm.wm.model import WMConfig, patchify_views

    np.savez(tmp_path / "games.npz", **fuse_core.play(3, 5))
    length, context = 8, 2
    fr, into = Clips(tmp_path, length).sample(2, np.random.default_rng(1))
    draw = ViewRenderer(GameConfig(), "cpu")
    arena = draw.arena(fr).view(2, length, 2, 272, 272, 3)
    clean = patchify_views(arena[:, :, :, None].float() / 127.5 - 1, 16)
    calls = []

    class Oracle:
        cfg = WMConfig()

        def __call__(self, x, t, actions):
            calls.append(1)
            out = x.clone()
            out[:, -1] = clean[:, context + len(calls) - 1]
            return out

    pos = torch.as_tensor(fr["pos"]).view(2, length, 2, 4, 2)
    views = canvas_views(
        Oracle(), arena[:, :context], pos[:, :context], torch.as_tensor(into), 4, 1
    )
    true = draw(fr).view(2, length, 2, 4, 160, 144, 3)[:, context:, -1, :, TILE:]
    assert views.shape == true.shape and torch.equal(views, true)


def test_a_memory_rollout_starts_each_window_with_the_last_sight_since_the_context(tmp_path):
    import numpy as np

    import fuse_core
    from bomberwm.data.clips import Clips
    from bomberwm.data.frames import ViewRenderer, in_view
    from bomberwm.env.views import QPX, GameConfig
    from bomberwm.wm.canvas import last_seen
    from bomberwm.wm.model import WMConfig, patchify_views, unpatchify_views

    np.savez(tmp_path / "games.npz", **fuse_core.play(3, 5))
    length, context, window = 8, 2, 4
    fr, into = Clips(tmp_path, length).sample(1, np.random.default_rng(0))
    arena = ViewRenderer(GameConfig(), "cpu").arena(fr)
    px = torch.as_tensor(fr["pos"]).long() // QPX
    shape = (1, length, 2, 1, *arena.shape[1:])
    clean, fogged = (
        patchify_views(a.view(shape).float() / 127.5 - 1, 16)
        for a in (arena, arena * in_view(px, arena.shape[1])[..., None])
    )
    firsts = []

    class Oracle:  # draws the true arena and records the first latent of each window
        cfg = WMConfig(memory=2)

        def __call__(self, x, t, actions):
            firsts.append(x[:, 0].clone())
            out = x.clone()
            out[:, -1] = clean[:, context + len(firsts) - 1]
            return out

    last = px.view(1, length, 2, 4, 2)[:, context - 1, -1]
    rollout(Oracle(), fogged[:, :context], torch.as_tensor(into), window, 1, bombers=last)
    img = unpatchify_views(fogged, Oracle.cfg)[:, :, :, 0]  # (1, length, 2, S, S, 3)

    def mem(lo):  # the last sight over latents lo - 2 .. lo (memory 2), from the true latents
        sight = last_seen(img[:, max(0, lo - 2) : lo + 1].flatten(1, 2), -1.0)[:, -2:]
        return patchify_views(sight[:, None, :, None], 16)

    assert [max(0, k - window + 1) for k in range(context, length)] == [0, 0, 1, 2, 3, 4]
    for k, first in enumerate(firsts, context):
        assert torch.allclose(first, mem(max(0, k - window + 1))[:, 0], atol=1e-5), k
    assert not torch.allclose(mem(4), fogged[:, 4:5], atol=1e-5)  # the memory adds pixels
    uncapped = last_seen(img[:, :5].flatten(1, 2), -1.0)[:, None, -2:, None]
    assert not torch.allclose(mem(4), patchify_views(uncapped, 16), atol=1e-5)  # the cap counts
