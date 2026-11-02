import numpy as np
import torch

import fuse_core
from bomberwm.data.clips import Clips
from bomberwm.data.frames import ViewRenderer
from bomberwm.env.sprites import TILE
from bomberwm.env.views import QPX, GameConfig
from bomberwm.eval.cells import origins
from bomberwm.eval.kicks import kick_clips, kick_scores, kicks

AFTER = 10  # latents after the kick, 2 ticks each


def tick_clips(n=2):
    """The true views, camera origins, bomb centres and bomb flags of the AFTER latents (every
    2nd tick) after n kicks in bot games."""
    games = fuse_core.play(4, 3)
    out = []
    for k in range(4):
        f = fuse_core.replay(int(games["seeds"][k]), games["actions"][
            games["offsets"][k] : games["offsets"][k + 1]])  # fmt: skip
        for t, path in kicks(f, 2 * AFTER):
            if t + 2 * AFTER <= len(f["tick"]):
                out.append((f, t, path))
    assert len(out) >= n, len(out)
    views, origin, bombs, alive = [], [], [], []
    for f, t, path in out[:n]:
        ticks = np.arange(t, t + 2 * AFTER, 2)
        fr = {name: v[ticks] for name, v in f.items()}
        views.append(ViewRenderer(GameConfig(), "cpu")(fr)[:, :, TILE:])
        origin.append(origins(fr["pos"]))
        live = np.arange(0, 2 * AFTER, 2) < len(path)
        bombs.append(torch.as_tensor(path[np.minimum(np.arange(0, 2 * AFTER, 2), len(path) - 1)]))
        alive.append(torch.as_tensor(live))
    return torch.stack(views), torch.stack(origin), torch.stack(bombs), torch.stack(alive)


def test_kicks_finds_bombs_that_start_to_slide():
    games = fuse_core.play(1, 3)
    f = fuse_core.replay(int(games["seeds"][0]), games["actions"])
    found = kicks(f, 20)
    assert len(found) > 0
    for _, path in found:
        assert np.abs(path[1] - path[0]).sum() >= 4  # 6 px per tick at first


def test_the_true_game_tracks_every_kick_and_a_frozen_view_misses_them():
    views, origin, bombs, alive = tick_clips()
    true = kick_scores(views, views, origin, bombs, alive)
    assert true["kick_cases"] > 10 and true["kick_acc"]["mean"] == 1.0
    fog = kick_scores(views, torch.full_like(views, 90), origin, bombs, alive)
    assert fog["kick_acc"]["mean"] == 0.0
    frozen = views[:, :1].expand_as(views)  # the bomb stays where it was kicked
    assert kick_scores(views, frozen, origin, bombs, alive)["kick_acc"]["mean"] < 0.5


def test_kicks_follow_bombs_when_their_slots_change_order():
    games = fuse_core.play(12, 7)
    found = 0
    for k in range(12):
        acts = games["actions"][games["offsets"][k] : games["offsets"][k + 1]]
        found += len(kicks(fuse_core.replay(int(games["seeds"][k]), acts), 20))
    engine = int(games["kicks"].sum())  # also kicks that a wall stops at once: no 16 qpx move
    assert 0.7 * engine <= found <= engine


def test_kick_clips_give_the_bomb_at_the_last_tick_of_each_latent_from_the_kick(tmp_path):
    np.savez(tmp_path / "games.npz", **fuse_core.play(4, 3))
    clips = Clips(tmp_path, 2)  # the 3 games that are not held out
    (fr, into), bombs, alive = kick_clips(clips, 3, 4, AFTER, np.random.default_rng(0))
    assert into.shape == (3, 4 + 1 + AFTER, 4) and alive[:, 0].all()
    last = {
        n: v.reshape(3, 4 + 1 + AFTER, 2, *v.shape[1:])[:, 5:, 1] for n, v in fr.items()
    }  # latent j: context + 1
    for c, j in zip(*alive.nonzero(as_tuple=True), strict=True):
        live = last["bmask"][c, j]
        at = np.stack([last["by"][c, j], last["bx"][c, j]], 1)[live] // QPX
        assert (np.abs(at - bombs[c, j].numpy()).sum(1) == 0).any()  # where the kick score looks
    before = {n: v.reshape(3, 4 + 1 + AFTER, 2, *v.shape[1:])[:, 4, 1] for n, v in fr.items()}
    for c in range(3):  # the first generated latent: the bomb still rests on its cell centre
        at = np.stack([before["by"][c], before["bx"][c]], 1)[before["bmask"][c]] // QPX
        moved = np.abs(at - bombs[c, 0].numpy()).sum(1)
        assert (((at - 8) % 16 == 0).all(1) & (moved > 0) & (moved <= 12)).any()
    kicked = [np.abs(np.diff(bombs[c][alive[c]].numpy(), axis=0)).sum() for c in range(3)]
    assert min(kicked) > 0  # the bomb moves after the kick
