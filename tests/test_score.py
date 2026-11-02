import numpy as np
import pytest
import torch

import fuse_core
from bomberwm.data.clips import merge, replay_latents
from bomberwm.data.frames import ViewRenderer
from bomberwm.env.sprites import TILE
from bomberwm.env.views import GameConfig, draw_arena, render_views
from bomberwm.eval.cells import (
    cell_cuts,
    cell_scores,
    memory,
    origins,
    overlap,
    persist,
    returns,
)
from bomberwm.eval.score import mean_ci, view_shift, walk_binding


def random_walk_clips(n=3, length=10, bots_until=0):
    """True clips in which every seat takes random actions from latent 1 on, or the bots'
    actions up to latent `bots_until` (mid-game, where views overlap) and random ones after."""
    rng = np.random.default_rng(4)
    games, out = fuse_core.play(n, 9), []
    for k in range(n):
        played = games["actions"][games["offsets"][k] : games["offsets"][k + 1]][:bots_until]
        rand = rng.integers(0, 5, (length, 4)).astype(np.int8)  # no bombs: nobody dies early
        out.append(
            replay_latents(
                int(games["seeds"][k]), np.concatenate([played, rand]), bots_until, length
            )
        )
    fr, into = merge(out)
    views = ViewRenderer(GameConfig(), "cpu")(fr).view(n, length, 2, 4, 160, 144, 3)
    last = lambda a: a.reshape(n, length, 2, *a.shape[1:])[:, :, 1]  # noqa: E731
    return views[:, :, 1, :, TILE:], last(fr["pos"]), last(fr["alive"]), into


def test_view_shift_finds_a_known_camera_move():
    img = torch.randint(0, 255, (1, 160, 160, 3), dtype=torch.uint8)
    prev, cur = img[:, 8:152, 8:152], img[:, 5:149, 12:156]  # the camera moved up 3, right 4
    assert view_shift(prev, cur).tolist() == [[-3, 4]]


def test_the_true_game_binds_every_walk_and_a_frozen_view_none():
    views, pos, alive, into = random_walk_clips()
    true = walk_binding(views, pos, alive, into)
    assert true["cases"] > 50 and true["walk_acc"]["mean"] == 1.0
    frozen = views[:, :1].expand_as(views)  # a model that repeats its first latent
    assert walk_binding(frozen, pos, alive, into)["walk_acc"]["mean"] == 0.0


def test_a_cut_is_the_arena_cell_under_the_view():
    games = fuse_core.play(1, 2)
    f = fuse_core.replay(int(games["seeds"][0]), games["actions"])
    fr = {n: v[100:103] for n, v in f.items()}  # a few ticks into the game
    arena = draw_arena(fr, GameConfig())
    views = torch.as_tensor(render_views(fr, GameConfig())[:, :, TILE:])
    cuts, inside = cell_cuts(views.flatten(0, 1), origins(fr["pos"]).flatten(0, 1))
    cuts, inside = cuts.view(3, 4, *cuts.shape[1:]), inside.view(3, 4, 17, 17)
    assert (inside.sum((2, 3)) >= 36).all()  # a view at the border shows the outside too
    for k, s, r, c in inside.nonzero().tolist():
        assert np.array_equal(
            cuts[k, s, r, c].numpy(), arena[k, 16 * r : 16 * r + 16, 16 * c : 16 * c + 16]
        )


def test_the_true_game_scores_one_and_a_frozen_view_misses_every_change():
    views, pos, _, _ = random_walk_clips(bots_until=150)
    origin = origins(pos)
    true = cell_scores(views, views[:, 1:], origin, 20)
    assert true["cell_acc"]["mean"] == 1.0 and true["view_agree"]["mean"] == 1.0
    assert true["changed_acc"]["mean"] == 1.0 and true["shared_cells"] > 0
    frozen = cell_scores(views, views[:, :1].expand_as(views[:, 1:]), origin, 20)
    assert frozen["changed_acc"]["mean"] < 0.2 < true["copy_acc"]["mean"] < 1.0
    by = np.array(true["cell_by_latent"])  # (clips, latents, 3): right, copy right, scored
    assert by.shape == (3, views.shape[1] - 1, 3) and (by[..., 0] == by[..., 2]).all()
    rate = by[..., :2].sum((0, 1)) / by[..., 2].sum()
    assert rate[0] == 1.0 and rate[1] == pytest.approx(true["copy_acc"]["mean"], abs=0.05)
    fog = cell_scores(views, torch.full_like(views[:, 1:], 90), origin, 20)
    assert np.isnan(fog["view_agree"]["mean"]) and fog["cell_acc"]["mean"] == 0.0
    moved = torch.roll(views[:, 1:], (-3, 2), (-3, -2))  # the camera off by (3, -2) px
    assert cell_scores(views, moved, origin, 20)["cell_acc"]["mean"] == 1.0


def test_a_return_needs_the_cell_out_of_every_view_and_inside_the_window():
    tin = torch.zeros((7, 4, 17, 17), dtype=torch.bool)
    near = torch.zeros_like(tin)
    seen = {(1, 1): (0, 1, 5), (2, 2): (0, 5), (3, 3): (0, 1, 4)}  # latents fully in seat 0's view
    for (r, c), ks in seen.items():
        tin[list(ks), 0, r, c] = near[list(ks), 0, r, c] = True
    near[2:4, 0, 3, 3] = True  # (3, 3) only slides past the view edge, a few px out
    out = returns(tin, near, window=5)
    assert out[5, 1, 1] == 1 and (out[:, 1, 1] >= 0).sum() == 1  # back after 3 latents out
    assert (out[:, 2, 2] < 0).all()  # out for 4 latents: its last sight left the window
    assert (out[:, 3, 3] < 0).all()  # never out of every view
    long = returns(tin, near, window=5, long=True)  # only the return after the window
    assert long[5, 2, 2] == 0 and (long >= 0).sum() == 1


def test_the_true_game_remembers_every_returning_cell_and_fog_none():
    games = fuse_core.play(3, 9)
    out = []
    for k in (1, 2):  # games with cells that leave every view and come back
        played = games["actions"][games["offsets"][k] : games["offsets"][k + 1]]
        out.append(replay_latents(int(games["seeds"][k]), played, 60, 25))  # the bots' own play
    fr, _ = merge(out)
    views = ViewRenderer(GameConfig(), "cpu")(fr).view(2, 25, 2, 4, 160, 144, 3)[:, :, 1, :, TILE:]
    origin = origins(fr["pos"].reshape(2, 25, 2, 4, 2)[:, :, 1])
    true = cell_scores(views, views[:, 1:], origin, 20)
    assert true["memory_events"] > 10 and true["memory_acc"]["mean"] == 1.0
    events = long = 0  # the returning cells, from `returns` itself: persist must not change them
    for i in range(2):
        tin = cell_cuts(views[i].flatten(0, 1), origin[i].flatten(0, 1))[1].view(25, 4, 17, 17)
        near = overlap(origin[i].flatten(0, 1)).view(25, 4, 17, 17)
        events += int((returns(tin, near, 20)[1:] >= 0).sum())
        long += int((returns(tin, near, 5, long=True)[1:] >= 0).sum())
    assert true["memory_events"] == events and true["memory_self_cases"] > 0
    fog = cell_scores(views, torch.full_like(views[:, 1:], 90), origin, 20)
    assert fog["memory_acc"]["mean"] == 0.0
    assert fog["memory_self_acc"]["mean"] == 1.0  # fog keeps its fog, which `memory` calls wrong
    short = cell_scores(views, views[:, 1:], origin, 5)  # a short window: returns after it
    assert short["memory_long_events"] == long > 0 and short["memory_long_acc"]["mean"] == 1.0
    assert true["memory_self_acc"]["mean"] == 1.0 and short["memory_long_self_acc"]["mean"] == 1.0


def test_a_cell_that_changed_while_hidden_is_an_event_but_not_a_case():
    cut = torch.zeros((3, 4, 17, 17, 16, 16, 3), dtype=torch.uint8)  # real latents 0 to 2
    tin = torch.zeros((3, 4, 17, 17), dtype=torch.bool)
    tin[[0, 2], 0, 5, 5] = True  # seen at 0, back at 2
    last = torch.full((3, 17, 17), -1)
    last[2, 5, 5] = 0
    fc, fin = cut[1:].clone(), tin[1:].clone()
    assert memory(cut, tin, fc, fin, last) == (1, 1, 1)
    cut[2, :, 5, 5] = 200  # a crate burned while nobody saw the cell
    assert memory(cut, tin, cut[1:], fin, last) == (0, 0, 1)


def test_persistence_scores_the_model_against_its_own_last_sight():
    cut = torch.zeros((4, 4, 17, 17, 16, 16, 3), dtype=torch.uint8)  # real latents 0 to 3
    tin = torch.zeros((4, 4, 17, 17), dtype=torch.bool)
    tin[[1, 3], 0, 5, 5] = True  # seen at 1 (a generated latent), hidden at 2, back at 3
    last = torch.full((4, 17, 17), -1)
    last[3, 5, 5] = 1
    fc, fin = cut[1:].clone(), tin[1:].clone()
    fc[:, 0, 5, 5] = 90  # the model draws the cell wrong, the same way both times
    assert memory(cut, tin, fc, fin, last)[:2] == (0, 1)
    assert persist(cut, tin, fc, fin, last) == (1, 0, 1)  # kept, but not true
    fc[2, 0, 5, 5] = 160  # it draws something else on the return: it forgot its own cell
    assert persist(cut, tin, fc, fin, last) == (0, 0, 1)
    fin[0, 0, 5, 5], fin[0, 1, 5, 5], fc[0, 1, 5, 5] = False, True, 160  # seat 1 drew it then
    assert persist(cut, tin, fc, fin, last) == (1, 0, 1)
    fin[0, :, 5, 5] = False  # no generated view had the cell at its last sight: no case
    assert persist(cut, tin, fc, fin, last) == (0, 0, 0)
    fin[0, 0, 5, 5] = True
    last[3, 5, 5] = 0  # the last sight was a real latent: no own cut to keep, so no case
    assert persist(cut, tin, fc, fin, last) == (0, 0, 0)


def test_mean_ci_keeps_each_clip_for_a_paired_test():
    out = mean_ci(np.array([1.0, np.nan, 3.0]))
    assert out["mean"] == 2.0 and out["clips"] == 2
    assert out["per_clip"] == [1.0, None, 3.0]  # the NaN keeps its place, as JSON null
