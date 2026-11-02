import numpy as np
import pytest

import fuse_core
from bomberwm.data.frames import ViewRenderer
from bomberwm.env.config import BOMB, DOWN, LEFT, RIGHT, STOP, UP
from bomberwm.env.sprites import TILE
from bomberwm.env.views import GameConfig
from bomberwm.wm.model import NO_ACTION, WMConfig, patchify_views
from bomberwm.wm.play import BOT, HUD_MISS, LiveGame


class CopyModel:
    """Predicts the last context latent again, and records the actions it gets."""

    cfg = WMConfig()

    def __init__(self):
        self.seen = []

    def __call__(self, x, t, actions):
        self.seen.append(actions.clone())
        out = x.clone()
        out[:, -1] = x[:, -2]
        return out


def test_people_and_bots_share_one_game_that_the_model_draws():
    model, window = CopyModel(), 4
    s = LiveGame(model, window, 2, 0, "cpu")
    keys = [UP, DOWN, LEFT, RIGHT, UP, BOMB, DOWN]
    for k, key in enumerate(keys):
        bots, _ = fuse_core.bots(0, s.actions)
        fake, true = s.step([key, BOT, BOT, key])
        assert s.actions[k].tolist() == [key, *bots[1:3], key]  # seats 1 and 2 are bots
    first = ViewRenderer(GameConfig(), "cpu")(fuse_core.replay(0, s.actions[:0]))[0]
    assert fake.shape == true.shape == (2, 4, 160, 144, 3) and fake.dtype == np.uint8
    # the copy model keeps latent 0 through encode/decode; code draws the HUD from the clock
    assert (fake[:, :, TILE:] == first[:, TILE:].numpy()).all()
    f = fuse_core.replay(0, s.actions)
    assert (
        true == ViewRenderer(GameConfig(), "cpu")({n: v[-2:] for n, v in f.items()}).numpy()
    ).all()
    for k, actions in enumerate(model.seen[1::2]):  # 2 denoising steps per latent: one call each
        assert actions.shape[1] == min(k + 2, window) and (actions[:, 0] == NO_ACTION).all()
        assert actions[0, -1].tolist() == s.actions[k].tolist()


def test_a_finished_game_stops_and_bad_keys_are_refused():
    s = LiveGame(CopyModel(), 4, 1, 3, "cpu")
    with pytest.raises(ValueError):
        s.step([UP, BOT, BOT])
    with pytest.raises(ValueError):
        s.step([BOMB + 1, BOT, BOT, BOT])
    while not s.done:
        s.step([BOT] * 4)
    ticks = len(fuse_core.replay(3, s.actions)["tick"]) - 1
    assert len(s.actions) == (ticks + 1) // 2  # the step that ends the game is the last one
    with pytest.raises(RuntimeError):
        s.step([BOT] * 4)
    with pytest.raises(ValueError):
        LiveGame(CopyModel(), 1, 1, 0, "cpu")


class TrueArena:  # draws the true newest arena, fog and all: play must fog it and cut views
    cfg = WMConfig()

    def __init__(self):
        self.session = None

    def __call__(self, x, t, actions):
        s = self.session
        arena = s.draw.arena(s._true_latent())[None, None, :, None].float() / 127.5 - 1
        out = x.clone()
        out[:, -1] = patchify_views(arena, 16)[:, 0]
        return out


def test_a_canvas_model_plays_with_views_cut_from_its_arena():
    import torch

    model = TrueArena()
    s = model.session = LiveGame(model, 4, 1, 0, "cpu")
    for _ in range(10):
        views, true = s.step([RIGHT, DOWN, LEFT, UP])
        assert views.shape == true.shape == (2, 4, 160, 144, 3)
        assert np.array_equal(views, true)  # the HUD is drawn from the clock and the tracker
        board, true_board = s.boards  # the whole arena: the model draws the true one here
        assert board.shape == true_board.shape and np.array_equal(board, true_board)
        assert np.array_equal(true_board, s.draw.arena(s._true_latent()).numpy())
    fogged = s._encode(s._true_latent())  # the true arena, fogged around the true bombers
    assert s.latents.shape[2] == 289 and torch.allclose(s.latents[:, -1], fogged[:, 0], atol=1e-5)
    assert not torch.allclose(fogged, model(s.latents[:, -1:], None, None)[:, -1:], atol=1e-5)


def test_a_bomber_the_model_lost_plays_as_dead():
    import torch

    model = TrueArena()
    s = model.session = LiveGame(model, 4, 1, 0, "cpu")
    assert not s.lost().any() and s.left() == 4  # no step yet
    for _ in range(3):
        s.step([BOT] * 4)
    assert not s.lost().any()  # the model draws the true arena, so track finds every bomber
    s.misses[0, 1] = HUD_MISS + 1  # as if track lost bomber 1
    assert s.lost().tolist() == [False, True, False, False]
    s.bury_lost()
    s.misses = torch.zeros_like(s.misses)  # the model draws it again: it stays dead
    views, true = s.step([BOT, RIGHT, BOT, BOT])
    assert s.actions[-1, 1] == STOP and s.left() == 3
    assert not np.array_equal(views[:, 1, :TILE], true[:, 1, :TILE])  # its HUD head is grey
    s.misses[0, 2] = HUD_MISS + 1
    s.resync()  # from the true game again: every bomber is back
    assert not s.lost().any() and not s.gone.any() and s.left() == 4
    assert s.latents.shape[1] == 1 and torch.equal(s.latents, s._encode(s._true_latent()))
    views, true = s.step([BOT, RIGHT, BOT, BOT])
    assert s.actions[-1, 1] == RIGHT and np.array_equal(views, true)


def test_canvas_play_greys_a_head_when_its_bomber_dies():
    model = TrueArena()
    s = model.session = LiveGame(model, 4, 1, 9, "cpu")  # bots: seat 1 dies at step 113, tick 1
    for _ in range(113):
        views, true = s.step([BOT] * 4)
        assert np.array_equal(views[:, :, :TILE], true[:, :, :TILE])  # both frames' HUDs
    assert s._true_latent()["alive"][-1].tolist() == [True, False, True, True]
    s.resync()  # the dead seat stays unfound, never hidden behind a live bomber next to it
    assert s.misses[0, 1] > HUD_MISS and (s.misses[0, [0, 2, 3]] == 0).all()
    s.step([BOT, RIGHT, BOT, BOT])
    assert s.actions[-1, 1] == STOP  # a dead seat plays STOP, as in the data


def test_memory_play_starts_each_window_with_the_last_sight_as_a_rollout_does():
    import torch

    from bomberwm.wm.rollout import memory_latent

    class MemArena(TrueArena):  # records the context of each new latent
        cfg = WMConfig(memory=3)

        def __call__(self, x, t, actions):
            self.ctx.append(x[:, :-1].clone())
            return super().__call__(x, t, actions)

    model, window = MemArena(), 4
    model.ctx = []
    s = model.session = LiveGame(model, window, 1, 0, "cpu")
    for k in range(8):
        hist = s.latents.clone()  # the fogged latents before this step, up to window - 1 + 3
        s.step([RIGHT, DOWN, LEFT, UP])
        p = max(0, hist.shape[1] - (window - 1))  # the first context latent of this window
        first = memory_latent(hist[:, max(0, p - 3) : p + 1], model.cfg)
        assert torch.allclose(model.ctx[k], torch.cat([first, hist[:, p + 1 :]], 1)), k
        differs = k == 7 and not torch.allclose(first, hist[:, p : p + 1])
        assert k < 7 or differs  # by then the memory latent shows more than the plain latent
    assert s.latents.shape[1] == window - 1 + 3


def test_steer_walks_a_held_turn_around_a_pillar_to_the_opening():
    s = LiveGame(CopyModel(), 4, 1, 0, "cpu")  # seat 0 starts at (row 1, col 1); (2, 2) is rigid
    for _ in range(2):  # 8 px right: on the col 1 / col 2 edge, so the game slides it under (2, 2)
        s.step([RIGHT, BOT, BOT, BOT])
    plain = LiveGame(CopyModel(), 4, 1, 0, "cpu")
    plain.actions, plain.bots = s.actions.copy(), s.bots
    for _ in range(4):
        plain.step([DOWN, BOT, BOT, BOT])
    assert plain._true_latent()["pos"][-1, 0].tolist() == [160, 104]  # stuck above (2, 2)
    assert s.steer(0, [DOWN]) == LEFT and s.steer(0, []) == STOP
    for _ in range(4):
        s.step([s.steer(0, [DOWN]), BOT, BOT, BOT])
    assert s._true_latent()["pos"][-1, 0].tolist() == [96, 144]  # steered: into (2, 1)
    assert s.steer(0, [UP, RIGHT]) == UP  # (2, 2) blocks RIGHT: the older held key wins
