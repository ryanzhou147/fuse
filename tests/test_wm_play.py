import numpy as np
import pytest

import fuse_core
from bomberwm.data.frames import ViewRenderer, crop_views
from bomberwm.env.config import BOMB, DOWN, LEFT, RIGHT, STOP, UP
from bomberwm.env.sprites import TILE
from bomberwm.env.views import QPX, GameConfig
from bomberwm.wm.canvas import GIVE_UP, bomber_sprites, find_bombers, fog_latent
from bomberwm.wm.model import NO_ACTION, WMConfig, patchify_views
from bomberwm.wm.play import AFTER_STEPS, BOT, HUD_MISS, LOOSE, LiveGame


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


def test_people_and_bots_share_one_game_that_the_model_draws(monkeypatch):
    import torch

    monkeypatch.setattr("bomberwm.wm.play.PATCH", 10**6)  # the copy model's bombers never walk
    monkeypatch.setattr("bomberwm.wm.play.FIX_PCT", 100)  # nor does anything else it draws
    monkeypatch.setattr("bomberwm.wm.play.BOX_PCT", 100)
    model, window = CopyModel(), 4
    s = LiveGame(model, window, 2, 0, "cpu")
    keys = [UP, DOWN, LEFT, RIGHT, UP, BOMB, DOWN]
    for k, key in enumerate(keys):
        bots, _ = fuse_core.bots(0, s.actions, free_for_all=True)
        fake, true = s.step([key, BOT, BOT, key])
        assert s.actions[k].tolist() == [key, *bots[1:3], key]  # seats 1 and 2 are bots
    start = fuse_core.replay(0, s.actions[:0])
    first = ViewRenderer(GameConfig(), "cpu")(start)[0]
    assert fake.shape == true.shape == (2, 4, 160, 144, 3) and fake.dtype == np.uint8
    # the copy model keeps latent 0 through encode/decode, and the screen cuts its picture at the
    # true places; code draws the HUD from the clock
    drawn = torch.as_tensor(s.boards[0])
    at_start = torch.as_tensor(start["pos"][:1]).long() // QPX
    assert (crop_views(drawn, at_start.expand(len(drawn), -1, -1)) == first[None, :, TILE:]).all()
    now = torch.as_tensor(s._true_latent()["pos"]).long() // QPX
    assert (fake[:, :, TILE:] == crop_views(drawn, now).numpy()).all()
    f = fuse_core.replay(0, s.actions, free_for_all=True)
    assert (
        true == ViewRenderer(GameConfig(), "cpu")({n: v[-2:] for n, v in f.items()}).numpy()
    ).all()
    for k, actions in enumerate(model.seen[1::2]):  # 2 denoising steps per latent: one call each
        assert actions.shape[1] == min(k + 2, window) and (actions[:, 0] == NO_ACTION).all()
        assert actions[0, -1].tolist() == s.actions[k].tolist()


def test_a_decided_game_plays_on_as_the_page_then_stops_and_bad_keys_are_refused():
    s = LiveGame(CopyModel(), 4, 1, 3, "cpu")
    with pytest.raises(ValueError):
        s.step([UP, BOT, BOT])
    with pytest.raises(ValueError):
        s.step([BOMB + 1, BOT, BOT, BOT])
    while not s.done:
        s.step([BOT] * 4)
    f = fuse_core.replay(3, s.actions, free_for_all=True)
    decided = int(np.argmax(f["alive"].sum(1) <= 1))  # the tick when one bomber or none is left
    assert 0 < decided < f["tick"][-1] == 2 * len(s.actions)  # the true game went on after it
    assert len(s.actions) == (decided + 1) // 2 + AFTER_STEPS
    with pytest.raises(RuntimeError):
        s.step([BOT] * 4)
    with pytest.raises(ValueError):
        LiveGame(CopyModel(), 1, 1, 0, "cpu")


def test_corner_help_stops_in_a_decided_round_as_on_the_page():
    s = LiveGame(CopyModel(), 4, 1, 2, "cpu")  # seed 2: one bomber is left at step 363
    while fuse_core.replay(2, s.actions, free_for_all=True)["alive"][-1].sum() > 1:
        if len(s.actions) == 361:  # decided on the plan's last tick (726): the help still works
            assert s._moves(0, LEFT, 0, LEFT)
        s.actions = np.concatenate([s.actions, s.bots[None]])
        s.bots, _ = fuse_core.bots(2, s.actions, free_for_all=True)
    alive = fuse_core.replay(2, s.actions, free_for_all=True)["alive"][-1]
    assert alive.sum() == 1  # the winner could move, but fuse_web's Live.moves gives no help
    assert not any(s._moves(int(alive.argmax()), d, 0, d) for d in (UP, DOWN, LEFT, RIGHT))


def test_live_play_asks_fuse_core_for_a_free_for_all(monkeypatch):
    calls = []

    class Spy:  # the real fuse_core, which records the free_for_all of each call
        def __getattr__(self, name):
            def call(*args, **kw):
                calls.append((name, kw.get("free_for_all")))
                return getattr(fuse_core, name)(*args, **kw)

            return call

    monkeypatch.setattr("bomberwm.wm.play.fuse_core", Spy())
    s = LiveGame(CopyModel(), 2, 1, 0, "cpu")
    s.step([s.steer(0, [UP]), BOT, BOT, BOT])  # steer replays a plan, step the game and the bots
    assert {n for n, _ in calls} == {"bots", "replay"} and all(f is True for _, f in calls)


def lost(s):
    """(4,) the bombers alive in the true game that track has not found for over HUD_MISS ticks."""
    return (s.misses[0] > HUD_MISS).numpy() & s.alive()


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


def test_a_resync_brings_back_a_bomber_the_model_lost():
    import torch

    model = TrueArena()
    s = model.session = LiveGame(model, 4, 1, 0, "cpu")
    assert not lost(s).any()  # no step yet
    for _ in range(3):
        s.step([BOT] * 4)
    assert not lost(s).any()  # the model draws the true arena, so track finds every bomber
    s.misses[0, 1] = HUD_MISS + 1  # as if track lost bomber 1
    assert lost(s).tolist() == [False, True, False, False]
    s.resync()  # from the true game again: every bomber is back
    assert not lost(s).any()
    assert s.latents.shape[1] == 1 and torch.equal(s.latents, s._encode(s._true_latent()))
    views, true = s.step([BOT, RIGHT, BOT, BOT])
    assert s.actions[-1, 1] == RIGHT and np.array_equal(views, true)


def hide_seat(arena, fr, seat):
    """arena (F, S, S, 3) with a black tile over the seat's true place in each frame."""
    out = arena.clone()
    for f, (x, y) in enumerate(fr["pos"][:, seat] // QPX):
        out[f, max(0, y - 8) : y + 8, max(0, x - 8) : x + 8] = 0
    return out


WEAR = 72  # levels brighter: each seat's sprite is then above MISS but within LOOSE


def wear_seat(arena, fr, seat):
    """arena (F, S, S, 3) with the tile over the seat's true place WEAR levels brighter."""
    out = arena.clone()
    for f, (x, y) in enumerate(fr["pos"][:, seat] // QPX):
        tile = out[f, max(0, y - 8) : y + 8, max(0, x - 8) : x + 8]
        tile[:] = (tile.int() + WEAR).clamp(max=255).to(out.dtype)
    return out


class WornFirst(TrueArena):  # draws bomber 2 worn at its true place in frame 0 only
    def __call__(self, x, t, actions):
        fr = self.session._true_latent()
        arena = self.session.draw.arena(fr)
        arena[:1] = wear_seat(arena, fr, 2)[:1]
        out = x.clone()
        out[:, -1] = patchify_views(arena[None, None, :, None].float() / 127.5 - 1, 16)[:, 0]
        return out


def test_a_bomber_drawn_wrong_in_frame_0_only_gets_the_patch_there():
    model = WornFirst()
    s = model.session = LiveGame(model, 4, 1, 0, "cpu")
    for _ in range(40):  # the patch covers the frame 0 true place too: no worn px is left
        views, true = s.step([BOT] * 4)
        assert s.patched[2] and np.array_equal(views, true)


class Worn(TrueArena):  # draws bomber 2 worn, at its true place
    def __call__(self, x, t, actions):
        out = super().__call__(x, t, actions)
        fr = self.session._true_latent()
        self.drawn = wear_seat(self.session.draw.arena(fr), fr, 2)
        arena = self.drawn[None, None, :, None].float() / 127.5 - 1
        out[:, -1] = patchify_views(arena, 16)[:, 0]
        return out


def test_a_bomber_the_model_draws_worn_at_its_true_place_stays_found(monkeypatch):
    import torch

    monkeypatch.setattr("bomberwm.wm.play.BOX_PCT", 100)  # the worn rule alone
    model = Worn()
    s = model.session = LiveGame(model, 4, 1, 0, "cpu")
    for _ in range(3):
        s.step([BOT] * 4)
        fr = s._true_latent()
        true_px = torch.as_tensor(fr["pos"][-1:]).long() // QPX
        worn, reach = model.drawn[-1:], torch.full((1, 4), 4)  # what the model drew
        assert not find_bombers(worn, true_px, s.sprites, reach)[1][0, 2]  # the tracker misses it
        assert find_bombers(worn, true_px, s.sprites, reach, LOOSE)[1][0, 2]
        assert not lost(s).any() and s.misses[0, 2] == 0 and not s.patched[2]
        assert s.bombers[0, 2].tolist() == true_px[0, 2].tolist()


def test_a_bomber_the_model_draws_wrong_shows_as_in_the_true_game():
    model = Worn()  # a speckled sprite, or one merged into a near bomber, is as wrong
    s = model.session = LiveGame(model, 4, 1, 0, "cpu")
    for _ in range(3):
        views, true = s.step([BOT] * 4)
        assert s.patched.tolist() == [False, False, True, False] and np.array_equal(views, true)


def test_a_bomber_the_model_draws_too_far_from_its_true_place_goes_back(monkeypatch):
    import torch

    monkeypatch.setattr("bomberwm.wm.play.BOX_PCT", 100)  # only the distance counts here

    from bomberwm.wm.model import unpatchify_views

    class Drift(TrueArena):  # draws bomber 1 a further 4 px right at each step
        def __call__(self, x, t, actions):
            s = self.session
            fr = dict(s._true_latent())
            fr["pos"] = fr["pos"].copy()
            fr["pos"][:, 1, 0] += 4 * QPX * len(s.actions)
            out = x.clone()
            out[:, -1] = patchify_views(s.draw.arena(fr)[None, None, :, None] / 127.5 - 1, 16)[:, 0]
            return out

    model = Drift()
    s = model.session = LiveGame(model, 4, 1, 0, "cpu")
    for k in (1, 2, 3):  # nobody moves in the true game; the model's bomber 1 drifts 4 px a step
        views, true_views = s.step([STOP] * 4)
        assert s.patched.tolist() == [False, k == 3, False, False]
        if k == 3:  # patched: the screen shows it back, and its view is cut at its true place
            assert np.array_equal(views, true_views)
        x, y = (s._true_latent()["pos"][-1, 1] // QPX).tolist()
        assert not lost(s).any()
        assert s.bombers[0, 1].tolist() == [x + 4 * k if k < 3 else x, y]  # back past PATCH px
    fr = s._true_latent()
    newest, true = (
        unpatchify_views(v, s.model.cfg)[0, 0, :, 0] for v in (s.latents[:, -1:], s._encode(fr))
    )
    for cx in (x, x + 12):  # the cells under the sprite at both places now show the true game
        box = (slice(None), slice(y - 8, y + 8), slice(cx - 8, cx + 8))
        assert torch.equal(newest[box], true[box])
    assert not torch.equal(newest, true)  # the rest is still the model's


def test_a_bomber_the_model_loses_goes_back_to_its_true_place_with_no_resync(monkeypatch):
    import torch

    monkeypatch.setattr("bomberwm.wm.play.BOX_PCT", 100)  # the lost rule alone
    from bomberwm.wm.model import unpatchify_views

    class Lose(TrueArena):  # draws the true arena, but never bomber 1
        def __call__(self, x, t, actions):
            s = self.session
            fr = s._true_latent()
            out = x.clone()
            arena = hide_seat(s.draw.arena(fr), fr, 1)[None, None, :, None].float() / 127.5 - 1
            out[:, -1] = patchify_views(arena, 16)[:, 0]
            return out

    model = Lose()
    s = model.session = LiveGame(model, 4, 1, 0, "cpu")
    views, true_views = s.step([STOP] * 4)  # unfound in both frames: lost, so it goes back
    assert np.array_equal(views, true_views)  # the screen shows it back at once: no blink
    fr = s._true_latent()
    x, y = (fr["pos"][-1, 1] // QPX).tolist()
    assert not lost(s).any() and s.misses[0, 1] == 0 and s.bombers[0, 1].tolist() == [x, y]
    assert s.patched.tolist() == [False, True, False, False]
    newest, true = (
        unpatchify_views(v, s.model.cfg)[0, 0, :, 0] for v in (s.latents[:, -1:], s._encode(fr))
    )
    box = (slice(None), slice(y - 8, y + 8), slice(x - 8, x + 8))
    assert torch.equal(newest[box], true[box])  # the cells under it show the true game


class Phantom(TrueArena):  # draws the true arena with one white cell, at row 3, column 3
    cell = (slice(48, 64), slice(48, 64))

    def __call__(self, x, t, actions):
        s = self.session
        arena = s.draw.arena(s._true_latent()).clone()
        arena[:, self.cell[0], self.cell[1]] = 255
        out = x.clone()
        out[:, -1] = patchify_views(arena[None, None, :, None].float() / 127.5 - 1, 16)[:, 0]
        return out


def test_a_cell_the_model_draws_wrong_takes_the_true_game():
    import torch

    model = Phantom()
    s = model.session = LiveGame(model, 4, 1, 0, "cpu")  # bomber 1 sees that cell
    views, true = s.step([STOP] * 4)
    assert s.fixed == 1 and np.array_equal(views, true)  # the screen shows the true cell at once
    true_latent = s._encode(s._true_latent())  # and so does the context of the next step
    assert torch.allclose(s.latents[:, -1:], true_latent, atol=1e-5)


def test_one_wrong_px_in_frame_0_only_takes_the_true_game():
    class Speck(TrueArena):  # the true arena with one magenta px in frame 0, at row 50, column 50
        def __call__(self, x, t, actions):
            s = self.session
            arena = s.draw.arena(s._true_latent()).clone()
            arena[0, 50, 50] = torch.tensor([255, 0, 255], dtype=arena.dtype)
            out = x.clone()
            out[:, -1] = patchify_views(arena[None, None, :, None].float() / 127.5 - 1, 16)[:, 0]
            return out

    import torch

    model = Speck()
    s = model.session = LiveGame(model, 4, 1, 0, "cpu")  # bomber 1 sees that px
    views, true = s.step([STOP] * 4)
    assert s.fixed == 1 and np.array_equal(views, true)


@pytest.mark.parametrize("steps", [1, 3])
def test_a_fixed_cell_at_a_view_edge_shows_the_unfogged_game(steps):
    class Edge(Phantom):  # the true arena with a white cell at px rows 16 to 32, columns 96 to 112
        cell = (slice(16, 32), slice(96, 112))

    model = Edge()
    s = model.session = LiveGame(model, 4, 1, 0, "cpu")
    for _ in range(steps):  # bomber 1 walks 4 px right a step: its view ends at px 96 + 4 * steps
        s.step([RIGHT, STOP, STOP, STOP])
    assert s.bombers[0, 0].tolist() == [24 + 4 * steps, 24]  # so 4 or 12 of the cell's 16 columns
    board, true_board = s.boards
    at = (slice(None), *model.cell)  # both frames
    assert s.fixed == 1 and np.array_equal(board[at], true_board[at])


def test_a_wrong_px_at_the_back_edge_of_a_walking_bombers_view_takes_the_true_game():
    import torch

    # the true arena; with `at` set, one magenta px in frame 0, `at` px right of bomber 1
    class Dot(TrueArena):
        at = None

        def __call__(self, x, t, actions):
            s = self.session
            fr = s._true_latent()
            arena = s.draw.arena(fr).clone()
            if self.at is not None:
                x0, y0 = (fr["pos"][0, 0] // QPX).tolist()
                arena[0, y0, x0 + self.at] = torch.tensor([255, 0, 255], dtype=arena.dtype)
            out = x.clone()
            out[:, -1] = patchify_views(arena[None, None, :, None].float() / 127.5 - 1, 16)[:, 0]
            return out

    model = Dot()
    s = model.session = LiveGame(model, 4, 1, 6, "cpu")
    for _ in range(60):  # bomber 1 walks right until it is past px 80, 2 px a tick
        s.step([RIGHT, STOP, STOP, STOP])
        x0, x1 = (s._true_latent()["pos"][:, 0, 0] // QPX).tolist()
        if x0 >= 80 and x1 == x0 + 2:
            break
    model.at = -71  # in frame 0's view (x0 - 72 to x0 + 71), not in frame 1's (from x0 - 70)
    views, true = s.step([RIGHT, STOP, STOP, STOP])
    x0, x1 = (s._true_latent()["pos"][:, 0, 0] // QPX).tolist()
    assert x0 >= 72 and x1 == x0 + 2  # it still walks right, so the px is at the back edge
    assert s.fixed == 1 and np.array_equal(views, true)


def test_a_wrong_px_under_a_bombers_tracked_sprite_gets_the_patch(monkeypatch):
    import torch

    from bomberwm.wm import play

    def low(*args):  # the tracker finds bomber 1 2 px below its true place, where it is drawn
        fogged, px, misses = fog_latent(*args)
        return fogged, px + torch.tensor([0, 2]) * (torch.arange(4) == 0)[:, None], misses

    monkeypatch.setattr(play, "fog_latent", low)

    class Dot(TrueArena):  # with `at` set, one magenta px there in both frames
        at = None

        def __call__(self, x, t, actions):
            arena = self.session.draw.arena(self.session._true_latent()).clone()
            if self.at is not None:
                arena[:, self.at[1], self.at[0]] = torch.tensor([255, 0, 255], dtype=arena.dtype)
            out = x.clone()
            out[:, -1] = patchify_views(arena[None, None, :, None].float() / 127.5 - 1, 16)[:, 0]
            return out

    model = Dot()
    s = model.session = LiveGame(model, 4, 1, 0, "cpu")
    s.step([STOP] * 4)
    assert not s.patched[0]  # 2 px off, drawn right: no patch
    x, y = (s._true_latent()["pos"][-1, 0] // QPX).tolist()
    r, c = next((r, c) for r in (14, 15) for c in range(TILE) if s.cover[r, c])
    model.at = (x - 8 + c, y - 6 + r)  # under its tracked sprite, below the box at its true place
    views, true = s.step([STOP] * 4)
    assert s.patched[0] and np.array_equal(views, true)


def test_a_tracker_off_by_less_than_patch_does_not_move_a_view(monkeypatch):
    import torch

    from bomberwm.wm import play

    def low(*args):  # the tracker finds bomber 1 6 px low, as when another bomber covers it
        fogged, px, misses = fog_latent(*args)
        return fogged, px + torch.tensor([0, 6]) * (torch.arange(4) == 0)[:, None], misses

    monkeypatch.setattr(play, "fog_latent", low)
    model = TrueArena()
    s = model.session = LiveGame(model, 4, 1, 0, "cpu")
    for _ in range(3):
        views, true = s.step([BOT] * 4)
        assert not s.patched.any() and np.array_equal(views, true)


def test_a_fixed_cell_keeps_the_bomber_the_model_draws_beside_it(monkeypatch):
    import torch

    monkeypatch.setattr("bomberwm.wm.play.BOX_PCT", 100)  # a bomber 6 px off is a wrong box

    class Beside(TrueArena):  # bomber 1 drawn 6 px right of its place, the cell right of it white
        def __call__(self, x, t, actions):
            s = self.session
            fr = dict(s._true_latent())
            fr["pos"] = fr["pos"].copy()
            fr["pos"][:, 0, 0] += 6 * QPX
            arena = s.draw.arena(fr).clone()
            rgb, mask = (v[0, 0] for v in bomber_sprites("cpu"))
            for f, (bx, by) in enumerate(fr["pos"][:, 0] // QPX):
                arena[f, 16:32, 32:48] = 255  # the cell right of the bomber's own cell
                box = arena[f, by - 8 : by + 8, bx - 8 : bx + 8]  # the sprite on top again
                box[:] = torch.where(mask > 0, (rgb * 255).round().to(box.dtype), box)
            out = x.clone()
            out[:, -1] = patchify_views(arena[None, None, :, None].float() / 127.5 - 1, 16)[:, 0]
            return out

    model = Beside()
    s = model.session = LiveGame(model, 4, 1, 0, "cpu")
    s.step([STOP] * 4)
    x, y = (s._true_latent()["pos"][-1, 0] // QPX).tolist()
    assert s.fixed == 1 and s.bombers[0, 0].tolist() == [x + 6, y]  # 6 px off: no bomber patch
    screen = torch.as_tensor(s.boards[0][-1])[None]
    found = find_bombers(screen, s.bombers[:, :], s.sprites, torch.zeros(1, 4, dtype=torch.long))[1]
    assert found[0, 0]  # the fixed cell did not cut the bomber


def test_a_bomber_the_true_arena_covers_takes_its_true_place():
    model = TrueArena()
    s = model.session = LiveGame(model, 4, 1, 0, "cpu")
    draw = s.draw.arena
    s.draw.arena = lambda fr: hide_seat(draw(fr), fr, 2)  # as if a bomber stood in front of 2
    for _ in range(3):
        s.step([BOT] * 4)
        true_px = s._true_latent()["pos"][-1, 2] // QPX
        assert not lost(s).any() and s.misses[0, 2] == 0  # no resync could show it
        assert s.bombers[0, 2].tolist() == true_px.tolist()


def test_canvas_play_greys_a_head_when_its_bomber_dies():
    model = TrueArena()
    s = model.session = LiveGame(model, 4, 1, 3280, "cpu")  # bots: seat 1 dies at step 101, tick 1
    for _ in range(101):
        views, true = s.step([BOT] * 4)
        assert np.array_equal(views[:, :, :TILE], true[:, :, :TILE])  # both frames' HUDs
    assert s._true_latent()["alive"][-1].tolist() == [True, False, True, True]
    s.resync()  # the dead seat stays unfound, never hidden behind a live bomber next to it
    assert s.misses[0, 1] > HUD_MISS and (s.misses[0, [0, 2, 3]] == 0).all()
    s.step([BOT, RIGHT, BOT, BOT])
    assert s.actions[-1, 1] == STOP  # a dead seat plays STOP, as in the data


@pytest.mark.parametrize("frames", [[0, 1], [0]])
def test_a_bomber_the_model_draws_after_its_death_is_patched_away(frames):
    class Ghost(TrueArena):  # draws the true arena, but bomber 1 alive in these frames
        def __call__(self, x, t, actions):
            s = self.session
            fr = dict(s._true_latent())
            fr["alive"] = fr["alive"].copy()
            fr["alive"][frames, 1] = True
            out = x.clone()
            arena = s.draw.arena(fr)[None, None, :, None].float() / 127.5 - 1
            out[:, -1] = patchify_views(arena, 16)[:, 0]
            return out

    model = Ghost()
    s = model.session = LiveGame(model, 4, 1, 3280, "cpu")  # bots: seat 1 dies at step 101, tick 1
    for k in range(104):
        views, true = s.step([BOT] * 4)
        if k >= 100:  # dead in the game: the screen shows the true game there, and a grey head
            assert np.array_equal(views, true) and s.misses[0, 1] == GIVE_UP + 1
        assert s.patched.tolist() == [False, k >= 100, False, False]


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
