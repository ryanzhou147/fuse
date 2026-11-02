import json
import sys
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "tools"))
import play  # noqa: E402


class FakeGame:
    """Steps without a model; `lost_now` names the seats that the model would lose."""

    boards = None

    def __init__(self):
        self.done, self.steps, self.resyncs = False, 0, 0
        self.lost_now, self.gone = np.zeros(4, bool), np.zeros(4, bool)
        self.alive_now = np.ones(4, bool)

    def lost(self):
        return self.lost_now & ~self.gone

    def resync(self):
        self.resyncs += 1
        self.lost_now, self.gone = np.zeros(4, bool), np.zeros(4, bool)

    def steer(self, seat, held):
        return 0

    def step(self, keys):
        self.steps, self.keys = self.steps + 1, list(keys)
        frames = np.zeros((2, 4, 160, 144, 3), np.uint8)
        return frames, frames

    def bury_lost(self):
        self.gone |= self.lost_now

    def left(self):
        return int((self.alive_now & ~self.gone).sum())

    def alive(self):
        return self.alive_now


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def test_a_seat_stays_with_its_page_until_that_page_stops_sending(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(play.time, "monotonic", clock)
    lobby = play.Lobby(FakeGame)
    assert lobby.key(0, [1], "pagea001", "1.1.1.1")
    assert not lobby.key(0, [2], "pageb002", "2.2.2.2")  # page a holds bomber 1
    assert lobby.key(0, [3], "pagea001", "1.1.1.1") and lobby.move[0] == [3]
    clock.t += play.KEEP + 0.1  # page a went quiet: its bomber is free again
    assert lobby.key(0, [play.BOMB], "pageb002", "2.2.2.2") and lobby.bomb[0]


def test_one_address_plays_at_most_two_bombers_and_fills_at_most_four_viewer_places():
    lobby = play.Lobby(FakeGame, public=True)
    assert lobby.key(0, [1], "pagea001", "1.1.1.1") and lobby.key(1, [1], "pagea002", "1.1.1.1")
    assert not lobby.key(2, [1], "pagea003", "1.1.1.1")
    assert lobby.key(2, [1], "pageb001", "2.2.2.2")
    assert all(lobby.watch(f"pagea00{k}", "1.1.1.1") for k in range(play.PER_ADDRESS))
    assert not lobby.watch("pagea009", "1.1.1.1") and lobby.watch("pageb001", "2.2.2.2")


def test_one_page_cannot_gather_more_than_two_bombers_through_lapsed_seats(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(play.time, "monotonic", clock)
    lobby = play.Lobby(FakeGame, public=True)
    for seat in range(4):  # a seat every 2.1 s: the earlier ones lapse
        lobby.key(seat, [1], "pagea001", "1.1.1.1")
        clock.t += play.KEEP + 0.1
    assert sum(lobby.key(s, [1], "pagea001", "1.1.1.1") for s in range(4)) == 2


def test_one_address_gets_rate_requests_a_second_and_ipv6_counts_by_its_64(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(play.time, "monotonic", clock)
    lobby = play.Lobby(FakeGame, public=True)
    assert all(lobby.allow("1.1.1.1") for _ in range(play.RATE))
    assert not lobby.allow("1.1.1.1") and lobby.allow("2.2.2.2")
    clock.t += 1
    assert lobby.allow("1.1.1.1")
    assert play.client_key("2001:db8::1") == play.client_key("2001:db8::ffff") == "2001:db8::/64"
    assert play.client_key("::ffff:1.2.3.4") == "1.2.3.4" and play.client_key("x") == "x"


def test_only_max_viewers_pages_watch_at_once(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(play.time, "monotonic", clock)
    monkeypatch.setattr(play, "MAX_VIEWERS", 2)
    lobby = play.Lobby(FakeGame)
    assert lobby.watch("viewer01", "1.1.1.1") and lobby.watch("viewer02", "2.2.2.2")
    assert not lobby.watch("viewer03", "3.3.3.3")
    assert lobby.watch("viewer01", "1.1.1.1")  # a page that watches keeps its place
    assert lobby.status()["full"]
    clock.t += play.VIEWER_S + 0.1
    assert lobby.watch("viewer03", "3.3.3.3") and not lobby.status()["full"]


def test_pages_that_wake_together_share_one_png_of_the_frame(monkeypatch):
    made = []
    monkeypatch.setattr(play, "side_by_side", lambda *a: made.append(1) or b"png")
    lobby = play.Lobby(FakeGame)
    frames = np.zeros((2, 4, 160, 144, 3), np.uint8)
    pages = [threading.Thread(target=lobby.image, args=(0, 0, False)) for _ in range(20)]
    for t in pages:
        t.start()
    lobby._show(lobby.game, 0, 0, frames, frames, None, False)  # all 20 wake on this frame
    for t in pages:
        t.join()
    assert len(made) == 1


def test_a_person_who_takes_a_lost_bots_seat_re_syncs_the_model():
    lobby = play.Lobby(FakeGame, public=True)
    game = lobby.game
    game.lost_now[1] = True
    lobby._tick()  # a bot that the model lost: it counts as dead
    assert game.gone[1]
    lobby.key(1, [1], "pagea001", "1.1.1.1")  # a person takes its seat
    lobby._tick()
    assert game.resyncs == 1 and not game.gone.any() and lobby.ended is None


def test_a_public_round_ends_when_a_team_has_no_bomber_left():
    lobby = play.Lobby(FakeGame, public=True)
    lobby.game.lost_now[[1, 3]] = True  # both bots of team 2 lost: 2 bombers left, but no enemy
    lobby._tick()
    assert lobby.ended is not None


def test_a_public_round_goes_on_after_a_loss_and_ends_when_one_bomber_is_left(monkeypatch, capsys):
    clock = Clock()
    monkeypatch.setattr(play.time, "monotonic", clock)
    lobby = play.Lobby(FakeGame, public=True)
    first = lobby.game
    first.lost_now[0] = True
    lobby._tick()  # bomber 1 counts as dead: 3 are left, the round goes on
    assert first.gone.tolist() == [True, False, False, False] and lobby.ended is None
    assert "the model lost bomber 1 (bot)" in capsys.readouterr().out
    first.lost_now[1:3] = True
    lobby._tick()  # 1 left: the round is over
    assert lobby.ended is not None
    lobby._tick()
    assert lobby.game is first and first.steps == 2  # the pause: no step, the same game
    clock.t += play.ROUND_PAUSE
    lobby._tick()
    assert lobby.game is not first and lobby.game.steps == 1 and lobby.ended is None


def test_a_person_plays_on_after_a_loss_until_they_die_in_the_true_game(monkeypatch, capsys):
    clock = Clock()
    monkeypatch.setattr(play.time, "monotonic", clock)
    lobby = play.Lobby(FakeGame, public=True)
    game = lobby.game
    lobby.key(0, [play.BOMB], "pagea001", "1.1.1.1")  # a person plays bomber 1
    game.lost_now[[0, 2]] = True
    lobby._tick()  # the model lost the person's bomber: start again from the true game
    assert game.resyncs == 1 and not game.gone.any() and lobby.ended is None
    assert lobby.made == 0  # the frames that lost the person were not shown
    assert "re-synced to the true game: the model lost bombers [1, 3]" in capsys.readouterr().out
    game.lost_now[3] = True
    lobby._tick()  # only a bot: it counts as dead
    assert game.resyncs == 1 and game.gone.tolist() == [False, False, False, True]
    game.alive_now[0] = False
    lobby._tick()  # the person died in the true game: no person has a bomber, the round is over
    assert lobby.ended is not None
    lobby.key(0, [play.BOMB], "pagea001", "1.1.1.1")  # a press in the pause between rounds
    clock.t += play.ROUND_PAUSE
    lobby._tick()
    assert lobby.game is not game and lobby.game.steps == 1
    assert lobby.game.keys[0] != play.BOMB  # the press in the pause dropped no bomb


def test_pages_hear_that_a_public_round_is_over_even_if_a_frame_comes_late(monkeypatch):
    timers = []  # each frame's (function, args), run by hand in the order a slow thread could
    timer = lambda s, f, a: SimpleNamespace(start=lambda: timers.append((f, a)))  # noqa: E731
    monkeypatch.setattr(play.threading, "Timer", timer)
    lobby = play.Lobby(FakeGame, public=True)
    lobby._tick()  # step 0
    lobby.game.lost_now[:3] = True
    lobby._tick()  # step 1: 1 bomber left
    for f, a in [timers[0], timers[2], timers[3], timers[1]]:  # step 0's frame 1 comes last
        f(*a)
    assert lobby.done


def test_a_private_game_plays_on_with_a_lost_bomber():
    lobby = play.Lobby(FakeGame)
    lobby.game.lost_now[:] = True
    for _ in range(3):
        lobby._tick()
    assert lobby.game.steps == 3 and lobby.ended is None and not lobby.game.gone.any()


def test_a_page_gets_each_frame_once_and_a_repeat_at_most_once_per_wait(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(play.time, "monotonic", clock)  # the condition wait keeps the real clock
    lobby = play.Lobby(FakeGame)
    frames = np.zeros((2, 4, 160, 144, 3), np.uint8)
    lobby._show(lobby.game, 0, 0, frames, frames, None, False)
    assert lobby.image(0, -1, False, "pagea001")[2] == 1
    assert lobby.image(0, -1, False, "pagea001")[0] is None  # no new frame in WAIT s: no image
    assert lobby.image(0, -1, False, "pageb002")[2] == 1  # another page gets it at once
    clock.t += play.WAIT
    assert lobby.image(0, -1, True, "pagea001")[0]  # the same frame again (T after a game over)


def test_a_private_lobby_lets_one_address_play_all_four_bombers():
    lobby = play.Lobby(FakeGame)
    assert all(lobby.key(s, [1], f"pagea00{s}", "1.1.1.1") for s in range(4))


def test_the_public_server_refuses_reset_and_taken_seats_and_tells_its_status(monkeypatch):
    monkeypatch.setattr(play.time, "monotonic", Clock())  # no repeat frame within WAIT
    lobby = play.Lobby(FakeGame, public=True)
    server = ThreadingHTTPServer(("127.0.0.1", 0), play.handler(lobby, "page"))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    def post(path, body):
        req = urllib.request.Request(base + path, body.encode(), method="POST")
        try:
            return urllib.request.urlopen(req).status
        except urllib.error.HTTPError as e:
            return e.code

    try:
        try:
            urllib.request.urlopen(base + "/status")
            raise AssertionError("/status must say 503 before the first frame")
        except urllib.error.HTTPError as e:
            assert e.code == 503 and e.headers["Access-Control-Allow-Origin"] == "*"
        frames = np.zeros((2, 4, 160, 144, 3), np.uint8)
        lobby._show(lobby.game, 0, 0, frames, frames, None, False)
        assert post("/reset", "") == 403
        assert post("/key", "pagea001,1,4") == 200
        assert post("/key", "pageb002,1,2") == 409
        assert post("/key", "PAGE-A,1,2") == 400  # not a page id
        assert post("/key", "pagea001,5,1") == 400
        with urllib.request.urlopen(base + "/status") as r:
            assert r.headers["Access-Control-Allow-Origin"] == "*"
            assert json.loads(r.read()) == {"players": 1, "viewers": 0, "full": False}
        frame = base + "/frame?seat=0&after=-1&id=pagea001"
        assert urllib.request.urlopen(frame).status == 200
        with urllib.request.urlopen(frame) as r:  # no new frame in WAIT s: no image, but the state
            assert r.status == 204 and r.headers["X-Done"] == "0" and not r.read()
        try:
            urllib.request.urlopen(base + "/board")  # a board needs a page id
            raise AssertionError("/board must refuse a request without an id")
        except urllib.error.HTTPError as e:
            assert e.code == 400
        monkeypatch.setattr(play, "RATE", 0)  # no budget: every request is one too many
        assert post("/key", "pagea001,1,4") == 429
    finally:
        server.shutdown()
