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
    """Steps without a model; the game ends after step `ends_at`."""

    boards = None

    def __init__(self):
        self.done, self.steps, self.ends_at = False, 0, None

    def steer(self, seat, held):
        return 0

    def step(self, keys):
        self.steps, self.keys = self.steps + 1, list(keys)
        self.done = self.steps == self.ends_at
        frames = np.zeros((2, 4, 160, 144, 3), np.uint8)
        return frames, frames


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def test_a_seat_stays_with_its_page_until_that_page_stops_sending(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(play.time, "monotonic", clock)
    lobby = play.Lobby(FakeGame)
    assert lobby.key(0, [1], "pagea001")
    assert not lobby.key(0, [2], "pageb002")  # page a holds bomber 1
    assert lobby.key(0, [3], "pagea001") and lobby.move[0] == [3]
    clock.t += play.KEEP + 0.1  # page a went quiet: its bomber is free again
    assert lobby.key(0, [play.BOMB], "pageb002") and lobby.bomb[0]


def test_only_max_viewers_pages_watch_at_once(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(play.time, "monotonic", clock)
    monkeypatch.setattr(play, "MAX_VIEWERS", 2)
    lobby = play.Lobby(FakeGame)
    assert lobby.watch("viewer01") and lobby.watch("viewer02")
    assert not lobby.watch("viewer03")
    assert lobby.watch("viewer01")  # a page that watches keeps its place
    clock.t += play.VIEWER_S + 0.1
    assert lobby.watch("viewer03")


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


def test_pages_hear_that_the_game_is_over_even_if_a_frame_comes_late(monkeypatch):
    timers = []  # each frame's (function, args), run by hand in the order a slow thread could
    timer = lambda s, f, a: SimpleNamespace(start=lambda: timers.append((f, a)))  # noqa: E731
    monkeypatch.setattr(play.threading, "Timer", timer)
    lobby = play.Lobby(FakeGame)
    lobby.game.ends_at = 2
    lobby._tick()  # step 0
    lobby._tick()  # step 1: the game is over
    for f, a in [timers[0], timers[2], timers[3], timers[1]]:  # step 0's frame 1 comes last
        f(*a)
    assert lobby.done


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


def png_width(png: bytes) -> int:
    return int.from_bytes(png[16:20], "big")  # the IHDR width


def test_the_server_takes_keys_and_shows_the_true_game_beside_the_model_on_t(monkeypatch):
    monkeypatch.setattr(play.time, "monotonic", Clock())  # no repeat frame within WAIT
    lobby = play.Lobby(FakeGame)
    first = lobby.game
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
        frames = np.zeros((2, 4, 160, 144, 3), np.uint8)
        lobby._show(lobby.game, 0, 0, frames, frames, None, False)
        assert post("/key", "pagea001,1,4") == 200
        assert post("/key", "pageb002,1,2") == 409  # page a holds bomber 1
        assert post("/key", "PAGE-A,1,2") == 400  # not a page id
        assert post("/key", "pagea001,5,1") == 400
        frame = base + "/frame?seat=0&after=-1&id=pagea001"
        with urllib.request.urlopen(frame) as r:
            assert r.status == 200 and r.headers["X-People"] == "1"
            model_only = png_width(r.read())
        with urllib.request.urlopen(base + "/frame?seat=0&after=-1&truth=1&id=pagec003") as r:
            assert png_width(r.read()) == 2 * model_only + play.GAP  # the true game on the right
        with urllib.request.urlopen(frame) as r:  # no new frame in WAIT s: no image, but the state
            assert r.status == 204 and r.headers["X-Done"] == "0" and not r.read()
        try:
            urllib.request.urlopen(base + "/board?id=pagea001")
            raise AssertionError("/board must say 503 while the game has no whole arena")
        except urllib.error.HTTPError as e:
            assert e.code == 503
        assert post("/reset", "") == 200 and lobby.game is not first
    finally:
        server.shutdown()
