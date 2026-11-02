import signal
import sys

import numpy as np
import pytest
import torch

import fuse_core
from bomberwm.data.clips import Clips
from bomberwm.data.frames import ViewRenderer
from bomberwm.env.views import QPX, GameConfig
from bomberwm.wm import train
from bomberwm.wm.model import WMConfig, load

SIZE = ["--dim", "48", "--depth", "1", "--heads", "4", "--batch", "1", "--clip", "3"]


def run_main(monkeypatch, out, *extra) -> SystemExit:
    # --data at an empty folder: a run that gets past the guard stops at once, with no games.npz.
    argv = ["train", "--out", str(out), "--data", str(out), *extra]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises((SystemExit, FileNotFoundError)) as stop:
        train.main()
    return stop.value


def games(tmp_path, seed=5):
    data = tmp_path / "games"
    data.mkdir()
    np.savez(data / "games.npz", **fuse_core.play(3, seed))  # game 0 is held out
    return data


def test_a_fresh_run_refuses_a_folder_with_a_checkpoint(tmp_path, monkeypatch):
    (tmp_path / "wandb").mkdir()
    assert run_main(monkeypatch, tmp_path).code == 2  # died before its first checkpoint
    (tmp_path / "wm.pt").write_bytes(b"old weights")
    assert run_main(monkeypatch, tmp_path).code == 2
    assert (tmp_path / "wm.pt").read_bytes() == b"old weights"
    assert not (tmp_path / "config.json").exists()


def test_resume_gets_past_the_guard(tmp_path, monkeypatch):
    (tmp_path / "wm.pt").write_bytes(b"old weights")
    assert isinstance(run_main(monkeypatch, tmp_path, "--resume"), FileNotFoundError)


def test_bad_values_are_refused(tmp_path, monkeypatch):
    assert run_main(monkeypatch, tmp_path, "--steps", "5", "--stop", "6").code == 2
    assert run_main(monkeypatch, tmp_path, "--init", "a.pt", "--resume").code == 2
    assert run_main(monkeypatch, tmp_path, "--memory", "-1").code == 2
    assert run_main(monkeypatch, tmp_path, "--val-every", "60").code == 2


def test_a_run_trains_on_the_fogged_arena_and_stops_at_stop(tmp_path, monkeypatch):
    out = tmp_path / "run"
    argv = ["train", "--data", str(games(tmp_path)), "--out", str(out), "--steps", "5",
            "--stop", "3", "--warmup", "1", "--ramp", *SIZE]  # fmt: skip
    monkeypatch.setattr(sys, "argv", argv)
    seen, loss = [], train.flow_loss

    def record(model, x, a, **k):
        seen.append((x.shape[2], float((k["weight"] == 0).float().mean()), k["ramp"]))
        assert (x[k["weight"] == 0] == -1).all()  # black, as canvas.fog_latent fogs a rollout
        return loss(model, x, a, **k)

    monkeypatch.setattr(train, "flow_loss", record)
    train.main()
    assert [n for n, _, _ in seen] == [289] * 3  # 17 x 17 arena cells, no HUD
    assert all(0 < fog < 1 and ramp for _, fog, ramp in seen)  # part of the arena is fog
    state = torch.load(out / "wm.pt", weights_only=True)
    assert state["step"] == 3 and state["wm_config"]["grid_h"] == 17  # --stop 3 of --steps 5
    assert state["sched"]["_last_lr"][0] == pytest.approx(3e-4 * 0.55)  # 0.1 if it spans 3


def test_the_loss_weight_is_1_on_the_shown_pixels_and_0_on_the_fog(tmp_path):
    from bomberwm.data.frames import in_view
    from bomberwm.wm.model import unpatchify_views

    np.savez(tmp_path / "games.npz", **fuse_core.play(3, 9))
    clips, draw, cfg = Clips(tmp_path, 6), ViewRenderer(GameConfig(), "cpu"), WMConfig()
    _, _, kw = train.CanvasBatcher(clips, draw, cfg, "cpu")(2, np.random.default_rng(3))
    fr, _ = clips.sample(2, np.random.default_rng(3))  # the same clips
    seen = in_view(torch.as_tensor(fr["pos"]).long() // QPX, 272).view(2, 12, 272, 272).float()
    got = unpatchify_views(kw["weight"], cfg)[:, :, :, 0, ..., 0].reshape(2, 12, 272, 272)
    assert torch.equal(got, seen) and 0 < seen.mean() < 1


def test_init_starts_a_memory_model_from_a_plain_checkpoint(tmp_path, monkeypatch):
    data = games(tmp_path)

    def run(out, *extra):
        argv = ["train", "--data", str(data), "--out", str(tmp_path / out), "--steps", "1",
                "--warmup", "1", *SIZE, *extra]  # fmt: skip
        monkeypatch.setattr(sys, "argv", argv)
        train.main()
        return torch.load(tmp_path / out / "wm.pt", weights_only=True)

    plain = run("plain")
    loaded = []
    monkeypatch.setattr(train.torch.optim.AdamW, "step", lambda self, *a, **k: loaded.append(1))
    mem = run("mem", "--init", str(tmp_path / "plain" / "wm.pt"), "--memory", "2")
    assert loaded and mem["wm_config"]["memory"] == 2 and mem["step"] == 1
    for k, v in plain["model"].items():  # no optimizer step ran: the weights are the init ones
        assert torch.equal(mem["model"][k], v), k
    with pytest.raises(SystemExit):
        run("wide", "--init", str(tmp_path / "plain" / "wm.pt"), "--dim", "64")


def test_a_resume_continues_with_the_same_batches_and_noise(tmp_path, monkeypatch):
    data = games(tmp_path)

    def run(out, *extra):
        argv = ["train", "--data", str(data), "--out", str(tmp_path / out), "--steps", "4",
                "--warmup", "1", *SIZE, "--action-drop", "0.5", *extra]  # fmt: skip
        monkeypatch.setattr(sys, "argv", argv)
        train.main()
        return torch.load(tmp_path / out / "wm.pt", weights_only=True)

    whole = run("whole")
    run("cut", "--stop", "2")
    cut = run("cut", "--resume")
    assert cut["step"] == whole["step"] == 4
    for k, v in whole["model"].items():
        assert torch.equal(cut["model"][k], v), k


def test_sigusr1_saves_the_step_and_freezes_the_run(tmp_path, monkeypatch):
    out = tmp_path / "run"
    argv = ["train", "--data", str(games(tmp_path)), "--out", str(out), "--steps", "3",
            "--warmup", "1", *SIZE]  # fmt: skip
    monkeypatch.setattr(sys, "argv", argv)
    loss, calls, frozen = train.flow_loss, [], []

    def first_step_asks(*a, **k):
        calls.append(1)
        if len(calls) == 1:
            signal.raise_signal(signal.SIGUSR1)
        return loss(*a, **k)

    def freeze(pid, sig):
        frozen.append((sig, torch.load(out / "wm.pt", weights_only=True)["step"]))

    monkeypatch.setattr(train, "flow_loss", first_step_asks)
    monkeypatch.setattr(train.os, "kill", freeze)
    train.main()
    assert frozen == [(signal.SIGSTOP, 1)]  # saved after step 1, then frozen, then went on
    assert signal.getsignal(signal.SIGUSR1) is signal.SIG_DFL
    assert torch.load(out / "wm.pt", weights_only=True)["step"] == 3


@pytest.mark.parametrize(("s", "h"), [(6, 4), (1, 1)])  # h: seed 0 draws 4, the game start caps it
def test_a_memory_batch_starts_with_the_last_sight_of_its_history(tmp_path, monkeypatch, s, h):
    from bomberwm.data.clips import replay_latents
    from bomberwm.data.frames import in_view
    from bomberwm.wm.canvas import last_seen
    from bomberwm.wm.model import NO_ACTION, patchify_views
    from bomberwm.wm.rollout import memory_latent

    np.savez(tmp_path / "games.npz", **fuse_core.play(3, 5))
    clips, w, m = Clips(tmp_path, 3), 3, 4
    cfg = WMConfig(memory=m)
    draw = ViewRenderer(GameConfig(), "cpu")
    monkeypatch.setattr(clips, "pick", lambda rng: (0, s))
    x, a, extra = train.CanvasBatcher(clips, draw, cfg, "cpu")(1, np.random.default_rng(0))
    assert h == min(s, int(np.random.default_rng(0).integers(0, m + 1)))  # its only draw
    fr, into = replay_latents(*clips.game(0), s - h, h + w)
    arena = draw.arena(fr)
    fogged = (arena * in_view(torch.as_tensor(fr["pos"]).long() // QPX, 272)[..., None])[None]
    mem = last_seen(fogged[:, : 2 * (h + 1)], 0)[:, -2:]  # the 2 frames of the window's first
    lat = lambda img: patchify_views(img.view(1, -1, 2, 1, 272, 272, 3).float() / 127.5 - 1, 16)  # noqa: E731
    assert x.shape[1] == w and torch.equal(x[:, :1], lat(mem))
    assert torch.equal(x[:, 1:], lat(fogged[:, 2 * (h + 1) :]))
    assert torch.equal(x[:, :1], memory_latent(lat(fogged[:, : 2 * (h + 1)]), cfg))  # = rollout
    assert (extra["weight"][:, 0] == 0).all() and extra["weight"][:, 1:].any()
    assert (a[:, 0] == NO_ACTION).all()
    assert torch.equal(a[:, 1:], torch.as_tensor(into[None, h + 1 :]))
    assert not torch.equal(x[:, :1], lat(fogged[:, 2 * h : 2 * (h + 1)]))  # the history shows more


def test_a_memory_run_trains_and_keeps_its_memory_in_the_config(tmp_path, monkeypatch):
    argv = ["train", "--data", str(games(tmp_path)), "--out", str(tmp_path / "mem"),
            "--steps", "1", "--warmup", "1", *SIZE, "--memory", "2"]  # fmt: skip
    monkeypatch.setattr(sys, "argv", argv)
    train.main()
    model, state = load(tmp_path / "mem" / "wm.pt", "cpu")  # as the play and eval tools load it
    assert model.cfg.memory == state["wm_config"]["memory"] == 2 and not model.training


def test_each_clip_of_a_memory_batch_gets_its_own_history(tmp_path, monkeypatch):
    from bomberwm.data.clips import replay_latents
    from bomberwm.data.frames import in_view
    from bomberwm.wm.model import patchify_views
    from bomberwm.wm.rollout import memory_latent

    np.savez(tmp_path / "games.npz", **fuse_core.play(3, 5))
    clips, w, m = Clips(tmp_path, 3), 3, 4
    cfg = WMConfig(memory=m)
    draw = ViewRenderer(GameConfig(), "cpu")
    starts = iter([(0, 6), (0, 1)])  # history counts 4 and 1 (the game start caps a draw of 3)
    monkeypatch.setattr(clips, "pick", lambda rng: next(starts))
    x, _, _ = train.CanvasBatcher(clips, draw, cfg, "cpu")(2, np.random.default_rng(0))
    draws = np.random.default_rng(0).integers(0, m + 1, 2)
    for row, (s, d) in enumerate(zip((6, 1), draws, strict=True)):
        h = min(s, int(d))
        fr, _ = replay_latents(*clips.game(0), s - h, h + w)
        img = draw.arena(fr) * in_view(torch.as_tensor(fr["pos"]).long() // QPX, 272)[..., None]
        lat = patchify_views(img.view(1, -1, 2, 1, 272, 272, 3).float() / 127.5 - 1, 16)
        assert torch.equal(x[row : row + 1, :1], memory_latent(lat[:, : h + 1], cfg)), row
        assert torch.equal(x[row : row + 1, 1:], lat[:, h + 1 :]), row
    assert [min(s, int(d)) for s, d in zip((6, 1), draws, strict=True)] == [4, 1]


def test_a_resume_with_other_model_flags_is_refused(tmp_path, monkeypatch):
    argv = ["train", "--data", str(games(tmp_path)), "--out", str(tmp_path / "r"), "--steps", "2",
            "--stop", "1", "--warmup", "1", *SIZE, "--memory", "2"]  # fmt: skip
    monkeypatch.setattr(sys, "argv", argv)
    train.main()
    monkeypatch.setattr(sys, "argv", [*argv[:-2], "--resume"])
    with pytest.raises(SystemExit):  # the weights would load, and the run would lose its memory
        train.main()
    assert '"memory": "2"' in (tmp_path / "r" / "config.json").read_text()
