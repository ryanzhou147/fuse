<div align="center">

<img src="docs/banner.png" alt="FUSE spelled in brick tiles of the game, with four bombers, a bomb and an explosion" width="100%">

31.5M-parameter multiplayer world model of Bomberman

<img src="docs/demo.gif" alt="The 4 player views of one game, drawn by the model" width="72%">

</div>

## Architecture

<p align="center"><img src="docs/fuse-system.png" alt="The model: inputs, 8 space-time blocks, conditioning, training and play" width="80%"></p>

## Play

```bash
uv sync
curl -LO https://github.com/ryanzhou147/fuse/releases/download/v1.0/fuse-31.5m.pt
uv run python tools/play.py fuse-31.5m.pt --compile
```

Open `http://127.0.0.1:8767` and press 1 to 4 to play a bomber. Needs uv, Rust and a CUDA GPU.

## Train

```bash
uv run python -m bomberwm.data.collect --out data/games --hours 1000
uv run python -m bomberwm.wm.train --data data/games --batch 32 --lr 3e-4 --warmup 1000 \
    --steps 50000 --out runs/base
uv run python -m bomberwm.wm.train --data data/games --ramp --memory 48 --batch 8 --lr 1e-4 \
    --warmup 500 --steps 6000 --init runs/base/wm.pt --out runs/fuse
```

Run `wandb login` first, or set `WANDB_MODE=offline`.
