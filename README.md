# robot-learning

Isaac Lab 3.0 + Isaac Sim 6.2 + MuJoCo-Warp (Newton) on an HP Omen laptop
(RTX 5050 Laptop 8 GB, Ryzen AI 7 350, 21 GB RAM, Ubuntu 26.04).

## Layout

```
robot-learning/
  IsaacLab/          upstream v3.0.0 git submodule, untouched
  lerobot/           huggingface/lerobot git submodule
  Makefile           thin front end over uv / docker commands
  pyproject.toml     packaging + isaaclab.tasks entry point
  mkdocs.yml         mkdocs-material docs site
  docs/              full documentation (15 guides)
  host/              setup-host.sh, power.sh
  my_robot_tasks/    external Isaac Lab tasks (entry point: my-robot-tasks)
  scripts/           barn data build, diagnostics, render, jackal asset
  data/              barn_static.npz
  logs/              checkpoints + TensorBoard (gitignored)
```

## Quick start

```bash
cd ~/robot-learning
make host           # once: 20 GB swap + Docker GPU runtime (sudo)
make sync           # once: kit-less Isaac Lab (~8 GB download / venv)
make doctor         # sanity check
make train          # Cartpole on MuJoCo-Warp (~1 min)
make play           # watch in the Newton viewer
```

LIBERO-style manipulation:

```bash
make train TASK=Libero-PickCube-Direct
make train TASK=Libero-PlaceCube-Direct
make train TASK=Libero-TransferCube-Direct
make train TASK=Libero-PushCube-Direct
```

BARN navigation:

```bash
make train TASK=Isaac-BARN-Nav-Direct NUM_ENVS=256
```

## Documentation

Full guides live in `docs/` (mkdocs-material site):

- `docs/quick-start.md` — condensed quick start
- `docs/launch-tasks.md` — all `make train`/`play` flags and task tables
- `docs/custom-tasks.md` — my_robot_tasks package and registered tasks
- `docs/barn-nav.md` — BARN Navigation Challenge design (D1-D9)
- `docs/physics-backends.md` — mjwarp / physx / ovphysx
- `docs/performance-tuning.md` — RTX 5050 8 GB VRAM tips
- `docs/troubleshooting.md` — traps and gotchas
- `docs/upgrading.md` — bumping Isaac Lab version

```bash
make docs-install   # create .venv-docs + install mkdocs-material
make docs           # serve at http://127.0.0.1:8000
make docs-build     # static site into site/
```

## Knobs (summary)

| Var | Default | Notes |
|-----|---------|-------|
| `TASK` | `Isaac-Cartpole-Direct` | task ID |
| `PHYSICS` | `mjwarp` | `mjwarp` \| `physx` \| `ovphysx` |
| `RL` | `rsl_rl` | `skrl`, `sb3`, `rl_games` need `EXTRAS=all` |
| `NUM_ENVS` | task default | lower if CUDA OOM; raise to saturate GPU |
| `ARGS` | empty | passed straight to `isaaclab train/play` |

Full list: `docs/launch-tasks.md`. Hydra overrides: `ARGS="agent.max_iterations=300"`.
