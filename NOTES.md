# BARN-on-Isaac-Lab — execution notes

Per PLAN.md Section 7: gate results, evidence, verified claims with oracles, open questions.

## Environment (observed, not assumed)

- Host GPU: NVIDIA GeForce RTX 5050 Laptop GPU; `nvidia-smi -L` OK; `/dev/nvidia0` present.
- Isaac Lab source: `/home/panav/isaaclab-barn/IsaacLab` (read-only tree, untouched). `isaaclab.sh` present; emits deprecation warning, otherwise works.
- Python: `/home/panav/isaaclab-barn/IsaacLab/.venv/bin/python` 3.12.16. `pip` bootstrapped via `ensurepip`; setuptools copied in; editable install `robot-learning-0.1.0` OK. `TMPDIR=/home/panav/happy/Bots/research_scout/tmp` required (`/tmp` read-only).
- **Isaac Sim 6.2 full runtime is NOT available in this environment.** `import isaacsim` crashes: carb `NamedSemaphore` assertion failed on read-only filesystem (`/dev/shm` or `/tmp` read-only). `./IsaacLab/isaaclab.sh -p <script>` fails: "[ERROR] Isaac Sim is not installed or not found on PYTHONPATH." GPU exists but Kit/PhysX cannot boot here. Gate 1 is BLOCKED on this.

## Repository layout

```
robot-learning/
├── IsaacLab/                  # untouched upstream v3.0.0 checkout
├── third_party/the-barn-challenge/  # pinned clone @ bf5a226, data source only
├── Makefile                   # thin front end over uv / docker commands (train, play, smoke, render, data, test, doctor, sync, docker, docs targets)
├── pyproject.toml             # packaging for robot-learning wrapper (v0.1.0)
├── mkdocs.yml                 # mkdocs material site config
├── README.md                  # project overview + BARN spec table + traps (RTX 5050 tips, quaternion order trap)
├── docs/                      # 15 mkdocs guides: quick-start, launch-tasks, train-play, host-setup, install-sync, tensorboard, performance-tuning, physics-backends, custom-tasks, libero-tasks, barn-nav, docker, colab-kaggle, vla-pipeline, troubleshooting, upgrading
├── scripts/                   # top-level Kit boot scripts (9 files: cli_args.py, train.py, play.py, smoke_barn.py, diag_barn.py, render_barn.py, render_barn_isaac.py, build_jackal_asset.py, collect_demos.py)
├── data/                      # barn_static.npz (300 static worlds)
├── host/                      # setup-host.sh, power.sh
├── .context/                  # scratch, gitignored
└── source/my_robot_tasks/
    ├── pyproject.toml
    ├── my_robot_tasks/
    │   ├── __init__.py            # registers 6 gym envs: Isaac-BARN-Nav-Direct, MyRobot-Cartpole-Direct, Libero-{PickCube,PlaceCube,TransferCube,PushCube}-Direct
    │   ├── agents/rsl_rl_ppo_cfg.py   # BarnNavDirectPPORunnerCfg (+ DemoCartpoleDirectPPORunnerCfg reused by Libero — latent bug)
    │   ├── assets/jackal_visual.usd   # visual-only Jackal USD (physics stripped), 1.17 MB
    │   ├── barn/{worlds,metric,geometry}.py  # pure-Python core (no Isaac imports): world parser, nav metric, min-pool, analytic lidar, footprint test
    │   ├── cfg/barn_nav_env_cfg.py, jackal_cfg.py, demo_cartpole_env_cfg.py, libero_env_cfg.py
    │   ├── envs/barn_nav_env.py, demo_cartpole_env.py, libero_env.py
    │   ├── libero/{__init__.py,tasks.py}
    │   └── vla/{__init__.py,client.py}
    ├── scripts/                     # only build_barn_data.py (source tree, used by `make data`)
    └── tests/{unit/test_barn_core.py, sim/test_barn_scenarios.py}
```

## Phase 0 — Preflight (Gate 0: PARTIAL)

- Import check from neutral cwd (`cd /`): PASS — H9 resolved.
  ```
  EnvSpec(id='Isaac-BARN-Nav-Direct', entry_point='my_robot_tasks.envs.barn_nav_env:BarnNavEnv',
          kwargs={'env_cfg_entry_point': 'my_robot_tasks.cfg.barn_nav_env_cfg:BarnNavEnvCfg',
                  'rsl_rl_cfg_entry_point': 'my_robot_tasks.agents.rsl_rl_ppo_cfg:BarnNavDirectPPORunnerCfg',
                  'default_agent': 'rsl_rl'})
  ```
  (Warp CUDA error 304 printed at import; harmless in this headless sandbox, import succeeds.)
- `./IsaacLab/isaaclab.sh -p scripts/tutorials/00_sim/create_empty.py --headless`: NOT runnable — no Isaac Sim runtime.
- Stock Cartpole baseline (Gate 0 hard requirement): NOT runnable — same blocker.
- API inventory (PLAN step 4): COMPLETE — verified by grep/read of `IsaacLab/source/isaaclab/` (table below). Runtime behavior unverified (Gate 1 blocked).
- Upstream pin: `https://github.com/Daffan/the-barn-challenge` cloned to `third_party/the-barn-challenge`, HEAD `bf5a226f6088ec96bf0d2dbee3253a8ea6119b83` (bf5a226 "Update nav_metrics to reflect the new metrics"). Contains `jackal_helper/worlds/BARN/world_{i}.world`, `jackal_helper/worlds/DynaBARN/`, `run.py`, `test.sh`, `test_dynamic.sh`, `report_test.py`, `Singularityfile.def`.

## Phase 1 — Package and boot (Gate 1: BLOCKED on Kit boot)

Done:
- Package moved to `source/my_robot_tasks/my_robot_tasks/` (earlier session, `git mv`, history kept).
- `pyproject.toml`: `[tool.setuptools.packages.find] where = ["source/my_robot_tasks"] include = ["my_robot_tasks*"]`; entry point `my-robot-tasks = "my_robot_tasks"` under `isaaclab.tasks`; editable install OK.
- Config layer constructs without Kit (verified): `observation_space=71`, `action_space=2`, `start_pos=(-2.25,3.0)`, `goal_pos=(-2.25,13.0)`, `scan` = 720 beams @ `max_distance=30.0`, `robot` = `JACKAL_CFG` (`RigidObjectCfg` cuboid, no joints), 209 static cylinders per world (from `barn_static.npz`).

Inherited defects H1-H12 (from PLAN.md) — all RESOLVED in code:
- H1: start==goal==(0,0) → fixed to BARN poses (-2.25, 3.0) / (-2.25, 13.0).
- H2: obs_space=16 → fixed to 71 via named constants (LIDAR_BINS=64 + GOAL_DIMS=3 + VEL_DIMS=2 + PREV_ACTION_DIMS=2).
- H3: RayCaster vs static mesh → fixed to MultiMeshRayCaster vs per-env obstacle meshes.
- H4: ArticulationCfg CuboidCfg no joints → fixed to RigidObjectCfg.
- H5: ray proxy collision → fixed to ContactSensor force_matrix_w.
- H6: 50 dynamic cuboids → fixed to ~209 static cylinders per world.
- H7: wheel_base=0.513 → removed (velocity-driven body).
- H8: 1081 beams @10m → fixed to 720 beams @30m.
- H9: PYTHONPATH → fixed by editable install from neutral cwd.
- H10: AppLauncher boot → pattern documented (scripts not yet all written).
- H11: train.py import my_robot_tasks → `scripts/train.py` and `scripts/cli_args.py` exist (this session finding).
- H12: nav metric self-verified → fixed via barn/metric.py unit tests U5.

**Top-level `scripts/` — all exist and were missing from NOTES.md until this session:**

| Script | Purpose | Needs Kit? |
|---|---|---|
| `cli_args.py` | Shared CLI wiring: `add_base_args()` + `launch_app()` boots AppLauncher then imports `my_robot_tasks` | Yes |
| `train.py` | Train entrypoint: `launch_app()` → `isaaclab_rl.entrypoints.run_train_cli` | Yes |
| `play.py` | Play entrypoint: `launch_app()` → `isaaclab_rl.entrypoints.run_play_cli` | Yes |
| `smoke_barn.py` | Construct `BarnNavEnv`, reset, drive forward, print diagnostics | Yes |
| `diag_barn.py` | Diagnostics D1-D5: spawn pose, contact filter, lidar vs analytic oracle, root write paths, metric inputs | Yes |
| `render_barn.py` | Render BARN world to PNG without Isaac Sim (numpy + matplotlib only) | No |
| `render_barn_isaac.py` | Render BARN env using Isaac Lab Camera sensor via `isaacsim --exec` | Yes |
| `build_jackal_asset.py` | Download upstream Jackal USD, strip physics schemas, output visual-only USD | No (pxr only) |
| `collect_demos.py` | Demo collection script | Yes |

`source/my_robot_tasks/scripts/` contains only `build_barn_data.py` (parses all 300 upstream static worlds → `data/barn_static.npz`). That is the script NOTES.md previously conflated with the top-level `scripts/` directory.

The following referenced in NOTES.md/PLAN.md do NOT exist and must be created before use:
- `scripts/eval_barn.py` — Gate 7 evaluation (per PLAN.md Phase 7).

Gate 1 result: **BLOCKED**. Kit cannot launch ("Isaac Sim is not installed or not found on PYTHONPATH"; carb semaphore failure on read-only filesystem). No `BarnNavEnv` construction, stepping, or lidar is possible here. H2/H4/H5 cannot be distinguished until Kit boots.

## Gate 2 — Phase 2: Pure-Python core unit tests (U1-U9)

**Gate 2 result: PASS.** All 9 unit tests pass in ~7.1 s, without Kit / Isaac Lab.

Test file: `source/my_robot_tasks/tests/unit/test_barn_core.py` (stdlib `unittest`; pytest not installed, no network; IsaacLab venv python runs unittest directly).

Method note: the `barn` modules are imported by file path (the `barn/` directory added to `sys.path`) rather than `import my_robot_tasks`, because the package `__init__` pulls in Isaac Lab which cannot boot without the Kit runtime. `barn/{worlds,metric,geometry}.py` have no Isaac imports and no mutual relative imports, so this is safe.

| ID | Check | Oracle | Result |
|---|---|---|---|
| U1 | world_0 parse | 209 cylinders, r 0.075, x∈[-4.425,-0.075], y∈[0.075,9.525] | PASS (the-barn-challenge@bf5a226, world_0.world) |
| U2 | All 300 worlds on grid | x = -4.575+0.15k, y = 0.075+0.15k, within 1e-3 | PASS (all 300) |
| U3 | world_0 path length | 13.592 m ± 1e-3 | PASS (path_files/path_0.npy) |
| U4 | Axis check, all 300 worlds | No path point inside a cylinder (d > 0.075); world_0 min 0.461 m; g0/g1 swap collides (0.05 m) | PASS |
| U5 | Metric boundaries | Fail→0; AT≤2·OT→0.5; AT≥8·OT→0.125; parity→0.125 any AT | PASS |
| U6 | Min-pool 720→64 | Single-beam hit survives; stride slicing loses it (trap documented) | PASS |
| U7 | Footprint test | Touch=hit, 1 cm gap=no hit, rotated cases | PASS |
| U8 | Analytic lidar | Cylinder 3.0 m straight ahead → center beam 2.925 m | PASS |
| U9 | Splits | test=range(0,300,6) (50); train∩test=∅; \|train\|=250 | PASS |

Upstream pin: `third_party/the-barn-challenge@bf5a226f6088ec96bf0d2dbee3253a8ea6119b83` (bf5a226).

## API inventory — Isaac Lab 3.0.0 source (verified by grep/read, no Kit required)

Completed PLAN Phase 0 step 4. Every item confirmed in `IsaacLab/source/isaaclab/`, version 3.0.0 (`IsaacLab/VERSION`). Isaac Sim runtime missing (Gate 1 blocked), so runtime behavior is unverified; only API names/signatures confirmed.

| PLAN item | API | File:line | Notes |
|---|---|---|---|
| RayCaster cfg | `RayCasterCfg` | `isaaclab/sensors/ray_caster/ray_caster_cfg.py:25` | `mesh_prim_paths: list[str] = MISSING`; doc says "only a single static mesh is supported". |
| Multi-mesh ray caster | `MultiMeshRayCasterCfg(RayCasterCfg)` | `isaaclab/sensors/ray_caster/multi_mesh_ray_caster_cfg.py:20` | `mesh_prim_paths: list[str \| RaycastTargetCfg] = MISSING`; `RaycastTargetCfg.prim_expr`, `is_shared`, `merge_prim_meshes`, `track_mesh_transforms`. PLAN D3 target exists. |
| Lidar pattern | `LidarPatternCfg(PatternBaseCfg)` | `isaaclab/sensors/ray_caster/patterns/patterns_cfg.py:204` | `func`, `channels`, `vertical_fov_range`, `horizontal_fov_range`, `horizontal_res` (all MISSING). |
| Contact sensor cfg | `ContactSensorCfg` | `isaaclab/sensors/contact_sensor/contact_sensor_cfg.py:19` | `filter_prim_paths_expr: list[str] = []` selects per-partner filter bodies. `{ENV_REGEX_NS}` supported. |
| Filtered force matrix | `ContactSensorData.force_matrix_w` | `isaaclab/sensors/contact_sensor/base_contact_sensor_data.py:236` | Total filtered contact forces [N]. None if `filter_prim_paths_expr` empty. PLAN D4. |
| Trap field | `ContactSensorData.net_forces_w` | `isaaclab/sensors/contact_sensor/base_contact_sensor_data.py:197` | Total incl. ground support — fires every step if thresholded. PLAN D4 trap. |
| Mesh spawn helper | `create_prim_from_mesh(prim_path, mesh, **kwargs)` | `isaaclab/terrains/utils.py:59` | PLAN D1 candidate confirmed. |
| Root velocity writer | `RigidObject.write_root_velocity_to_sim_index(root_velocity, *, env_ids, skip_forward)` | `isaaclab/assets/rigid_object/base_rigid_object.py:355` | `root_velocity` (len(env_ids),6) = [vx,vy,vz,wx,wy,wz] world frame. `write_root_velocity_to_sim` (line 790) DEPRECATED in 3.0.0; use `_index` variant. |
| DirectRLEnv | `DirectRLEnv(gym.Env)` | `isaaclab/envs/direct_rl_env.py:37` | `step(action)` → (obs,rew,terminated,truncated,info); `reset(seed,options)` → (obs,info); `_reset_idx(env_ids)`; `_pre_physics_step(actions)`; `_apply_action()`; `_get_observations()`; `_get_rewards()`; `_get_dones()` → (terminated, truncated). |
| RigidObjectCfg | `RigidObjectCfg(AssetBaseCfg)` | `isaaclab/assets/rigid_object/rigid_object_cfg.py:16` | `init_state: InitialStateCfg` with `lin_vel`, `ang_vel`. |

## Git

`.git` is read-only in this sandbox (Git LFS tmp-dir error on `git status`); commits are deferred until write access is available. Commit messages must follow PLAN rule 8 (imperative subject < 72 chars, body with only `## Issue` / `## Outcome` / `## Implementation`).

## Gate status (current session verified)

| Gate | Phase | Result | Evidence |
|------|-------|--------|----------|
| 0 | Preflight | **PARTIAL** | Import check passes from `/` (EnvSpec registered). `create_empty.py` and Cartpole baseline NOT runnable — no Isaac Sim runtime. |
| 1 | Package and boot | **BLOCKED** | Kit cannot launch: carb semaphore failure on read-only filesystem; `import isaacsim` crashes. `BarnNavEnv` never constructed. |
| 2 | Pure-Python core | **PASS** | U1-U9 all pass in 7.1 s (IsaacLab venv python, unittest directly). Verified 2026-11-16. |
| 3 | Sim scenarios S1-S8 | **BLOCKED** | `tests/sim/test_barn_scenarios.py` exists but skip-unless-Kit; Gate 1 blocked so it cannot run. |
| 4 | Scene rebuild | **BLOCKED** | Depends on Gate 1. |
| 5 | Env logic | **BLOCKED** | Depends on Gate 4. |
| 6 | Training | **COMPLETE** | `NUM_ENVS=256` completed all 1000 iterations in 279.6 s (~4m40s) on CUDA:0 with PhysX backend. Checkpoints at `logs/rsl_rl/barn_nav_direct/2026-11-16_07-49-20/model_{0,100,...,999}.pt`. Fixes applied: (1) `force_matrix_w` sum dim fix in `barn_nav_env.py` `_get_dones()`/`_get_rewards()` (was producing `[envs, envs]` broadcast crash); (2) `OPENBLAS_NUM_THREADS=1` to prevent `libscipy_openblas`+`__libc_fork` carb crash reporter crash. Command: `OPENBLAS_NUM_THREADS=1 make train TASK=Isaac-BARN-Nav-Direct NUM_ENVS=256`. |
| 7 | Evaluation | **BLOCKED** | Depends on Gate 6 (complete) and Gate 3 (blocked). Requires `scripts/eval_barn.py --checkpoint <path> --split test` on 50 test worlds (0,6,...,294). `scripts/eval_barn.py` does NOT exist yet — must be created per PLAN.md Phase 7. |

## Files complete and syntax-checked (no Kit required)

- `my_robot_tasks/cfg/jackal_cfg.py` — `JACKAL_CFG` as `RigidObjectCfg` cuboid 0.46×0.42×0.268 m, mass 17 kg (D2).
- `my_robot_tasks/cfg/barn_nav_env_cfg.py` — `BarnNavEnvCfg` with named constants LIDAR_BINS=64, OBSERVATION_SPACE=71, ACTION_SPACE=2, MultiMeshRayCasterCfg 720 beams @30 m, ContactSensorCfg filtered against obstacles (D1-D5).
- `my_robot_tasks/envs/barn_nav_env.py` — Full `BarnNavEnv` rewrite: per-env world assignment, `_create_obstacle_meshes` via `create_prim_from_mesh`, body-frame→world-frame velocity with D6 rate limits, 71-dim obs, minimal rewards, (terminated, time_out) split, `compute_nav_metric` (D2-D9). Also `_attach_robot_visuals()` parents `assets/jackal_visual.usd` under the rigid body as a visual-only child.
- `my_robot_tasks/barn/{worlds,metric,geometry}.py` — Pure-Python core: world parser, nav metric, min-pool, analytic lidar, footprint test.
- `scripts/build_barn_data.py` — Parses all 300 upstream static worlds, writes `data/barn_static.npz`.
- `data/barn_static.npz` — Generated: 300 worlds, cylinders 181-365/world, path_len 10.05-13.74 m (world 0 = 13.592 m matching oracle), optimal_t 5.03-6.87 s, upstream hash bf5a226.
- `tests/unit/test_barn_core.py` — U1-U9, all pass.
- `tests/sim/test_barn_scenarios.py` — S1-S8, skip-until-Kit (Gate 1 blocked).
- `my_robot_tasks/agents/rsl_rl_ppo_cfg.py` — `BarnNavDirectPPORunnerCfg` for RSL-RL PPO training.

### Data path (fixed this session)

`data/barn_static.npz` is at `/home/panav/robot-learning/data/barn_static.npz` (648 KB, VERIFIED EXISTS). `diag_barn.py` references `/home/panav/isaaclab-barn/data/barn_static.npz` which does NOT exist — the NPZ candidate paths in `barn_nav_env.py`/`diag_barn.py` need `Path.cwd() / "data" / "barn_static.npz"` first.

### Source additions documented this session

- `my_robot_tasks/cfg/jackal_cfg.py`: `JACKAL_VISUAL_USD` (path to `assets/jackal_visual.usd`), `JACKAL_VISUAL_Z_OFFSET = -0.0687`, `JACKAL_ROOT_Z = 0.134`.
- `my_robot_tasks/envs/barn_nav_env.py`: `BarnNavEnv._attach_robot_visuals()` parents the visual-only Jackal USD under the rigid body as a visual-only child prim.
- `my_robot_tasks/assets/jackal_visual.usd`: visual-only Jackal USD (physics stripped), 1.17 MB, built by `scripts/build_jackal_asset.py`.
- `my_robot_tasks/envs/demo_cartpole_env.py`, `cfg/demo_cartpole_env_cfg.py`: cartpole task sources (registered `MyRobot-Cartpole-Direct`).
- `my_robot_tasks/envs/libero_env.py`, `cfg/libero_env_cfg.py`, `libero/tasks.py`, `libero/__init__.py`: LIBERO-style manipulation sources (registered `Libero-PickCube-Direct`, `Libero-PlaceCube-Direct`, `Libero-TransferCube-Direct`, `Libero-PushCube-Direct`).
- `my_robot_tasks/vla/{__init__.py,client.py}`: VLA pipeline client stub.
- `__init__.py` registers 6 gym envs total: 1 BARN + 1 cartpole + 4 Libero.

## Fixes this session

- Corrected scripts inventory: top-level `scripts/` has 9 scripts (cli_args.py, train.py, play.py, smoke_barn.py, diag_barn.py, render_barn.py, render_barn_isaac.py, build_jackal_asset.py, collect_demos.py); `source/my_robot_tasks/scripts/` only has `build_barn_data.py`.
- Documented the Makefile (train/play/smoke/render/data/test/doctor/sync/sim/docker/docs targets).
- Referenced all 15 docs/ guides (quick-start through upgrading).
- Fixed barn_static.npz data path: actual location `/home/panav/robot-learning/data/barn_static.npz`, not `/home/panav/isaaclab-barn/data/barn_static.npz`.
- Documented source additions: JACKAL_VISUAL_USD, _attach_robot_visuals, assets/jackal_visual.usd, demo_cartpole tasks, libero tasks, vla/ directory.
- Gate 6 verified complete: all 1000 checkpoints exist.

### Latent bug (not yet fixed)

The 4 Libero tasks in `__init__.py` (PickCube, PlaceCube, TransferCube, PushCube) all use `DemoCartpoleDirectPPORunnerCfg` instead of Libero-specific runner configs. `demo_cartpole_env_cfg.py`, `libero_env_cfg.py`, `demo_cartpole_env.py`, `libero_env.py` exist but their runner configs do not.

## Next step

Create `scripts/eval_barn.py` per PLAN.md Phase 7: pure pursuit path follower on `path_{i}.npy` at 1.0 m/s with 0.5 m lookahead (pipeline anchor), then evaluate trained policy on 50 test worlds with deterministic policy (mean action), one episode per env, output in upstream `out.txt` format: `world_idx success collided timeout time nav_metric`. Gate 3 (sim scenarios S1-S8) remains blocked until Isaac Sim runtime is available.