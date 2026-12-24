# Python environments
Configs: `~/env-consolidation`.
- barn-rl runs on `IsaacLab/.venv`. After `make sync`, run `uv pip install --python IsaacLab/.venv/bin/python -r ~/env-consolidation/isaac/barn-extras.txt`.
- `.venv-vla` is the shared `ml` env (also used by LEAP and the docs). Update it with `UV_PROJECT_ENVIRONMENT=$PWD/.venv-vla uv sync --project ~/env-consolidation/ml --extra vla --locked`, not `make vla-sync` or `make docs-install`.
