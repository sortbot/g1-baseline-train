# G1 V9-LD-StandBase baseline · IsaacLab training task + artifacts

> **V10 active baseline follow-up (2026-06-09):** The active unified dual-chain
> baseline is `v10-standbase-2026-06-09`; `v9-ld-standbase-2026-06-05` is the rollback
> baseline. V10 artifacts live under `baseline_artifacts/v10_standbase/`:
> `model_49999.pt` sha256 `b5df3729...` and `exported/policy.onnx` sha256 `a1ff3b24...`.
> C++ `g1_ctrl` now runs that V10 ONNX policy and is unified with the Python V10 chain;
> the later statement that C++ does not match this baseline applies only to V9 rollback.
> This documentation update was committed after the freeze; the published V10 tag
> remains immutable. Other V9-specific statements below apply only to rollback.

This repo is the **training-side** part of a 3-repo G1 baseline pinned at tag
`v9-ld-standbase-2026-06-05`. It hosts the V9-LD env config, the V9 PPO runner config,
the task registration, and (under `baseline_artifacts/`) the frozen training output
that produced the deployment policy.

## Companion repos (all pinned at the same tag)

| Repo | Role | URL |
|---|---|---|
| g1-baseline-mujoco | MuJoCo sim2sim runtime | git@github.com:sortbot/g1-baseline-mujoco.git |
| g1-baseline-deploy-python | Python deploy + V9 policy.pt | git@github.com:sortbot/g1-baseline-deploy-python.git |
| g1-baseline-train | IsaacLab training task + artifacts (this repo) | git@github.com:sortbot/g1-baseline-train.git |

## What's V9-baseline-critical in this repo

| Path | Why it matters |
|---|---|
| `source/.../29dof/velocity_env_cfg_v9_ld.py` | V9 env cfg — **inherits V8 `RobotEnvCfg` and only overrides events + commands** (StandBase: rel_standing 0.25, mass (-1,3), push 12-18s ±0.4, reset ±0.04/±0.2 rad). Authoritative version from bjb1 training run, sha256 `baa1e0c9...`. |
| `source/.../agents/rsl_rl_ppo_v9_ld_cfg.py` | V9 PPO cfg — extends `BasePPORunnerCfg` with `experiment_name="unitree_g1_29dof_velocity_v9_ld_standbase"`, `seed=42`. Sha256 `5c6cf7ac...`. |
| `source/.../29dof/__init__.py` | Has `gym.register(id="Unitree-G1-29dof-Velocity-V9-LD", ...)` at the end. |
| `source/.../29dof/velocity_env_cfg.py` | V8 base that V9 inherits. **MUST stay at the same content as when V9 trained** or retraining diverges. |
| `source/.../agents/rsl_rl_ppo_cfg.py` | Base PPO runner. V9 inherits. |
| `source/.../mdp/{observations,rewards,curriculums}.py` | MDP terms used by V9. Locked at training-time state. |
| `baseline_artifacts/v9_ld_standbase/model_49999.pt` | Final PPO checkpoint (fine-tune starting point). |
| `baseline_artifacts/v9_ld_standbase/exported/policy.pt` | TorchScript actor for deploy — identical to `g1-baseline-deploy-python/policy/g1/policy.pt`. |
| `baseline_artifacts/v9_ld_standbase/exported/policy.onnx` | ONNX equivalent. |
| `baseline_artifacts/v9_ld_standbase/params/` | RSL-RL auto-saved env/agent/deploy yaml snapshots from the training run. |

See `baseline_artifacts/v9_ld_standbase/README.md` for full training metrics and re-train / fine-tune / re-export commands.

## Training environment

| Item | Value |
|---|---|
| Hardware | RTX 4090 D 49 GB (bjb1) — also runs on 24 GB (westc) with `--num_envs 2048` |
| Conda env | `/root/autodl-tmp/envs/isaaclab` (or local `env_isaaclab`) |
| IsaacLab | `git@github.com:sortbot/my_isaac.git` (or upstream `isaac-sim/IsaacLab`) — see `params/env.yaml` for the runtime config that was actually used |
| Training time | ~28 hours wall for 50000 PPO iter at `--num_envs 4096` on RTX 4090 D |

## Out of scope for this baseline

- **C++ g1_ctrl deploy chain** (`deploy/` subdirectory in this repo). It uses a 480D
  (5-frame history) ONNX policy that **does NOT match this V9 baseline**. Local
  modifications to `deploy/` files are preserved on the `main` branch but excluded
  from this `g1-baseline-v9-ld` branch.
- **ContactRel / E0 / E0prime / E1dyn / E3 / E4 experimental task variants** — those
  are separate work lines that remain on `main`.

## Verified

2026-06-05: G1 stands + walks in MuJoCo sim2sim under `baseline_artifacts/.../exported/policy.pt`
via the `g1-baseline-deploy-python` chain. User confirmed.

## Critical rules

1. **`velocity_env_cfg_v9_ld.py` is the bjb1 authoritative 85-line inheritance version.**
   An earlier 378-line fully-spec'd local design exists as
   `velocity_env_cfg_v9_ld.py.LOCAL_FULLSPEC_DESIGN_20260604` — that one was never trained
   and is kept only as design documentation. Do NOT swap it back in.
2. Do not modify `velocity_env_cfg.py` / `rsl_rl_ppo_cfg.py` / `mdp/*.py` without
   bumping the baseline tag, since V9 inherits all of them.
3. `baseline_artifacts/` is **read-only**. New runs go to `logs/`, not here.
