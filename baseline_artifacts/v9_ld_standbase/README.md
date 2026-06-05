# V9-LD-StandBase training artifacts

Frozen snapshot of the V9-LD-StandBase training run.

**Trained on:** autodl bjb1 (RTX 4090 D 49GB), `2026-06-04 15:55 CST` start, 50000 PPO iterations, ~28h wall time
**Task ID:** `Unitree-G1-29dof-Velocity-V9-LD`
**Verified:** 2026-06-05 MuJoCo sim2sim — G1 stands + walks under exported `policy.pt`

## Files

| Path | Size | SHA256 | Purpose |
|---|---:|---|---|
| `model_49999.pt` | ~5 MB | `f11475f8ef9d2e99119115b7f9e681447a8bc11b06971f23adc6f9d23e03464d` | Final PPO checkpoint (actor + critic + optimizer). Use for **fine-tune** starting point. |
| `exported/policy.pt` | 882 KB | `6e1946359f9fa3cba5d08de2cf9c8b693eec14fdd1262e1e933ad03927f62e2f` | TorchScript actor-only, **96D → 29D**. Drop into `g1-baseline-deploy-python/policy/g1/policy.pt` for direct deploy. |
| `exported/policy.onnx` | 871 KB | `9b8e760db106534b307408212bdcfbc30a7a87716c2fdfa58273f8d9c00ee6c5` | ONNX equivalent (also actor-only 96D → 29D). Useful for cross-framework inference. |
| `params/env.yaml` | ~10 KB | — | RSL-RL auto-saved runtime env config snapshot |
| `params/agent.yaml` | ~3 KB | — | PPO algorithm config snapshot |
| `params/deploy.yaml` | ~1 KB | — | Deploy-side hyperparameter snapshot |
| `params/velocity_env_cfg_v9_ld.py` | 2.9 KB | `baa1e0c9e694ed4559d19387cf0090bc47ac75d978fd571b7039f362e445e972` | Copy of training-time V9 env cfg (matches the one in `source/.../29dof/`) |

## Training metrics summary

| Metric | Start | 25% | 50% | 75% | Final |
|---|---:|---:|---:|---:|---:|
| Train/mean_reward | -0.65 | 52.43 | 54.79 | 55.39 | **56.19** |
| Train/mean_episode_length | 11.9 | 995.6 | 1000 | 1000 | **1000** |
| Episode_Reward/track_lin_vel_xy | 0.006 | 1.375 | 1.385 | 1.391 | **1.381** |
| Episode_Reward/track_ang_vel_z | 0.002 | 0.925 | 0.953 | 0.964 | **0.977** |
| Episode_Reward/termination_penalty | 0.000 | -0.001 | 0.000 | 0.000 | **0.000** |

Episode 100% 走满、追踪 reward 满分附近、无终止惩罚 → 训练侧 V9-LD-StandBase 完全合格。

## Re-train command (from scratch on 4090)

```bash
conda activate isaaclab   # (or /root/autodl-tmp/envs/isaaclab on autodl)
cd /path/to/g1-baseline-train
./isaaclab.sh -p scripts/rsl_rl/train.py \
  --task Unitree-G1-29dof-Velocity-V9-LD \
  --headless \
  --num_envs 4096    # 24GB VRAM: use --num_envs 2048
```

## Fine-tune from model_49999.pt

```bash
./isaaclab.sh -p scripts/rsl_rl/train.py \
  --task Unitree-G1-29dof-Velocity-V9-LD \
  --headless \
  --num_envs 4096 \
  --resume \
  --checkpoint baseline_artifacts/v9_ld_standbase/model_49999.pt
```

## Re-export TorchScript / ONNX

```bash
./isaaclab.sh -p scripts/rsl_rl/play.py \
  --task Unitree-G1-29dof-Velocity-V9-LD \
  --headless \
  --num_envs 32 \
  --checkpoint baseline_artifacts/v9_ld_standbase/model_49999.pt
# Outputs to logs/.../<run>/exported/policy.pt + .onnx
```

## Companion deploy

Deploy this policy via:
- **Python chain (validated)**: `git@github.com:sortbot/g1-baseline-deploy-python.git` @ `v9-ld-standbase-2026-06-05`
- **C++ chain**: NOT applicable here — the C++ `g1_ctrl` deploy uses a 480D (5-frame history) ONNX, which this V9 baseline does not target.
