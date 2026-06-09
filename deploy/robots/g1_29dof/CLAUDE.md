# G1 29DOF Sim2Sim 部署 - AI 交接文档

> 🧊 **2026-06-09 冻结**：V10-StandBase 已正式收编为双链路统一 baseline，tag `v10-standbase-2026-06-09`（三仓 sortbot/g1-baseline-*）。Python 活动 `policy.pt`=V10（`8a37a1…`，V9 备份 `…frozen_20260608.pt`=`6e1946…`）、C++ 活动 `policy.onnx`=V10（`a1ff3b…`，V8 备份 `610c27…`）。**两链路均能站/走/转**（原 "Python 不能转身" 已解决——是 per-term 展平修复前的旧状态；现 Python 能转，仅左右略不对称，属策略特性）。**停下小碎步**=已知限制（奖励整形副产物，上真机前从 `model_49999.pt` fine-tune：↑rel_standing_envs、↑stand_still、↓gait/feet_clearance）。V10 检查点已存 `baseline_artifacts/v10_standbase/model_49999.pt`（`b5df37…`）。

> ⚠️ **2026-06-08 更正（推翻本文档"V10 失败原因"与"V11 计划"）**：经核对 IsaacLab 源码 + V10 权威配置（本地+westc）+ 训练日志，**V10 训练成功**（末轮 time_out=99.85%、bad_orientation=0.15%、50k iter 完成），失败的是**部署接口**。两条旧结论均错：
> 1. **group-level `history_length=5` ≠ TIME-MAJOR**。`observation_manager.py:549-552` 把 group 级 history 下发到每个 term，每 term 各自展平自己的 `[H,dim]`（oldest-first）再拼接 → 结果就是 **per-term FEATURE-MAJOR** `[ang_vel×5,…]`，与 per-term 写法布局完全相同。
> 2. **不存在 scale 不匹配**。V10 `env.yaml`/`deploy.yaml` 均 `base_ang_vel/joint_vel_rel scale=1.0`；0.2/0.05 只存在于活动 C++ deploy.yaml（V8 参数）。
> 3. **`deploy.py` 的 `.T.reshape` 是错的**（下文"Python 链路"旧描述有误）：`.T.reshape` 产出**逐标量**交错，闭环会发散到 ~5.6；正确做法是**按 term 切片再拼接**（已在 `deploy.py` Step 8 修复）。
>
> **结论**：不必重训 V11（其布局与 V10 等价）。改为修部署、双链路 MuJoCo 验收 V10。详见 `/home/ax/my_projects/G1调试记录.md` §10.6 更新与 plan 文件。

> **给下一个 AI**: V10 双链路统一 baseline 已冻结（见上 🧊 banner，tag v10-standbase-2026-06-09）。两链路活动均为 V10、能站/走/转。yaw "残差" 经静态逐项核对证明两链路接口一致（非 bug），Python 现能转身；左右略不对称与停下小碎步均为策略特性、已记录、不阻塞冻结。下一步若需更稳静止站姿，从 model_49999.pt fine-tune 三个奖励旋钮。

## 快速上下文

| 项目 | Unitree G1 29DOF 人形机器人 RL 策略部署 |
|------|----------------------------------------|
| 目标 | Isaac Lab 训练的策略 → MuJoCo sim2sim → 实机部署 |
| 状态 | 🧊 **V10 双链路统一 baseline 已冻结**（2026-06-09，tag v10-standbase-2026-06-09），两链路活动均 V10、能站/走/转 |
| 当前工作 | （可选）碎步 fine-tune：从 model_49999.pt resume，调 rel_standing_envs / stand_still / gait 奖励 |

---

## 当前两条链路状态

| 链路 | 活动策略 | 格式 | 状态 |
|------|------|------|------|
| Python（LeggedDeploy） | 活动 V9（`6e1946...`）；V10 candidate 已验收 | 96D / V10 480D per-term | ✅ V10 能走、停下小碎步、原地转身弱（开放项）|
| C++（g1_ctrl + ONNX） | 已切 V10（`a1ff3b2...`，V8 `610c27...` 已备份） | 480D FEATURE-MAJOR | ✅ V10 能站能走能原地转、停下小碎步 |

> V10 candidate 文件：Python `policy_v10_candidate.pt` + `configs/g1_v10_candidate.yaml`；C++ `exported/policy_v10_candidate.onnx` + `params/deploy_v10_candidate.yaml`（活动备份 `deploy.yaml.v8_backup_20260608`）。

备份位置：
- `policy_v9_ld_standbase_frozen_20260608.pt` — V9 备份
- `policy_v8_frozen_20260608.onnx` — V8 备份（C++ 链路目录下）

---

## V11 训练计划

**目标**：一个 480D FEATURE-MAJOR 策略，Python 和 C++ 链路共用。

### 为什么 V10 "失败"（已更正：V10 训练成功，故障在部署端）

> 下面整段旧分析（group-level→TIME-MAJOR、scale 0.2/0.05 不匹配）**已被证伪**，仅保留作历史。真正原因见其后"实际根因"。

~~V10 用了 group-level `history_length=5`，IsaacLab 按整帧堆叠 → TIME-MAJOR；另外训练 scale 0.2/0.05 与 g1.yaml 的 1.0 不匹配 → 策略发散。~~ ← **错误**

**实际根因（2026-06-08 核实）**：

1. **group-level `history_length=5` 实际产出 per-term FEATURE-MAJOR**，与 V10 策略一致。
   证据：`observation_manager.py:549-552` 把 group history 下发到每 term；`compute_group` 对每 term 各自
   `circular_buffer.buffer.reshape(envs,-1)`（oldest-first）后 `torch.cat` 拼接 → `[ang_vel×5,…]`。
   group-level 与 per-term 写法**布局完全相同**。
2. **无 scale 不匹配**：V10 `env.yaml`/`deploy.yaml`（本地+westc）均 `base_ang_vel/joint_vel_rel scale=1.0`，
   与 g1.yaml 一致。0.2/0.05 只是活动 C++ deploy.yaml 的 V8 手调值，被误当成 V10 训练值。
3. **真正故障 = 部署接口**：
   - Python `deploy.py` 旧用整帧 `reshape`（TIME-MAJOR）展平 → 闭环 step8 发散 5.97（已修为 per-term）。
   - C++ 只换 ONNX 不换 deploy.yaml → 仍套用 V8 scale 0.2/0.05 + V8 PD → 必然失败（需配 V10 deploy.yaml）。

V10 训练日志末轮：time_out=99.85%、bad_orientation=0.15%、terrain 课程到 4.0、50k iter 完成 → 策略本身健康。

### V11 env cfg 改动（只需三处）

**1. per-term `history_length=5`**（每个 ObsTerm 上设，不用 group-level）：

```python
# PolicyCfg 内各 ObsTerm 加 history_length=5：
base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=1.0, history_length=5, noise=...)
projected_gravity = ObsTerm(func=mdp.projected_gravity, history_length=5, noise=...)
velocity_commands = ObsTerm(func=mdp.generated_commands, ..., history_length=5)
joint_pos_rel = ObsTerm(func=mdp.joint_pos_rel, history_length=5, noise=...)
joint_vel_rel = ObsTerm(func=mdp.joint_vel_rel, scale=1.0, history_length=5, noise=...)
last_action = ObsTerm(func=mdp.last_action, history_length=5)

def __post_init__(self):
    # history_length 保持默认(0)，由各 term 自己管理
    self.enable_corruption = True
    self.concatenate_terms = True
```

结果：`[ang_vel×5, gravity×5, cmd×5, jpos×5, jvel×5, act×5]` = FEATURE-MAJOR ✅

**2. scale 统一为 1.0**（与 g1.yaml 对齐）：
- `base_ang_vel scale=1.0`（原 0.2）
- `joint_vel_rel scale=1.0`（原 0.05）

**3. `ang_vel_z` 范围改为 `(-0.5, 0.5)`**（可选，V10 目标）

其余不动：地形课程、gait reward、DR 参数 — V9 同样有这些，没有问题。

### 验证 obs 格式是 FEATURE-MAJOR 的方法

```python
import onnxruntime as ort, numpy as np
sess = ort.InferenceSession("policy.onnx")
# 构造一个 ang_vel=[1,1,1] 全帧，其余为零
obs = np.zeros((1, 480), dtype=np.float32)
obs[0, 0:3] = 1.0   # FEATURE-MAJOR: obs[0:15] = ang_vel×5
obs[0, 3:6] = 1.0
obs[0, 6:9] = 1.0
obs[0, 9:12] = 1.0
obs[0, 12:15] = 1.0
out = sess.run(None, {"obs": obs})[0]
print("action:", out)  # 应当非零，接近 0
```

---

## 两条链路部署说明

### Python 链路（LeggedDeploy）

文件：`/home/ax/legged_deploy/LeggedLabDeploy/`

```yaml
# configs/g1.yaml
history_length: 5      # V11 时改为 5
num_obs: 96            # 每帧维度，不变
ang_vel_scale: 1.0     # 与训练 scale 一致
dof_vel_scale: 1.0
```

`deploy.py`（Step 8，约第 522 行）per-term FEATURE-MAJOR 代码（**已更正：`.T.reshape` 是错的，必须按 term 切片**）：
```python
if config.history_length > 1:
    h = self.current_obs_history  # (H, 96), oldest-first
    n = config.num_actions        # 29
    obs = np.concatenate([
        h[:, 0:3].reshape(-1), h[:, 3:6].reshape(-1), h[:, 6:9].reshape(-1),
        h[:, 9:9+n].reshape(-1), h[:, 9+n:9+2*n].reshape(-1), h[:, 9+2*n:9+3*n].reshape(-1),
    ]).reshape(1, -1).astype(np.float32)   # [ang_vel×H, gravity×H, cmd×H, jpos×H, jvel×H, act×H]
else:
    obs = self.current_obs_history.reshape(1, -1).astype(np.float32)
```

注：`current_obs_history` shape=(H, 96)，row 0=最旧。
- `reshape`（整帧 TIME-MAJOR）和 `.T.reshape`（逐标量）**都错**：离线复现中 `reshape` 在 step8 发散到 5.97（与历史记录一致）、`.T.reshape` 发散到 ~5.6。
- 仅 **按 term 切片再拼接** 等价于 IsaacLab 的 per-term 展平，离线 peak 仅 1.08，稳定。

### C++ 链路（g1_ctrl）

文件：`deploy/robots/g1_29dof/config/policy/velocity/v0/params/deploy.yaml`

C++ 链路在 `observation_manager.h` 中按 per-term 拼接 history，默认产生 FEATURE-MAJOR。`use_gym_history: true` 会改成 TIME-MAJOR（不要用）。

---

## 历史问题：动作爆炸（已解决）

**根因（2026-06-07 确认）**：`deploy.yaml` 中 `use_gym_history: true` 将 obs 格式改为 TIME-MAJOR，而策略（V8 ONNX）是 FEATURE-MAJOR 训练的。删除该字段（恢复默认 false = FEATURE-MAJOR）即修复。

同步恢复：
- Stabilize/SoftStart 相位已移除
- bad_orientation 阈值恢复 1.0
- 动作 clamp 已移除

---

## 关键文件

```
unitree_rl_lab/deploy/
├── include/
│   ├── FSM/State_RLBase.h              # 策略执行，kp/kd 设置
│   └── isaaclab/
│       ├── manager/
│       │   ├── observation_manager.h   # ⭐⭐ 观测计算，历史拼接（FEATURE-MAJOR）
│       │   └── manager_term_cfg.h
│       ├── envs/
│       │   └── manager_based_rl_env.h
│       └── algorithms/algorithms.h    # ONNX 推理
├── robots/g1_29dof/
│   ├── config/policy/velocity/v0/
│   │   ├── params/deploy.yaml         # ⭐ obs 配置（无 use_gym_history）
│   │   └── exported/policy.onnx       # 当前：V8 (SHA: 610c27...)
│   └── build/g1_ctrl

legged_deploy/LeggedLabDeploy/
├── configs/g1.yaml                    # ⭐ 部署配置（history_length: 1 当前）
├── deploy.py                          # T.reshape = FEATURE-MAJOR
└── policy/g1/
    ├── policy.pt                      # 当前：V9 (SHA: 6e1946...)
    └── policy_v9_ld_standbase_frozen_20260608.pt
```

---

## 编译命令

```bash
# g1_ctrl 控制器
cd /home/ax/my_projects/unitree_rl_lab/deploy/robots/g1_29dof/build && make -j4

# MuJoCo 仿真器
cd /home/ax/my_projects/unitree_mujoco/simulate/build && make -j4
```

## 运行命令

```bash
# 终端 1 - MuJoCo
cd /home/ax/my_projects/unitree_mujoco/simulate/build && ./unitree_mujoco

# 终端 2 - C++ 控制器
AUTO_START=1 /home/ax/my_projects/unitree_rl_lab/deploy/robots/g1_29dof/build/g1_ctrl --network lo

# 终端 2 - Python 控制器
cd /home/ax/legged_deploy/LeggedLabDeploy
/home/ax/miniconda3/envs/leggedlab_deploy/bin/python deploy.py --net lo --config_path configs/g1.yaml
```

---

## 索引映射

```
joint_ids_map[AI_index] = physical_id
[0]=0, [1]=6, [2]=12, [3]=1, [4]=7, [5]=13, ...
```

- **读观测**: `joint_pos[ai] = motor_state[joint_ids_map[ai]].q()`
- **写动作**: `motor_cmd[joint_ids_map[ai]].q() = action[ai]`

---

## 调试历史

| 日期 | 尝试 | 结果 |
|------|------|------|
| 2026-01-29 | 初始部署 | 动作爆炸 |
| 2026-01-29 | 修复 kp/kd 映射 | 无效 |
| 2026-01-29 | use_gym_history: true | 无效（obs_manager 也有 bug） |
| 2026-01-29 | 反转历史顺序 | 无效 |
| 2026-01-29 | 官方 v0 策略 | 同样爆炸 |
| 2026-06-06 | obs ordering 改为 TIME-MAJOR oldest-first | 部分改善 |
| 2026-06-07 | **删除 use_gym_history（恢复 FEATURE-MAJOR）** | **爆炸问题根治** |
| 2026-06-08 | V10 测试（部署端整帧 reshape）| 抖动严重 — 实为部署 obs 布局错（非策略坏）|
| 2026-06-08 | 旧分析：group-level→TIME-MAJOR + scale 不一致 | ❌ 已证伪（见上"实际根因"）|
| 2026-06-08 | 全部回滚到 V9/V8 | ✅ 两条链路恢复正常 |
| 2026-06-08 | 复核：V10 训练成功；部署端 per-term 修复 | ✅ 离线复现 whole-frame step8=5.97 / per-term peak1.08；候选已暂存待手动验收 |

---

## 参考

- [unitree_rl_lab GitHub](https://github.com/unitreerobotics/unitree_rl_lab)
- [Issue #82: deploy.yaml 不匹配](https://github.com/unitreerobotics/unitree_rl_lab/issues/82)
