# ============================================================================
# Python 高级特性与类型提示
# ============================================================================
from __future__ import annotations
import torch
from typing import TYPE_CHECKING

from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

# ============================================================================
# 函数：步态相位计算 (Gait Phase)
# ============================================================================
def gait_phase(env: ManagerBasedRLEnv, period: float) -> torch.Tensor:
    """
    计算机器人的步态相位。
    参数:
        env: 当前的强化学习环境实例
        period: 一个完整步态周期的时长（单位：秒）。比如 0.8 表示走完一步需要 0.8 秒。
    返回:
        torch.Tensor: 形状为 (并行环境数量, 2) 的张量，包含每个环境的 [sin(相位), cos(相位)]
    """
    
    # ------------------------------------------------------------------------
    # 1. 容错处理：确保环境中有记录存活步数的缓冲区
    # ------------------------------------------------------------------------
    # 【Python 语法】：hasattr() 用于检查对象是否包含某个属性。
    # env.episode_length_buf 是一个张量，记录了每个并行环境当前已经跑了多少步。
    # 这里是一个防御性编程：如果环境里没有这个属性，就手动初始化一个全 0 的张量。
    if not hasattr(env, "episode_length_buf"):
        env.episode_length_buf = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)

    # ------------------------------------------------------------------------
    # 2. 计算全局相位 (Global Phase) -> 将时间映射到 [0, 1) 的区间
    # ------------------------------------------------------------------------
    # env.episode_length_buf (跑了多少步) * env.step_dt (每步的秒数) = 当前环境存活的总时长(秒)
    # 【数学逻辑】：总时长 % period 得到的是“在当前步态周期内度过的时间”。
    # 然后再除以 period，将其归一化（Normalize）到 [0, 1) 的小数区间。
    # 例如：周期是 0.8s，当前运行了 1.2s。
    # 1.2 % 0.8 = 0.4s (走到了第二个周期的中间)
    # 0.4 / 0.8 = 0.5 (全局相位是 0.5)
    global_phase = (env.episode_length_buf * env.step_dt) % period / period

    # ------------------------------------------------------------------------
    # 3. 构造 Sine 和 Cosine 相位张量
    # ------------------------------------------------------------------------
    # 【PyTorch 语法】：初始化一个全 0 张量，行数是环境数，列数是 2 (准备放 sin 和 cos)。
    # device=env.device 再次确保数据在 GPU 上。
    phase = torch.zeros(env.num_envs, 2, device=env.device)
    
    # 【PyTorch 语法】：phase[:, 0] 表示选中所有行 (所有环境) 的第 0 列。
    # 将 [0, 1) 的全局相位乘以 2π，映射到 [0, 2π) 的弧度制。
    # 然后分别计算正弦(sin)和余弦(cos)。
    phase[:, 0] = torch.sin(global_phase * torch.pi * 2.0)
    phase[:, 1] = torch.cos(global_phase * torch.pi * 2.0)
    
    # ------------------------------------------------------------------------
    # 4. 返回时钟信号
    # ------------------------------------------------------------------------
    # 返回这个包含 sin 和 cos 的张量，它将被拼接在神经网络的输入观测中。
    return phase


# ============================================================================
# 函数：足端法向接触力 (Contact Force Z)
# ============================================================================
def foot_contact_force_z(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """返回指定足端 body 的法向接触力 z 分量，shape [N, 1].

    sensor_cfg.body_ids 由 ObsTerm 实例化时自动解析（SceneEntityCfg 传 body_names 即可）。
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    # net_forces_w: [N_envs, N_bodies, 3]，取 z 分量后对选中 body 求和
    forces_z = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2]
    return forces_z.sum(dim=-1, keepdim=True)


# ============================================================================
# 函数：当前 body 静摩擦系数（Critic 特权观测）
# ============================================================================
def body_static_friction(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """从 PhysX 读取当前 body 的静摩擦系数，shape [N, 1].

    这是 Critic 专属的特权观测，Actor 不可见。
    get_material_properties() 返回 [N_envs, N_bodies, 3]：(static_friction, dynamic_friction, restitution)。
    """
    robot = env.scene[asset_cfg.name]
    # get_material_properties() 返回 shape [N_envs, N_bodies, 3]
    props = robot.root_physx_view.get_material_properties()
    static_friction = props[:, asset_cfg.body_ids, 0]
    return static_friction.mean(dim=-1, keepdim=True)
