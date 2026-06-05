from __future__ import annotations
import torch
from typing import TYPE_CHECKING

try:
    from isaaclab.utils.math import quat_apply_inverse
except ImportError:
    from isaaclab.utils.math import quat_rotate_inverse as quat_apply_inverse
from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

"""
================================================================================
关节惩罚 (Joint penalties) - 核心目的：消除高频抖动、降低功耗、保护真机电机
================================================================================
"""

def energy(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """
    能耗惩罚。
    【物理意义】：计算公式为 P = |v| * |τ| (角速度的绝对值 * 关节输出扭矩的绝对值)。
    【RL作用】：防止策略利用高频震荡来维持平衡（因为高频震荡往往伴随高速度和高扭矩），
               强迫网络学出平滑、节能的控制律，这是 Sim2Real 不烧电机的关键。
    """
    asset: Articulation = env.scene[asset_cfg.name]
    qvel = asset.data.joint_vel[:, asset_cfg.joint_ids]
    qfrc = asset.data.applied_torque[:, asset_cfg.joint_ids]
    return torch.sum(torch.abs(qvel) * torch.abs(qfrc), dim=-1)

def stand_still(
    env: ManagerBasedRLEnv, command_name: str = "base_velocity", asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """
    静止姿态保持惩罚。
    【RL作用】：当摇杆指令(cmd_norm)接近 0 时，机器人不应该乱动。
               这里计算当前关节位置与默认初始姿态的 L1 误差，如果指令小于0.1，误差越大惩罚越重。
    """
    asset: Articulation = env.scene[asset_cfg.name]
    reward = torch.sum(torch.abs(asset.data.joint_pos - asset.data.default_joint_pos), dim=1)
    cmd_norm = torch.norm(env.command_manager.get_command(command_name), dim=1)
    return reward * (cmd_norm < 0.1)

"""
================================================================================
躯干姿态 (Robot) - 核心目的：保持躯干稳定，防止倾倒
================================================================================
"""

def orientation_l2(
    env: ManagerBasedRLEnv, desired_gravity: list[float], asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """
    重力对齐惩罚 (L2 平方核)。
    【物理意义】：利用躯干 IMU 测得的投影重力向量，计算其与期望重力方向（通常是[0, 0, -1]）的余弦距离。
    【RL作用】：0.5 * cos_dist + 0.5 将 [-1, 1] 的余弦值映射到 [0, 1]，然后平方。
               这能严厉惩罚机器人的俯仰(Pitch)和滚转(Roll)倾斜，逼迫其“昂首挺胸”。
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    desired_gravity = torch.tensor(desired_gravity, device=env.device)
    cos_dist = torch.sum(asset.data.projected_gravity_b * desired_gravity, dim=-1)  
    normalized = 0.5 * cos_dist + 0.5  
    return torch.square(normalized)

def upward(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """
    躯干 Z 轴方向惩罚。
    【RL作用】：直接提取重力投影在 Z 轴的分量，要求其必须接近 1（完全竖直向上）。
               主要防止机器人“爬行”或过度下蹲。
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    reward = torch.square(1 - asset.data.projected_gravity_b[:, 2])
    return reward

def joint_position_penalty(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, stand_still_scale: float, velocity_threshold: float
) -> torch.Tensor:
    """
    关节位置偏离惩罚 (动态缩放版)。
    【RL作用】：计算当前关节偏离默认姿态的 L2 范数。
               如果是运动状态（有速度指令 或 实际速度超过阈值），给予正常惩罚；
               如果是静止状态，使用 stand_still_scale（通常更大）进行加倍惩罚，严禁原地乱扭。
    """
    asset: Articulation = env.scene[asset_cfg.name]
    cmd = torch.linalg.norm(env.command_manager.get_command("base_velocity"), dim=1)
    body_vel = torch.linalg.norm(asset.data.root_lin_vel_b[:, :2], dim=1)
    reward = torch.linalg.norm((asset.data.joint_pos - asset.data.default_joint_pos), dim=1)
    return torch.where(torch.logical_or(cmd > 0.0, body_vel > velocity_threshold), reward, stand_still_scale * reward)

"""
================================================================================
脚步与步态 (Feet rewards) - 核心目的：塑造拟人化/平稳的交替行走动作
================================================================================
"""

def feet_stumble(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """
    防绊倒（踢墙）惩罚。
    【物理意义】：读取脚踝接触力传感器的净力 (net_forces)。
    【RL作用】：如果脚底在 XY 平面（水平）受到的力，超过了 Z 轴（垂直支撑力）的 4 倍，
               说明脚尖撞到了障碍物或地面（绊脚）。返回 1 进行触发惩罚。
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    forces_z = torch.abs(contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2])
    forces_xy = torch.linalg.norm(contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, :2], dim=2)
    reward = torch.any(forces_xy > 4 * forces_z, dim=1).float()
    return reward

def foot_clearance_reward(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, target_height: float, std: float, tanh_mult: float
) -> torch.Tensor:
    """
    摆动相抬脚高度奖励。
    【数学建模】：
        1. 误差项: 平方误差 (当前 Z 轴高度 - target_height)^2。
        2. 速度门控: 使用 tanh(|v_xy|) 确保只有在脚部确实有水平移动（摆动）时，才计算高度误差。
        3. 奖励核: 使用 exp(-error / std) 将误差转换为 [0, 1] 的正奖励。
    【RL作用】：强制机器人在往前迈步时，必须把脚抬到指定的安全高度，防止拖地。
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    foot_z_target_error = torch.square(asset.data.body_pos_w[:, asset_cfg.body_ids, 2] - target_height)
    foot_velocity_tanh = torch.tanh(tanh_mult * torch.norm(asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2], dim=2))
    reward = foot_z_target_error * foot_velocity_tanh
    return torch.exp(-torch.sum(reward, dim=1) / std)

def feet_too_near(
    env: ManagerBasedRLEnv, threshold: float = 0.2, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """
    防自碰/交叉步惩罚。
    【RL作用】：计算两只脚的欧氏距离。如果距离小于 threshold，则施加线性惩罚。防止左脚拌右脚。
    """
    asset: Articulation = env.scene[asset_cfg.name]
    feet_pos = asset.data.body_pos_w[:, asset_cfg.body_ids, :]
    distance = torch.norm(feet_pos[:, 0] - feet_pos[:, 1], dim=-1)
    return (threshold - distance).clamp(min=0)

def air_time_variance_penalty(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """
    滞空/触地时间方差惩罚（对称性约束）。
    【RL作用】：提取左右脚各自记录的 last_air_time（上次在空中的时间）和 last_contact_time（上次在地面的时间）。
               计算方差 (torch.var)，如果左右脚腾空时间不一致（一瘸一拐），方差就会变大。
               逼迫网络学出左右对称的节律步态。
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    last_air_time = contact_sensor.data.last_air_time[:, sensor_cfg.body_ids]
    last_contact_time = contact_sensor.data.last_contact_time[:, sensor_cfg.body_ids]
    return torch.var(torch.clip(last_air_time, max=0.5), dim=1) + torch.var(torch.clip(last_contact_time, max=0.5), dim=1)

def feet_gait(
    env: ManagerBasedRLEnv, period: float, offset: list[float], sensor_cfg: SceneEntityCfg,
    threshold: float = 0.5, command_name=None,
) -> torch.Tensor:
    """
    基于相位的核心步态发生器 (XNOR 逻辑)。
    【RL作用】：
        1. 利用内部时钟计算当前是否为支撑相 (is_stance)。
        2. 读取物理引擎判断是否真的踩地 (is_contact)。
        3. ~(is_stance ^ is_contact): 理论状态与物理状态严格匹配才给 1 分。
        4. 最后用指令速度进行 Mask，静止时不要求严格按照步态走。
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    is_contact = contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids] > 0

    global_phase = ((env.episode_length_buf * env.step_dt) % period / period).unsqueeze(1)
    phases = []
    for offset_ in offset:
        phase = (global_phase + offset_) % 1.0
        phases.append(phase)
    leg_phase = torch.cat(phases, dim=-1)

    reward = torch.zeros(env.num_envs, dtype=torch.float, device=env.device)
    for i in range(len(sensor_cfg.body_ids)):
        is_stance = leg_phase[:, i] < threshold
        reward += ~(is_stance ^ is_contact[:, i])

    if command_name is not None:
        cmd_norm = torch.norm(env.command_manager.get_command(command_name), dim=1)
        reward *= cmd_norm > 0.1
    return reward

def joint_mirror(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, mirror_joints: list[list[str]]) -> torch.Tensor:
    """
    关节镜像对称惩罚。
    【RL作用】：计算指定的左右对称关节对（如左膝和右膝）当前角度差值的平方和。
               强制机器人的动作不仅在时间上对称（air_time_variance），在空间和姿态上也要保持绝对对称。
    """
    asset: Articulation = env.scene[asset_cfg.name]
    # ... 省略缓存逻辑 ...
    reward = torch.zeros(env.num_envs, device=env.device)
    for joint_pair in env.joint_mirror_joints_cache:
        reward += torch.sum(torch.square(asset.data.joint_pos[:, joint_pair[0][0]] - asset.data.joint_pos[:, joint_pair[1][0]]), dim=-1)
    return reward * (1 / len(mirror_joints)) if len(mirror_joints) > 0 else reward


def body_orientation_l2(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Penalize non-upright body orientation for the selected body."""
    asset: Articulation = env.scene[asset_cfg.name]
    body_quat = asset.data.body_quat_w[:, asset_cfg.body_ids[0]]
    body_gravity = quat_apply_inverse(body_quat, asset.data.GRAVITY_VEC_W)
    return torch.sum(torch.square(body_gravity[:, :2]), dim=1)


def fly(env: ManagerBasedRLEnv, threshold: float, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Penalize both feet being off the ground."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    net_contact_forces = contact_sensor.data.net_forces_w_history
    is_contact = torch.max(torch.norm(net_contact_forces[:, :, sensor_cfg.body_ids], dim=-1), dim=1)[0] > threshold
    return (torch.sum(is_contact.int(), dim=1) == 0).float()


def body_force(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, threshold: float = 500, max_reward: float = 400
) -> torch.Tensor:
    """Penalize excessive vertical contact force on selected bodies."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    reward = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2].norm(dim=-1)
    reward[reward < threshold] = 0
    reward[reward > threshold] -= threshold
    return reward.clamp(min=0, max=max_reward)


def feet_air_time_positive_biped(
    env: ManagerBasedRLEnv, command_name: str, threshold: float, sensor_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Reward single-stance air/contact timing only while commanded to move."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    air_time = contact_sensor.data.current_air_time[:, sensor_cfg.body_ids]
    contact_time = contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids]
    in_contact = contact_time > 0.0
    in_mode_time = torch.where(in_contact, contact_time, air_time)
    single_stance = torch.sum(in_contact.int(), dim=1) == 1
    reward = torch.min(
        torch.where(single_stance.unsqueeze(-1), in_mode_time, torch.zeros_like(in_mode_time)),
        dim=1,
    )[0]
    reward = torch.clamp(reward, max=threshold)
    cmd = env.command_manager.get_command(command_name)
    return reward * (torch.norm(cmd[:, :2], dim=1) > 0.1).float()


def stand_still_joint_deviation(
    env: ManagerBasedRLEnv, command_name: str, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Penalize leg joint deviation from default pose while command is near zero."""
    asset: Articulation = env.scene[asset_cfg.name]
    diff = asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    cmd = env.command_manager.get_command(command_name)
    stand_mask = (torch.norm(cmd[:, :2], dim=1) < 0.1).float()
    return torch.sum(torch.abs(diff), dim=1) * stand_mask
