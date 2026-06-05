# ============================================================================
# Python 高级特性：向前兼容与类型提示支持
# ============================================================================
# `__future__` 是 Python 的一个特殊模块，用于将未来版本的特性引入当前版本。
# 这里的 `annotations` 允许我们在不实际导入类的情况下，在类型提示（Type Hinting）中使用类的名字，
# 从而避免循环导入（Circular Import）导致的报错。
from __future__ import annotations

# 导入 PyTorch 库，强化学习中用于在 GPU 上进行高效的矩阵/张量并行计算
import torch
# 从 Python 标准库的 typing (类型提示) 模块导入 Sequence (序列)
# Sequence 可以代表 List (列表)、Tuple (元组) 等有序集合
from collections.abc import Sequence
# 导入 TYPE_CHECKING 常量。这个常量在代码实际运行时永远为 False，
# 但在代码检查工具（如 MyPy）或 IDE 分析时为 True。
from typing import TYPE_CHECKING

# 【Python 语法】：为了避免运行时加载庞大的类，我们只在“类型检查”阶段导入 ManagerBasedRLEnv。
# 这样不仅加快了代码运行速度，还避免了模块之间的循环依赖。
if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


# ============================================================================
# 函数 1：线速度课程学习 (Linear Velocity Curriculum)
# ============================================================================
def lin_vel_cmd_levels(
    env: ManagerBasedRLEnv,          # 参数1：env，类型必须是 ManagerBasedRLEnv (我们的仿真环境)
    env_ids: Sequence[int],          # 参数2：env_ids，包含整数的序列（代表当前并行环境的 ID 列表）
    reward_term_name: str = "track_lin_vel_xy", # 参数3：字符串，默认值为 "track_lin_vel_xy" (我们要检查的奖励项名字)
) -> torch.Tensor:                   # 【Python 语法】：`-> torch.Tensor` 表示这个函数最终会返回一个 PyTorch 张量
    
    # ------------------------------------------------------------------------
    # 1. 获取当前的指令配置与物理极限
    # ------------------------------------------------------------------------
    # 通过环境的 command_manager (指令管理器) 获取名为 "base_velocity" 的指令对象
    command_term = env.command_manager.get_term("base_velocity")
    
    # 获取当前的训练采样范围 (例如当前可能是 [-0.1, 0.1])
    ranges = command_term.cfg.ranges
    # 获取预设的最终物理极限范围 (部署端的真实范围，例如 [-0.5, 1.0])
    limit_ranges = command_term.cfg.limit_ranges

    # ------------------------------------------------------------------------
    # 2. 计算智能体在当前任务上的平均得分
    # ------------------------------------------------------------------------
    # 获取对应的奖励项配置（为了后面读取它的满分权重 weight）
    reward_term = env.reward_manager.get_term_cfg(reward_term_name)
    
    # 【PyTorch 语法详解】：
    # env.reward_manager._episode_sums[reward_term_name]：取出所有并行环境在这一项上的总累计得分
    # [env_ids]：切片操作，只提取需要评估的那部分环境的得分
    # torch.mean(...)：计算这些环境的平均得分
    # 最后除以 env.max_episode_length_s (单回合最大秒数)，将“总分”转化为“每秒平均得分”，方便统一标准
    reward = torch.mean(env.reward_manager._episode_sums[reward_term_name][env_ids]) / env.max_episode_length_s

    # ------------------------------------------------------------------------
    # 3. 核心判定逻辑：是否在回合结束，且得分达标？
    # ------------------------------------------------------------------------
    # 【Python 语法】：`%` 是取余运算符。
    # env.common_step_counter 记录了当前跑了多少步。
    # 如果总步数能被 max_episode_length (单回合总步数) 整除，说明恰好跑完了一个完整的回合 (Episode)。
    if env.common_step_counter % env.max_episode_length == 0:
        
        # 判断当前平均得分 (reward) 是否大于该项任务满分 (weight) 的 80%
        if reward > reward_term.weight * 0.8:
            
            # 【PyTorch 语法】：创建一个新的张量 `[-0.1, 0.1]`。
            # `device=env.device` 极其重要！它确保这个张量被创建在 GPU 上（或者与环境相同的设备上），
            # 如果不加这个，张量默认在 CPU 上，后面相加时会报 "Device mismatch" 错误。
            delta_command = torch.tensor([-0.1, 0.1], device=env.device)
            
            # ----------------------------------------------------------------
            # 4. 扩张 X 方向的线速度范围并夹紧 (Clamp)
            # ----------------------------------------------------------------
            ranges.lin_vel_x = torch.clamp(
                # 第一步：将当前的范围转化为张量，并加上扩张值
                # (例如：[-0.1, 0.1] + [-0.1, 0.1] = [-0.2, 0.2])
                torch.tensor(ranges.lin_vel_x, device=env.device) + delta_command,
                
                # 第二步：设定物理下限 (例如 -0.5)
                limit_ranges.lin_vel_x[0],
                
                # 第三步：设定物理上限 (例如 1.0)
                limit_ranges.lin_vel_x[1],
            ).tolist() 
            # 【PyTorch 语法】：`.tolist()` 是把计算完的 PyTorch GPU 张量，
            # 重新转换回 Python 原生的列表 [list]。
            # 因为 cfg.ranges.lin_vel_x 在底层数据结构里期望接收的是一个普通列表，而不是张量。

            # ----------------------------------------------------------------
            # 5. 扩张 Y 方向的线速度范围并夹紧 (逻辑同上)
            # ----------------------------------------------------------------
            ranges.lin_vel_y = torch.clamp(
                torch.tensor(ranges.lin_vel_y, device=env.device) + delta_command,
                limit_ranges.lin_vel_y[0],
                limit_ranges.lin_vel_y[1],
            ).tolist()

    # ------------------------------------------------------------------------
    # 6. 返回当前的训练进度
    # ------------------------------------------------------------------------
    # 将目前 X 轴速度范围的上限（例如当前扩到了 0.2）作为张量返回。
    # 框架的底层记录器 (Logger) 会收集这个返回值，让你能在 TensorBoard 等工具里看到
    # “当前训练难度”随时间上升的曲线图。
    return torch.tensor(ranges.lin_vel_x[1], device=env.device)


# ============================================================================
# 函数 2：角速度课程学习 (Angular Velocity Curriculum)
# ============================================================================
# (逻辑与上面的线速度完全一致，只是针对的奖励项变成了 "track_ang_vel_z" (偏航角速度)，
# 操作的配置项变成了 ranges.ang_vel_z)
def ang_vel_cmd_levels(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    reward_term_name: str = "track_ang_vel_z",
) -> torch.Tensor:
    command_term = env.command_manager.get_term("base_velocity")
    ranges = command_term.cfg.ranges
    limit_ranges = command_term.cfg.limit_ranges

    # 获取角速度跟踪的得分并平均化
    reward_term = env.reward_manager.get_term_cfg(reward_term_name)
    reward = torch.mean(env.reward_manager._episode_sums[reward_term_name][env_ids]) / env.max_episode_length_s

    # 回合结束时检查是否及格
    if env.common_step_counter % env.max_episode_length == 0:
        if reward > reward_term.weight * 0.8:
            delta_command = torch.tensor([-0.1, 0.1], device=env.device)
            
            # 扩展旋转角速度 Z 轴的范围
            ranges.ang_vel_z = torch.clamp(
                torch.tensor(ranges.ang_vel_z, device=env.device) + delta_command,
                limit_ranges.ang_vel_z[0],
                limit_ranges.ang_vel_z[1],
            ).tolist()

    # 返回当前的旋转速度上限，供 TensorBoard 记录
    return torch.tensor(ranges.ang_vel_z[1], device=env.device)
