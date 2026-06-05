# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
================================================================================
                    PPO 训练配置 (rsl_rl_ppo_cfg.py)
================================================================================

【学习指南】
这个文件定义了:
1. 网络架构 (actor/critic 的隐藏层维度、激活函数)
2. PPO 算法超参数
3. 训练流程参数

【Sim2Real 关键对应】
| 训练端 (本文件)                  | 部署端                           |
|----------------------------------|----------------------------------|
| actor_hidden_dims=[512,256,128]  | convert_policy.py 网络结构       |
| activation="elu"                 | nn.ELU(alpha=1.0)               |
| empirical_normalization          | normalizer 是否启用              |

【你踩过的坑】
- normalizer 坑: empirical_normalization=False/True 会影响模型是否包含 normalizer
- 如果训练时启用，部署时也要正确处理 normalizer

================================================================================
"""

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg


@configclass
class BasePPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """
    PPO 训练运行器配置

    【继承结构】
    RslRlOnPolicyRunnerCfg
    ├── policy: RslRlPpoActorCriticCfg  # Actor-Critic 网络配置
    └── algorithm: RslRlPpoAlgorithmCfg  # PPO 算法配置

    【训练流程】
    for iteration in range(max_iterations):
        1. 收集 rollout (num_steps_per_env 步)
        2. 计算 advantages
        3. 更新网络 (num_learning_epochs 轮, num_mini_batches 批)
        4. 可选: 保存 checkpoint (每 save_interval 次)
    """

    # ========================================================================
    # 训练流程参数
    # ========================================================================

    # 每个环境每次迭代收集的步数
    # 总样本数 = num_envs * num_steps_per_env
    # 例如: 4096 envs * 24 steps = 98304 样本/迭代
    num_steps_per_env = 24

    # 最大训练迭代次数
    max_iterations = 50000

    # 模型保存间隔 (迭代次数)
    # 每100次迭代保存一次 checkpoint
    save_interval = 100

    # 实验名称 (用于日志目录)
    experiment_name = ""  # 默认使用任务名

    # ========================================================================
    # 观测归一化 (Empirical Normalization)
    # ========================================================================
    # 【重要！这是你踩过的 normalizer 坑的来源】
    #
    # empirical_normalization = True:
    #   - 训练时会学习观测的均值和方差
    #   - 网络输入会被归一化: (obs - mean) / std
    #   - normalizer 参数会保存在 model_state_dict 中
    #   - 部署时需要正确加载 normalizer
    #
    # empirical_normalization = False:
    #   - 不使用归一化
    #   - 部署时也不需要 normalizer
    empirical_normalization = False

    # ========================================================================
    # Actor-Critic 网络配置
    # ========================================================================
    policy = RslRlPpoActorCriticCfg(
        # --------------------------------------------------------------------
        # 动作噪声
        # --------------------------------------------------------------------
        # 初始动作标准差
        # 较大的初始噪声 (1.0) 鼓励探索
        # 训练过程中会逐渐减小
        init_noise_std=1.0,

        # --------------------------------------------------------------------
        # 网络架构
        # --------------------------------------------------------------------
        # Actor (策略网络) 隐藏层维度
        # 【Sim2Real】必须与 convert_policy.py 中的网络结构一致
        #
        # 输入: obs_dim (如 96 维)
        # 隐藏层: 512 → 256 → 128
        # 输出: action_dim (如 29 维)
        actor_hidden_dims=[512, 256, 128],

        # Critic (价值网络) 隐藏层维度
        # 通常与 Actor 相同，但可以不同
        critic_hidden_dims=[512, 256, 128],

        # --------------------------------------------------------------------
        # 激活函数
        # --------------------------------------------------------------------
        # 【Sim2Real】必须与部署端一致
        #
        # "elu": nn.ELU(alpha=1.0)
        #   f(x) = x if x > 0
        #   f(x) = alpha * (exp(x) - 1) if x <= 0
        #
        # 其他选项: "relu", "tanh", "leaky_relu", "selu"
        activation="elu",
    )

    # ========================================================================
    # PPO 算法配置
    # ========================================================================
    algorithm = RslRlPpoAlgorithmCfg(
        # --------------------------------------------------------------------
        # 损失函数权重
        # --------------------------------------------------------------------
        # 价值函数损失权重
        value_loss_coef=1.0,

        # 是否使用裁剪的价值损失
        use_clipped_value_loss=True,

        # --------------------------------------------------------------------
        # PPO 核心参数
        # --------------------------------------------------------------------
        # PPO 裁剪参数
        # 限制策略更新幅度: ratio ∈ [1-clip, 1+clip]
        # 0.2 是常用值，防止策略变化太大
        clip_param=0.2,

        # 熵正则化系数
        # 鼓励探索，防止策略过早收敛
        # 值越大，探索越多
        entropy_coef=0.01,

        # --------------------------------------------------------------------
        # 训练参数
        # --------------------------------------------------------------------
        # 每次迭代的学习轮数
        # 使用同一批数据学习多轮
        num_learning_epochs=5,

        # Mini-batch 数量
        # 将 rollout 数据分成多少份
        # batch_size = total_samples / num_mini_batches
        num_mini_batches=4,

        # 学习率
        learning_rate=1.0e-3,

        # 学习率调度
        # "adaptive": 根据 KL 散度自适应调整
        # "fixed": 固定学习率
        schedule="adaptive",

        # --------------------------------------------------------------------
        # GAE 参数 (Generalized Advantage Estimation)
        # --------------------------------------------------------------------
        # 折扣因子
        # 决定对未来奖励的重视程度
        # 0.99 意味着关注长期收益
        gamma=0.99,

        # GAE λ 参数
        # 平衡 TD 误差和蒙特卡洛估计
        # 0.95 是常用值
        lam=0.95,

        # --------------------------------------------------------------------
        # 自适应学习率参数
        # --------------------------------------------------------------------
        # 目标 KL 散度
        # 当 KL > desired_kl 时，减小学习率
        # 当 KL < desired_kl 时，增大学习率
        desired_kl=0.01,

        # 梯度裁剪
        # 防止梯度爆炸
        max_grad_norm=1.0,
    )
