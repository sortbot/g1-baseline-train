import gymnasium as gym

gym.register(
    id="Unitree-G1-29dof-Velocity",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotPlayEnvCfg",
        "rsl_rl_cfg_entry_point": f"unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:BasePPORunnerCfg",
    },
)

# E0: 不对称摩擦 motivation 验证 (左 μ=0.1, 右 μ=0.7)
gym.register(
    id="Unitree-G1-29dof-Velocity-E0-Asym",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.velocity_env_cfg_e0:RobotE0AsymEnvCfg",
        "rsl_rl_cfg_entry_point": f"unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:BasePPORunnerCfg",
    },
)

# E0: 均匀摩擦对照 (全身 μ=0.4)
gym.register(
    id="Unitree-G1-29dof-Velocity-E0-Homo",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.velocity_env_cfg_e0:RobotE0HomoEnvCfg",
        "rsl_rl_cfg_entry_point": f"unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:BasePPORunnerCfg",
    },
)

# E0-prime: 极端不对称摩擦 motivation 验证 (左 μ=0.05, 右 μ=1.0)
gym.register(
    id="Unitree-G1-29dof-Velocity-E0prime-Asym",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.velocity_env_cfg_e0:RobotE0PrimeAsymEnvCfg",
        "rsl_rl_cfg_entry_point": f"unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:BasePPORunnerCfg",
    },
)

# E0-prime: 均匀摩擦对照 (全身 μ=0.525)
gym.register(
    id="Unitree-G1-29dof-Velocity-E0prime-Homo",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.velocity_env_cfg_e0:RobotE0PrimeHomoEnvCfg",
        "rsl_rl_cfg_entry_point": f"unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:BasePPORunnerCfg",
    },
)

# E1-dyn: 动态非对称摩擦 (右固定 μ=1.0，左每 3-7s 重采样 U(0.05,0.7))
gym.register(
    id="Unitree-G1-29dof-Velocity-E1dyn-Asym",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.velocity_env_cfg_e0:RobotE1DynAsymEnvCfg",
        "rsl_rl_cfg_entry_point": f"unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:BasePPORunnerCfg",
    },
)

# E1-dyn: 动态对称摩擦对照 (全部腿每 3-7s 同步重采样 U(0.05,0.7))
gym.register(
    id="Unitree-G1-29dof-Velocity-E1dyn-Homo",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.velocity_env_cfg_e0:RobotE1DynHomoEnvCfg",
        "rsl_rl_cfg_entry_point": f"unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:BasePPORunnerCfg",
    },
)

# Contact Reliability Policy: Privilege-based Actor-Critic，左右腿独立动态摩擦随机化
gym.register(
    id="Unitree-G1-29dof-Velocity-ContactRel",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.velocity_env_cfg_contact_rel:RobotContactRelEnvCfg",
        "rsl_rl_cfg_entry_point": f"unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:BasePPORunnerCfg",
    },
)

# ContactRel eval 环境（obs 空间与训练一致，摩擦条件对应各实验组）
for _name, _cls in [
    ("E0-Asym",        "RobotContactRelE0AsymEnvCfg"),
    ("E0-Homo",        "RobotContactRelE0HomoEnvCfg"),
    ("E0prime-Asym",   "RobotContactRelE0PrimeAsymEnvCfg"),
    ("E0prime-Homo",   "RobotContactRelE0PrimeHomoEnvCfg"),
    ("E1dyn-Asym",     "RobotContactRelE1DynAsymEnvCfg"),
    ("E1dyn-Homo",     "RobotContactRelE1DynHomoEnvCfg"),
]:
    gym.register(
        id=f"Unitree-G1-29dof-Velocity-ContactRel-{_name}",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.velocity_env_cfg_contact_rel:{_cls}",
            "rsl_rl_cfg_entry_point": f"unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:BasePPORunnerCfg",
        },
    )

# E3 消融: 去摩擦特权 Critic（Actor 保留接触力，Critic 无 ground-truth 摩擦）
gym.register(
    id="Unitree-G1-29dof-Velocity-E3",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.velocity_env_cfg_contact_rel:RobotE3EnvCfg",
        "rsl_rl_cfg_entry_point": f"unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:BasePPORunnerCfg",
    },
)

for _name, _cls in [
    ("E0-Asym",      "RobotE3E0AsymEnvCfg"),
    ("E0-Homo",      "RobotE3E0HomoEnvCfg"),
    ("E0prime-Asym", "RobotE3E0PrimeAsymEnvCfg"),
    ("E0prime-Homo", "RobotE3E0PrimeHomoEnvCfg"),
    ("E1dyn-Asym",   "RobotE3E1DynAsymEnvCfg"),
    ("E1dyn-Homo",   "RobotE3E1DynHomoEnvCfg"),
]:
    gym.register(
        id=f"Unitree-G1-29dof-Velocity-E3-{_name}",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.velocity_env_cfg_contact_rel:{_cls}",
            "rsl_rl_cfg_entry_point": f"unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:BasePPORunnerCfg",
        },
    )

# E4 消融: 去接触力 obs（Actor 标准 96 dims，无额外感知）
gym.register(
    id="Unitree-G1-29dof-Velocity-E4",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.velocity_env_cfg_contact_rel:RobotE4EnvCfg",
        "rsl_rl_cfg_entry_point": f"unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:BasePPORunnerCfg",
    },
)

for _name, _cls in [
    ("E0-Asym",      "RobotE4E0AsymEnvCfg"),
    ("E0-Homo",      "RobotE4E0HomoEnvCfg"),
    ("E0prime-Asym", "RobotE4E0PrimeAsymEnvCfg"),
    ("E0prime-Homo", "RobotE4E0PrimeHomoEnvCfg"),
    ("E1dyn-Asym",   "RobotE4E1DynAsymEnvCfg"),
    ("E1dyn-Homo",   "RobotE4E1DynHomoEnvCfg"),
]:
    gym.register(
        id=f"Unitree-G1-29dof-Velocity-E4-{_name}",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.velocity_env_cfg_contact_rel:{_cls}",
            "rsl_rl_cfg_entry_point": f"unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:BasePPORunnerCfg",
        },
    )

# V9-LD-StandBase: 96D LeggedDeploy-compatible baseline
gym.register(
    id="Unitree-G1-29dof-Velocity-V9-LD",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.velocity_env_cfg_v9_ld:G1V9LDEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.velocity_env_cfg_v9_ld:G1V9LDPlayEnvCfg",
        "rsl_rl_cfg_entry_point": "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_v9_ld_cfg:V9LDPPORunnerCfg",
    },
)

# V10-StandBase: 480D unified baseline (C++ + Python), yaw ±0.5 rad/s
gym.register(
    id="Unitree-G1-29dof-Velocity-V10",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.velocity_env_cfg_v10:G1V10EnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.velocity_env_cfg_v10:G1V10PlayEnvCfg",
        "rsl_rl_cfg_entry_point": "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_v10_cfg:V10PPORunnerCfg",
    },
)
