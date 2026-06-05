from isaaclab.utils import configclass

from unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg import BasePPORunnerCfg


@configclass
class V9LDPPORunnerCfg(BasePPORunnerCfg):
    experiment_name = "unitree_g1_29dof_velocity_v9_ld_standbase"
    seed = 42
