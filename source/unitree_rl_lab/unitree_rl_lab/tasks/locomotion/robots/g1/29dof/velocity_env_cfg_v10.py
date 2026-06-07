# V10-StandBase: 480D unified baseline (C++ + Python compatible)
# Changes vs V9-LD-StandBase:
#   Actor obs: 96D×1 → 96D×5 = 480D (FEATURE-MAJOR, matches C++ ONNX format)
#   ang_vel_z: (-1.57, 1.57) → (-0.5, 0.5)  [achievable turn range]
#   DR settings: identical to V9-LD (torso mass, push, reset)

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from unitree_rl_lab.tasks.locomotion import mdp

from .velocity_env_cfg import (
    CommandsCfg,
    EventCfg,
    RobotEnvCfg,
    RobotPlayEnvCfg,
)


@configclass
class V10EventCfg(EventCfg):
    add_base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
            "mass_distribution_params": (-1.0, 3.0),
            "operation": "add",
        },
    )

    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {
                "x": (-0.5, 0.5),
                "y": (-0.5, 0.5),
                "yaw": (-3.14, 3.14),
                "roll": (-0.04, 0.04),
                "pitch": (-0.04, 0.04),
            },
            "velocity_range": {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (-0.2, 0.2),
                "pitch": (-0.2, 0.2),
                "yaw": (-0.2, 0.2),
            },
        },
    )

    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(12.0, 18.0),
        params={"velocity_range": {"x": (-0.4, 0.4), "y": (-0.4, 0.4)}},
    )


@configclass
class V10CommandsCfg(CommandsCfg):
    base_velocity = mdp.UniformLevelVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        rel_standing_envs=0.25,
        rel_heading_envs=1.0,
        heading_command=False,
        debug_vis=True,
        ranges=mdp.UniformLevelVelocityCommandCfg.Ranges(
            lin_vel_x=(-0.6, 1.0), lin_vel_y=(-0.5, 0.5), ang_vel_z=(-0.5, 0.5)
        ),
        limit_ranges=mdp.UniformLevelVelocityCommandCfg.Ranges(
            lin_vel_x=(-0.6, 1.0), lin_vel_y=(-0.5, 0.5), ang_vel_z=(-0.5, 0.5)
        ),
    )


@configclass
class G1V10EnvCfg(RobotEnvCfg):
    commands: V10CommandsCfg = V10CommandsCfg()
    events: V10EventCfg = V10EventCfg()

    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.history_length = 5
        self.observations.policy.flatten_history_dim = True
        self.observations.critic.history_length = 5
        self.observations.critic.flatten_history_dim = True


@configclass
class G1V10PlayEnvCfg(G1V10EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        self.scene.terrain.terrain_generator.num_rows = 2
        self.scene.terrain.terrain_generator.num_cols = 10
        self.commands.base_velocity.ranges = self.commands.base_velocity.limit_ranges
