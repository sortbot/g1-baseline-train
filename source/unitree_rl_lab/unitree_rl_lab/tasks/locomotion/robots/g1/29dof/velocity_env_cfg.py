"""
================================================================================
            G1 29DOF 速度跟踪环境配置 (velocity_env_cfg.py)
================================================================================

【学习指南】
这是训练端最重要的文件！它定义了整个训练环境，包括：
1. ObservationsCfg - 观测空间定义 (对应部署端的观测组装)
2. RewardsCfg - 奖励函数 (调参主战场，决定行为)
3. EventCfg - 域随机化 (让策略更鲁棒)
4. TerminationsCfg - Episode 重置条件
5. ActionsCfg - 动作空间定义

【Sim2Real 核心对应】
训练端的设定必须与部署端 g1.yaml 一一对应：

| 训练端 (本文件)                    | 部署端 (g1.yaml)           |
|------------------------------------|---------------------------|
| ObservationsCfg.PolicyCfg          | 观测组装 (deploy.py:run)  |
| ActionsCfg.scale=0.25              | action_scale: 0.25        |
| decimation=4, sim.dt=0.005         | control_dt: 0.02          |
| history_length=5                   | history_length            |
| ObservationsCfg 各项 scale/noise   | 各种 scale 值             |

================================================================================
"""

import math

import isaaclab.sim as sim_utils
import isaaclab.terrains as terrain_gen
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, ISAACLAB_NUCLEUS_DIR
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

from unitree_rl_lab.assets.robots.unitree import UNITREE_G1_29DOF_CFG as ROBOT_CFG
from unitree_rl_lab.tasks.locomotion import mdp


# ============================================================================
# 地形配置
# ============================================================================
# 训练地形：用于课程学习的地形生成器
# 包含平地和各种难度的地形
COBBLESTONE_ROAD_CFG = terrain_gen.TerrainGeneratorCfg(
    size=(8.0, 8.0),           # 每块地形的尺寸 (米)
    border_width=20.0,         # 边界宽度
    num_rows=9,                # 行数 (难度级别)
    num_cols=21,               # 列数 (每个难度的变体)
    horizontal_scale=0.1,      # 水平分辨率
    vertical_scale=0.005,      # 垂直分辨率
    slope_threshold=0.75,      # 坡度阈值
    difficulty_range=(0.0, 1.0),  # 难度范围
    use_cache=False,
    sub_terrains={
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.5),  # 50% 平地
    },
)


@configclass
class RobotSceneCfg(InteractiveSceneCfg):
    """
    场景配置

    【包含内容】
    - 地形 (terrain)
    - 机器人 (robot)
    - 传感器 (height_scanner, contact_forces)
    - 光照 (sky_light)
    """

    # ========================================================================
    # 地面地形
    # ========================================================================
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",  # "plane" 或 "generator"
        terrain_generator=COBBLESTONE_ROAD_CFG,
        max_init_terrain_level=COBBLESTONE_ROAD_CFG.num_rows - 1,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,   # 静摩擦系数
            dynamic_friction=1.0,  # 动摩擦系数
        ),
        visual_material=sim_utils.MdlFileCfg(
            mdl_path=f"{ISAACLAB_NUCLEUS_DIR}/Materials/TilesMarbleSpiderWhiteBrickBondHoned/TilesMarbleSpiderWhiteBrickBondHoned.mdl",
            project_uvw=True,
            texture_scale=(0.25, 0.25),
        ),
        debug_vis=False,
    )

    # ========================================================================
    # 机器人
    # ========================================================================
    robot: ArticulationCfg = ROBOT_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    # ========================================================================
    # 传感器
    # ========================================================================
    # 高度扫描器 (用于感知地形)
    height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/torso_link",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.6, 1.0]),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
    )

    # 接触力传感器 (用于检测脚部接触)
    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*",
        history_length=3,     # 保存3帧历史
        track_air_time=True,  # 跟踪空中时间 (用于步态奖励)
    )

    # ========================================================================
    # 光照
    # ========================================================================
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )


# ============================================================================
#                         域随机化配置 (EventCfg)
# ============================================================================
# 【作用】让策略更鲁棒，减少 Sim2Real gap
# 通过随机化物理参数、施加扰动等方式，让策略学会处理各种情况
@configclass
class EventCfg:
    """
    事件配置 - 域随机化

    【三种模式】
    - startup: 环境创建时执行一次
    - reset: 每个 episode 开始时执行
    - interval: 按时间间隔周期性执行
    """

    # ========================================================================
    # startup 模式：环境创建时执行
    # ========================================================================

    # 物理材质随机化
    # 随机化摩擦系数，让策略适应不同地面
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.3, 1.0),   # 静摩擦范围
            "dynamic_friction_range": (0.3, 1.0),  # 动摩擦范围
            "restitution_range": (0.0, 0.0),       # 弹性系数
            "num_buckets": 64,
        },
    )

    # 质量随机化
    # 随机增加躯干质量，模拟负载变化
    add_base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
            "mass_distribution_params": (-1.0, 3.0),  # 随机增加 -1~3 kg
            "operation": "add",
        },
    )

    # ========================================================================
    # reset 模式：每个 episode 开始时执行
    # ========================================================================

    # 外力/力矩扰动 (当前设为0，可以开启增加鲁棒性)
    base_external_force_torque = EventTerm(
        func=mdp.apply_external_force_torque,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
            "force_range": (0.0, 0.0),   # 外力范围 (N)
            "torque_range": (-0.0, 0.0),  # 力矩范围 (Nm)
        },
    )

    # 初始位置随机化
    # 随机化机器人初始位置和朝向
    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {
                "x": (-0.5, 0.5),       # x 位置随机 ±0.5m
                "y": (-0.5, 0.5),       # y 位置随机 ±0.5m
                "yaw": (-3.14, 3.14),   # 朝向随机 360°
            },
            "velocity_range": {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            },
        },
    )

    # 关节状态随机化
    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={
            "position_range": (1.0, 1.0),   # 位置缩放范围
            "velocity_range": (-1.0, 1.0),  # 速度随机范围
        },
    )

    # ========================================================================
    # interval 模式：周期性执行
    # ========================================================================

    # 推力扰动
    # 【重要】这是训练鲁棒性的关键！
    # 每5秒随机推一下机器人，让它学会恢复平衡
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(5.0, 5.0),  # 每5秒执行一次
        params={
            "velocity_range": {
                "x": (-0.5, 0.5),  # x方向推力 (m/s)
                "y": (-0.5, 0.5),  # y方向推力 (m/s)
            }
        },
    )


# ============================================================================
#                         速度指令配置 (CommandsCfg)
# ============================================================================
@configclass
class CommandsCfg:
    """
    速度指令配置

    【作用】
    生成随机的速度指令供机器人跟踪

    【Sim2Real 对应】
    - ranges: 训练时的指令范围
    - limit_ranges: 最大允许范围 (对应部署端的 command_range)
    """

    base_velocity = mdp.UniformLevelVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),  # 每10秒重新采样指令
        rel_standing_envs=0.02,    # 2% 的环境保持站立 (指令为0)
        rel_heading_envs=1.0,      # 100% 的环境使用朝向指令
        heading_command=False,      # 是否使用朝向指令
        debug_vis=True,

        # 训练时的指令范围 (课程学习会逐渐扩大)
        ranges=mdp.UniformLevelVelocityCommandCfg.Ranges(
            lin_vel_x=(-0.1, 0.1),   # 前后速度 (m/s)
            lin_vel_y=(-0.1, 0.1),   # 左右速度 (m/s)
            ang_vel_z=(-0.1, 0.1),   # 旋转速度 (rad/s)
        ),

        # 最大范围限制
        # 【Sim2Real】这里应与部署端 command_range 对应
        limit_ranges=mdp.UniformLevelVelocityCommandCfg.Ranges(
            lin_vel_x=(-0.5, 1.0),   # 部署端: [-0.4, 0.7]
            lin_vel_y=(-0.3, 0.3),   # 部署端: [-0.4, 0.4]
            ang_vel_z=(-0.2, 0.2),   # 部署端: [-1.57, 1.57]
        ),
    )


# ============================================================================
#                         动作空间配置 (ActionsCfg)
# ============================================================================
@configclass
class ActionsCfg:
    """
    动作空间配置

    【Sim2Real 关键！】
    - scale=0.25 必须与部署端 action_scale 一致
    - use_default_offset=True 表示动作是相对于默认位置的偏移
    """

    JointPositionAction = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=[".*"],      # 所有关节
        scale=0.25,              # 【关键】动作缩放，对应部署端 action_scale: 0.25
        use_default_offset=True,  # 使用默认位置作为偏移基准
    )


# ============================================================================
#                         观测空间配置 (ObservationsCfg)
# ============================================================================
# 【这是 Sim2Real 最关键的部分！】
# 观测的顺序、缩放、噪声必须与部署端完全一致
@configclass
class ObservationsCfg:
    """
    观测空间配置

    【重要】观测顺序决定了神经网络输入的含义！
    必须与部署端 deploy.py 中的观测组装顺序一致

    【G1 观测向量 (96维)】
    1. base_ang_vel      - 角速度 (3维), scale=0.2
    2. projected_gravity - 重力方向 (3维)
    3. velocity_commands - 速度指令 (3维)
    4. joint_pos_rel     - 关节位置 (29维)
    5. joint_vel_rel     - 关节速度 (29维), scale=0.05
    6. last_action       - 上一动作 (29维)
    总计: 3 + 3 + 3 + 29 + 29 + 29 = 96 维
    """

    @configclass
    class PolicyCfg(ObsGroup):
        """
        策略观测组 (Actor 使用)

        【观测项】按顺序定义，这个顺序会被保留！

        【Sim2Real 对应】
        | 观测项              | 维度 | scale | 部署端对应                    |
        |---------------------|------|-------|------------------------------|
        | base_ang_vel        | 3    | 0.2   | ang_vel * ang_vel_scale      |
        | projected_gravity   | 3    | -     | gravity_orientation          |
        | velocity_commands   | 3    | -     | command                      |
        | joint_pos_rel       | 29   | -     | joint_pos * dof_pos_scale    |
        | joint_vel_rel       | 29   | 0.05  | joint_vel * dof_vel_scale    |
        | last_action         | 29   | -     | self.action                  |

        【注意】
        - 部署端的 ang_vel_scale=1.0，而这里 scale=0.2
        - 这意味着训练时角速度被缩小了5倍
        - 部署端需要做相同的缩放！（或者确保一致性）
        """

        # ====================================================================
        # 观测项定义 (顺序会被保留！)
        # ====================================================================

        # 1. 基座角速度 (IMU 陀螺仪)
        # scale=0.2: 将角速度缩小5倍，让网络更容易学习
        # noise: 添加噪声增加鲁棒性
        base_ang_vel = ObsTerm(
            func=mdp.base_ang_vel,
            scale=0.2,  # 【注意】部署端可能需要相同缩放
            noise=Unoise(n_min=-0.2, n_max=0.2),
        )

        # 2. 投影重力方向
        # 重力在机器人坐标系中的方向，反映机器人倾斜程度
        projected_gravity = ObsTerm(
            func=mdp.projected_gravity,
            noise=Unoise(n_min=-0.05, n_max=0.05),
        )

        # 3. 速度指令
        # 用户/课程学习生成的目标速度
        velocity_commands = ObsTerm(
            func=mdp.generated_commands,
            params={"command_name": "base_velocity"},
        )

        # 4. 关节位置 (相对于默认位置)
        # joint_pos_rel = joint_pos - default_pos
        joint_pos_rel = ObsTerm(
            func=mdp.joint_pos_rel,
            noise=Unoise(n_min=-0.01, n_max=0.01),
        )

        # 5. 关节速度 (相对值)
        # scale=0.05: 将速度缩小20倍
        joint_vel_rel = ObsTerm(
            func=mdp.joint_vel_rel,
            scale=0.05,  # 【注意】部署端可能需要相同缩放
            noise=Unoise(n_min=-1.5, n_max=1.5),
        )

        # 6. 上一步动作
        # 提供动作连续性信息
        last_action = ObsTerm(func=mdp.last_action)

        # 步态相位 (可选，当前被注释)
        # gait_phase = ObsTerm(func=mdp.gait_phase, params={"period": 0.8})

        def __post_init__(self):
            # 【关键】历史长度
            # history_length=5 意味着网络看到最近5帧的观测
            # 这对应部署端的 history_length 配置
            self.history_length = 5

            # 是否启用噪声
            self.enable_corruption = True

            # 是否拼接所有观测项
            self.concatenate_terms = True

    # 策略观测组实例
    policy: PolicyCfg = PolicyCfg()

    @configclass
    class CriticCfg(ObsGroup):
        """
        Critic 观测组 (价值函数使用)

        【特点】
        - 可以包含更多信息 (如真实线速度)
        - 不需要添加噪声 (Critic 用于训练，不需要鲁棒性)
        - 可以使用特权信息 (在仿真中可获得但部署时不可得)
        """

        # 真实线速度 (特权信息，部署时不可得)
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)

        # 角速度 (无噪声)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.2)

        # 重力方向 (无噪声)
        projected_gravity = ObsTerm(func=mdp.projected_gravity)

        # 速度指令
        velocity_commands = ObsTerm(
            func=mdp.generated_commands,
            params={"command_name": "base_velocity"},
        )

        # 关节位置 (无噪声)
        joint_pos_rel = ObsTerm(func=mdp.joint_pos_rel)

        # 关节速度 (无噪声)
        joint_vel_rel = ObsTerm(func=mdp.joint_vel_rel, scale=0.05)

        # 上一步动作
        last_action = ObsTerm(func=mdp.last_action)

        # 高度扫描 (可选，用于地形感知)
        # height_scanner = ObsTerm(func=mdp.height_scan,
        #     params={"sensor_cfg": SceneEntityCfg("height_scanner")},
        #     clip=(-1.0, 5.0),
        # )

        def __post_init__(self):
            self.history_length = 5

    # 特权观测组实例 (用于 Critic)
    critic: CriticCfg = CriticCfg()


# ============================================================================
#                         奖励函数配置 (RewardsCfg)
# ============================================================================
# 【调参主战场！】奖励函数直接决定策略学到的行为
# 每个 RewTerm 的 weight 决定了该奖励的重要性
@configclass
class RewardsCfg:
    """
    奖励函数配置

    【奖励设计原则】
    1. 任务奖励 (正): 鼓励完成目标
    2. 惩罚项 (负): 惩罚不期望的行为
    3. 权重平衡: 各项权重需要仔细调整

    【常见问题调试】
    - 站不稳: 增加 flat_orientation_l2, base_height 的权重
    - 走得抖: 增加 action_rate, joint_acc 的惩罚
    - 脚滑步: 增加 feet_slide 的惩罚
    - 腿抬不高: 增加 feet_clearance 的奖励
    """

    # ========================================================================
    # 任务奖励 (正奖励，鼓励完成目标)
    # ========================================================================

    # 线速度跟踪
    # 使用指数函数，误差越小奖励越高
    track_lin_vel_xy = RewTerm(
        func=mdp.track_lin_vel_xy_yaw_frame_exp,
        weight=1.0,  # 主要任务，权重高
        params={
            "command_name": "base_velocity",
            "std": math.sqrt(0.25),  # 标准差，影响奖励衰减速度
        },
    )

    # 角速度跟踪
    track_ang_vel_z = RewTerm(
        func=mdp.track_ang_vel_z_exp,
        weight=0.5,
        params={
            "command_name": "base_velocity",
            "std": math.sqrt(0.25),
        },
    )

    # 存活奖励
    # 每步存活就给奖励，鼓励策略保持稳定
    alive = RewTerm(func=mdp.is_alive, weight=0.15)

    # ========================================================================
    # 基座惩罚 (惩罚不期望的身体运动)
    # ========================================================================

    # 垂直速度惩罚 (不要上下抖动)
    base_linear_velocity = RewTerm(func=mdp.lin_vel_z_l2, weight=-2.0)

    # 滚转/俯仰角速度惩罚 (不要左右/前后晃)
    base_angular_velocity = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.05)

    # ========================================================================
    # 关节惩罚 (惩罚不平滑的运动)
    # ========================================================================

    # 关节速度惩罚 (不要动作太快)
    joint_vel = RewTerm(func=mdp.joint_vel_l2, weight=-0.001)

    # 关节加速度惩罚 (不要动作太急)
    joint_acc = RewTerm(func=mdp.joint_acc_l2, weight=-2.5e-7)

    # 动作变化率惩罚 (动作要平滑)
    # 【重要】这个惩罚直接影响动作抖动程度
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.05)

    # 关节位置限制惩罚 (不要超出关节限位)
    dof_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=-5.0)

    # 能量惩罚 (鼓励节能)
    energy = RewTerm(func=mdp.energy, weight=-2e-5)

    # ========================================================================
    # 关节偏离惩罚 (鼓励保持默认姿态)
    # ========================================================================

    # 手臂偏离惩罚 (手臂不要乱动)
    joint_deviation_arms = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.1,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=[
                    ".*_shoulder_.*_joint",
                    ".*_elbow_joint",
                    ".*_wrist_.*",
                ],
            )
        },
    )

    # 腰部偏离惩罚 (腰不要乱扭)
    joint_deviation_waists = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-1,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=["waist.*"],
            )
        },
    )

    # 髋关节偏离惩罚 (髋关节保持稳定)
    joint_deviation_legs = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-1.0,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=[".*_hip_roll_joint", ".*_hip_yaw_joint"],
            )
        },
    )

    # ========================================================================
    # 姿态惩罚 (保持平衡)
    # ========================================================================

    # 保持水平姿态 (不要倾斜)
    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-5.0)

    # 保持目标高度 (站得直)
    base_height = RewTerm(
        func=mdp.base_height_l2,
        weight=-10,
        params={"target_height": 0.78},  # 目标高度 0.78m
    )

    # ========================================================================
    # 步态奖励 (鼓励自然行走)
    # ========================================================================

    # 步态相位奖励
    # 鼓励双脚交替运动，符合设定的步态周期
    gait = RewTerm(
        func=mdp.feet_gait,
        weight=0.5,
        params={
            "period": 0.8,              # 步态周期 0.8秒
            "offset": [0.0, 0.5],       # 左右脚相位差 (0.5 = 交替)
            "threshold": 0.55,          # 接触阈值
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*ankle_roll.*"),
        },
    )

    # 脚滑惩罚 (接触时脚不要滑动)
    feet_slide = RewTerm(
        func=mdp.feet_slide,
        weight=-0.2,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*ankle_roll.*"),
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*ankle_roll.*"),
        },
    )

    # 抬脚高度奖励 (摆动时要把脚抬起来)
    feet_clearance = RewTerm(
        func=mdp.foot_clearance_reward,
        weight=1.0,
        params={
            "std": 0.05,
            "tanh_mult": 2.0,
            "target_height": 0.1,  # 目标抬脚高度 10cm
            "asset_cfg": SceneEntityCfg("robot", body_names=".*ankle_roll.*"),
        },
    )

    # ========================================================================
    # 其他惩罚
    # ========================================================================

    # 不期望的接触惩罚 (只有脚踝应该接触地面)
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-1,
        params={
            "threshold": 1,
            # 除了 ankle 之外的所有部位
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["(?!.*ankle.*).*"]),
        },
    )


# ============================================================================
#                         终止条件配置 (TerminationsCfg)
# ============================================================================
@configclass
class TerminationsCfg:
    """
    Episode 终止条件

    【终止类型】
    - time_out: 达到最大时长 (正常结束)
    - 其他: 违反约束 (失败结束)
    """

    # 超时 (达到 episode_length_s)
    time_out = DoneTerm(func=mdp.time_out, time_out=True)

    # 高度过低 (摔倒)
    base_height = DoneTerm(
        func=mdp.root_height_below_minimum,
        params={"minimum_height": 0.2},  # 低于 0.2m 视为摔倒
    )

    # 姿态异常 (倾斜过大)
    bad_orientation = DoneTerm(
        func=mdp.bad_orientation,
        params={"limit_angle": 0.8},  # 倾斜超过 0.8rad (~45°) 视为失败
    )


# ============================================================================
#                         课程学习配置 (CurriculumCfg)
# ============================================================================
@configclass
class CurriculumCfg:
    """
    课程学习配置

    【作用】
    从简单任务开始，逐渐增加难度:
    1. 地形难度逐渐增加
    2. 速度指令范围逐渐扩大
    """

    # 地形难度课程
    terrain_levels = CurrTerm(func=mdp.terrain_levels_vel)

    # 速度指令范围课程
    lin_vel_cmd_levels = CurrTerm(mdp.lin_vel_cmd_levels)


# ============================================================================
#                         主环境配置 (RobotEnvCfg)
# ============================================================================
@configclass
class RobotEnvCfg(ManagerBasedRLEnvCfg):
    """
    G1 29DOF 速度跟踪环境完整配置

    【Sim2Real 关键参数】
    - decimation = 4: 每4个仿真步执行1次策略
    - sim.dt = 0.005: 仿真步长 5ms
    - 控制频率 = 1 / (decimation * sim.dt) = 1 / (4 * 0.005) = 50Hz
    - 对应部署端: control_dt = 0.02s (50Hz)
    """

    # 场景配置
    scene: RobotSceneCfg = RobotSceneCfg(
        num_envs=4096,      # 并行环境数量
        env_spacing=2.5,    # 环境间距
    )

    # MDP 配置
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        """后初始化处理"""
        # ====================================================================
        # 核心时间参数
        # ====================================================================
        # decimation: 策略执行间隔 (仿真步数)
        # 【Sim2Real】control_dt = decimation * sim.dt
        self.decimation = 4

        # Episode 最大时长 (秒)
        self.episode_length_s = 20.0

        # ====================================================================
        # 仿真参数
        # ====================================================================
        # 仿真步长 (秒)
        self.sim.dt = 0.005  # 5ms, 200Hz

        # 渲染间隔
        self.sim.render_interval = self.decimation

        # 物理材质
        self.sim.physics_material = self.scene.terrain.physics_material

        # PhysX GPU 设置
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15

        # ====================================================================
        # 传感器更新周期
        # ====================================================================
        # 接触力传感器: 每个仿真步更新
        self.scene.contact_forces.update_period = self.sim.dt

        # 高度扫描器: 每个策略步更新
        self.scene.height_scanner.update_period = self.decimation * self.sim.dt

        # ====================================================================
        # 课程学习设置
        # ====================================================================
        if getattr(self.curriculum, "terrain_levels", None) is not None:
            if self.scene.terrain.terrain_generator is not None:
                self.scene.terrain.terrain_generator.curriculum = True
        else:
            if self.scene.terrain.terrain_generator is not None:
                self.scene.terrain.terrain_generator.curriculum = False


@configclass
class RobotPlayEnvCfg(RobotEnvCfg):
    """
    评估/测试用环境配置

    【与训练环境的区别】
    - 更少的并行环境 (32 vs 4096)
    - 更小的地形 (2行 vs 9行)
    - 使用完整的速度指令范围
    """

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        self.scene.terrain.terrain_generator.num_rows = 2
        self.scene.terrain.terrain_generator.num_cols = 10
        # 使用最大速度范围
        self.commands.base_velocity.ranges = self.commands.base_velocity.limit_ranges
