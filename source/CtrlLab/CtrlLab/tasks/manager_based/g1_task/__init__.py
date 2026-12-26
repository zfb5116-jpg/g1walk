import gymnasium as gym

from . import agents

gym.register(
    id="Unitree-G1-Velocity-Flat-CloseEye",
    entry_point=f"{__name__}.robot_env:RobotEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.robot_env_cfg:RobotFlatEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1StairsPPORunnerCfg",
    },
)

gym.register(
    id="Unitree-G1-Velocity-Flat-MID360",
    entry_point=f"{__name__}.robot_env:RobotEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.robot_env_cfg:RobotFlatMid360EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1Mid360PPORunnerCfg",
    },
)

gym.register(
    id="Unitree-G1-Velocity-Flat-MID360S",
    entry_point=f"{__name__}.robot_env:RobotEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.robot_env_cfg:RobotFlatMid360SEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1Mid360SPPORunnerCfg",
    },
)

gym.register(
    id="Unitree-G1-Velocity-Flat-MID360S-V3",
    entry_point=f"{__name__}.robot_env:RobotEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.robot_env_cfg:RobotFlatMid360SV3EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1Mid360SPPORunnerCfg",
    },
)

gym.register(
    id="Unitree-G1-Velocity-Flat-MID360S-V4",
    entry_point=f"{__name__}.robot_env:RobotEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.robot_env_cfg:RobotFlatMid360SV4EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1Mid360SPPORunnerCfg",
    },
)

gym.register(
    id="Unitree-G1-Velocity-Flat-MID360S-V41",
    entry_point=f"{__name__}.robot_env:RobotEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.robot_env_cfg:RobotFlatMid360SV41EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1Mid360SPPORunnerCfg",
    },
)

gym.register(
    id="Unitree-G1-Velocity-Flat-MID360S-V42",
    entry_point=f"{__name__}.robot_env:RobotEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.robot_env_cfg:RobotFlatMid360SV42EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1Mid360SPPORunnerCfg",
    },
)

gym.register(
    id="Unitree-G1-Velocity-Balanced-Flat-MID360S",
    entry_point=f"{__name__}.robot_env:RobotEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.balanced_env_cfg:RobotBalancedFlatMid360SEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1Mid360SUniversalArmPPORunnerCfg",
    },
)

gym.register(
    id="Unitree-G1-Velocity-Balanced-Flat-MID360S-Play",
    entry_point=f"{__name__}.robot_env:RobotEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.balanced_env_cfg:RobotBalancedFlatMid360SPlayEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1Mid360SUniversalArmPPORunnerCfg",
    },
)

gym.register(
    id="Unitree-G1-Velocity-Universal-Arm",
    entry_point=f"{__name__}.robot_env:RobotEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.universal_env_cfg:RobotUniversalArmEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1UniversalArmPPORunnerCfg",
    },
)

gym.register(
    id="Unitree-G1-Velocity-Universal-Arm-MID360S",
    entry_point=f"{__name__}.robot_env:RobotEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.universal_env_cfg:RobotUniversalArmMid360SEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1Mid360SUniversalArmPPORunnerCfg",
    },
)

gym.register(
    id="Unitree-G1-Velocity-Universal-Arm-MID360S-Play",
    entry_point=f"{__name__}.robot_env:RobotEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.universal_env_cfg:RobotUniversalArmMid360SPlayEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1Mid360SUniversalArmPPORunnerCfg",
    },
)

gym.register(
    id="Unitree-G1-Velocity-Universal-Arm-Rough-MID360S",
    entry_point=f"{__name__}.robot_env:RobotEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.universal_env_cfg:RobotUniversalArmRoughMid360SEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1Mid360SUniversalArmPPORunnerCfg",
    },
)

gym.register(
    id="Unitree-G1-Velocity-Universal-Arm-Rough-MID360S-Play",
    entry_point=f"{__name__}.robot_env:RobotEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.universal_env_cfg:RobotUniversalArmRoughMid360SPlayEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1Mid360SUniversalArmPPORunnerCfg",
    },
)

gym.register(
    id="Unitree-G1-Velocity-Universal-Arm-RatGuard-MID360S",
    entry_point=f"{__name__}.robot_env:RobotEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.universal_env_cfg:RobotUniversalArmRatGuardMid360SEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1Mid360SUniversalArmPPORunnerCfg",
    },
)

gym.register(
    id="Unitree-G1-Velocity-Universal-Arm-RatGuard-MID360S-Play",
    entry_point=f"{__name__}.robot_env:RobotEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.universal_env_cfg:RobotUniversalArmRatGuardMid360SPlayEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1Mid360SUniversalArmPPORunnerCfg",
    },
)


gym.register(
    id="Unitree-G1-Velocity-Stairs-CloseEye",
    entry_point=f"{__name__}.robot_env:RobotEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.robot_env_cfg:RobotStairsEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1StairsPPORunnerCfg",
    },
)

gym.register(
    id="Unitree-G1-Velocity-Stairs-CloseEye-Play",
    entry_point=f"{__name__}.robot_env:RobotEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.robot_env_cfg:RobotStairsPlayEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1StairsPPORunnerCfg",
    },
)

gym.register(
    id="Unitree-G1-Velocity-Stairs-MID360",
    entry_point=f"{__name__}.robot_env:RobotEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.robot_env_cfg:RobotStairsMid360EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1Mid360PPORunnerCfg",
    },
)

gym.register(
    id="Unitree-G1-Velocity-Stairs-MID360-Play",
    entry_point=f"{__name__}.robot_env:RobotEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.robot_env_cfg:RobotStairsMid360PlayEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1Mid360PPORunnerCfg",
    },
)

gym.register(
    id="Unitree-G1-Velocity-Stairs-MID360S",
    entry_point=f"{__name__}.robot_env:RobotEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.robot_env_cfg:RobotStairsMid360SEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1Mid360SPPORunnerCfg",
    },
)

gym.register(
    id="Unitree-G1-Velocity-Stairs-MID360S-Play",
    entry_point=f"{__name__}.robot_env:RobotEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.robot_env_cfg:RobotStairsMid360SPlayEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1Mid360SPPORunnerCfg",
    },
)
