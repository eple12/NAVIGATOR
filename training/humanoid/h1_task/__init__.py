"""Humanoid (H1) training package — NAVER Connect Robotics Cup 2026 예선.

Tasks:
  - Humanoid-v0     : 학생용 (humanoid_rewards.py)
  - Humanoid-Op-v0  : 운영진 전용 (humanoid_rewards_op.py) — 학생 배포 시 제외
"""

__version__ = "0.1.0"

import gymnasium as gym


gym.register(
    id="Humanoid-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:HumanoidRoughEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agent_cfg:HumanoidPPORunnerCfg",
    },
)

# 운영진 전용 task — 학생 task 와 동일한 PPO cfg + 별도 env_cfg.
# humanoid_rewards_op.py 가 없으면 env_cfg.py 에서 REWARD_WEIGHTS_OP=None 처리됨.
gym.register(
    id="Humanoid-Op-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:HumanoidOpEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agent_cfg:HumanoidPPORunnerCfg",
    },
)
