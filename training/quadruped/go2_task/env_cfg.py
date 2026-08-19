"""Quadruped (Unitree Go2) training environment for NAVER Connect Robotics Cup 2026 예선.

기반: IsaacLab `UnitreeGo2RoughEnvCfg` (rough terrain + height_scanner).
Go2 는 사족로봇 - 계단/경사 가능, 큰 박스 (≥0.2m) 등반 어려움.

cfg 두 종류:
  - QuadrupedRoughEnvCfg  : 학생용, quadruped_rewards.py 로드
  - QuadrupedOpEnvCfg     : 운영진 전용, quadruped_rewards_op.py 로드 (학생 영향 X)
"""

from __future__ import annotations

import shutil
from pathlib import Path

from isaaclab.utils import configclass
# IsaacLab 버전별 모듈 경로 차이 대응 (go2 vs unitree_go2)
try:
    from isaaclab_tasks.manager_based.locomotion.velocity.config.go2.rough_env_cfg import (
        UnitreeGo2RoughEnvCfg,
    )
except ImportError:
    try:
        from isaaclab_tasks.manager_based.locomotion.velocity.config.unitree_go2.rough_env_cfg import (
            UnitreeGo2RoughEnvCfg,
        )
    except ImportError:
        # Class 이름이 Go2RoughEnvCfg 인 경우도 대응
        from isaaclab_tasks.manager_based.locomotion.velocity.config.go2.rough_env_cfg import (
            Go2RoughEnvCfg as UnitreeGo2RoughEnvCfg,
        )

from quadruped_rewards import REWARD_WEIGHTS

# 운영진용 reward 파일 bootstrap — local-only 파일.
# .gitignore 등록되어 git pull 시 안 덮어씀. 없으면 .template 에서 자동 복사.
_OP_DIR = Path(__file__).resolve().parent.parent  # training/quadruped/
_OP_PY = _OP_DIR / "quadruped_rewards_op.py"
_OP_TEMPLATE = _OP_DIR / "quadruped_rewards_op.py.template"
if not _OP_PY.exists() and _OP_TEMPLATE.exists():
    shutil.copy(_OP_TEMPLATE, _OP_PY)
    print(f"[bootstrap] quadruped_rewards_op.py 없음 → template 에서 생성: {_OP_PY}")

# 운영진용 import - 파일 없는 환경 (학생 배포본) 에서도 import 실패 안 나게 try.
try:
    from quadruped_rewards_op import REWARD_WEIGHTS as REWARD_WEIGHTS_OP
except ImportError:
    REWARD_WEIGHTS_OP = None


def _apply_common_overrides(self, source_label: str, reward_weights: dict | None) -> None:
    """학생/운영진 공통 후처리 - reward override + terrain + command 범위."""
    if reward_weights:
        print(f"[Quadruped:{source_label}] {len(reward_weights)} reward 항목 로드")
        for name, weight in reward_weights.items():
            attr = getattr(self.rewards, name, None)
            if attr is None:
                # Windows CP949 콘솔 대응 - ASCII 만 사용.
                print(f"  [WARN] {name} - 비활성 또는 없음 (RewTerm 정의 X). skip")
                continue
            try:
                attr.weight = float(weight)
                print(f"  [OK] {name}.weight = {weight}")
            except AttributeError:
                print(f"  [WARN] {name} - weight 속성 없음 (잘못된 이름). skip")
    else:
        print(f"[Quadruped:{source_label}] reward 비어있음 - UnitreeGo2RoughEnvCfg default 사용")

    # 박스 obstacle 만 낮게 제한 (stairs/slope 는 stock 그대로 - Go2 climb 가능)
    try:
        sub = self.scene.terrain.terrain_generator.sub_terrains
        for key in ("boxes", "discrete_obstacles"):
            if key not in sub:
                continue
            cfg = sub[key]
            if hasattr(cfg, "grid_height_range"):
                cfg.grid_height_range = (0.02, 0.15)
            if hasattr(cfg, "obstacle_height_range"):
                cfg.obstacle_height_range = (0.02, 0.15)
        print(f"[Quadruped:{source_label}] terrain override - boxes ≤0.15m")
    except Exception as e:
        print(f"[Quadruped:{source_label}] terrain override 실패 (무시): {e}")

    # command 범위 — 게임 사용 범위(vx 캡 1.6, wz 캡 1.0) + 학습 가능성 기준.
    # ⚠️ 이전 (-1.5, 2.5) 는 과확장: 추종 보상이 exp(-err²/0.5²) 라 2 m/s+ 명령은
    #   보상 ≈ 0 → 학습 초기 gradient 없음 → "전진 포기 + 제자리 회전" 국소최적
    #   (실측: track_ang 만 0.55 학습, track_lin 0.13 · error_vel_xy 1.99 · terrain 0).
    #   검증된 IsaacLab Go2 기본은 (-1.0, 1.0). 게임 cap(1.6) 여유분만 남기고 축소.
    self.commands.base_velocity.ranges.lin_vel_x = (-1.0, 2.0)
    self.commands.base_velocity.ranges.lin_vel_y = (-0.6, 0.6)
    self.commands.base_velocity.ranges.ang_vel_z = (-1.0, 1.0)

    # 영상 녹화용 추적 카메라 (학습은 headless라 영향 없음, 표시 전용)
    self.viewer.origin_type = "asset_root"   # 로봇을 계속 따라다님
    self.viewer.asset_name = "robot"
    self.viewer.eye = (-4.0, -4.0, 2.5)      # 로봇 기준 뒤-옆 4m, 높이 2.5m
    self.viewer.lookat = (0.0, 0.0, 0.0)
    self.viewer.resolution = (1920, 1080)


@configclass
class QuadrupedRoughEnvCfg(UnitreeGo2RoughEnvCfg):
    """Quadruped (Go2) rough terrain - 학생용."""

    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_common_overrides(self, "student", REWARD_WEIGHTS)


@configclass
class QuadrupedOpEnvCfg(UnitreeGo2RoughEnvCfg):
    """Quadruped (Go2) - 운영진 전용. quadruped_rewards_op.py 의 reward 적용.

    학생용 QuadrupedRoughEnvCfg 와 완전히 독립. terrain / command 범위 동일하지만
    reward 만 다른 파일에서 로드 → 운영진 실험 영역.

    학생 배포 시 이 클래스 + quadruped_rewards_op.py + Quadruped-Op-v0 task 모두
    제외 권장.
    """

    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_common_overrides(self, "operator", REWARD_WEIGHTS_OP)
