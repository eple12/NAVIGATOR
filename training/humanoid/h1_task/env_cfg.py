"""Humanoid (H1) training environment for NAVER Connect Robotics Cup 2026 예선.

다양한 지형 (경사로, 계단, 박스언덕, 박스미로, 평지) 위에서 통합 학습.

기반: IsaacLab `H1RoughEnvCfg` + 박스 obstacle height 범위 확장 (0.45m 박스언덕 학습).

cfg 두 종류:
  - HumanoidRoughEnvCfg  : 학생용, humanoid_rewards.py 로드
  - HumanoidOpEnvCfg     : 운영진용, humanoid_rewards_op.py 로드 (학생 영향 X)
"""

from __future__ import annotations

import shutil
from pathlib import Path

from isaaclab.utils import configclass
from isaaclab_tasks.manager_based.locomotion.velocity.config.h1.rough_env_cfg import (
    H1RoughEnvCfg,
)

from humanoid_rewards import REWARD_WEIGHTS

# 운영진용 reward 파일 bootstrap — local-only 파일.
# .gitignore 등록되어 git pull 시 안 덮어씀. 없으면 .template 에서 자동 복사.
_OP_DIR = Path(__file__).resolve().parent.parent  # training/humanoid/
_OP_PY = _OP_DIR / "humanoid_rewards_op.py"
_OP_TEMPLATE = _OP_DIR / "humanoid_rewards_op.py.template"
if not _OP_PY.exists() and _OP_TEMPLATE.exists():
    shutil.copy(_OP_TEMPLATE, _OP_PY)
    print(f"[bootstrap] humanoid_rewards_op.py 없음 → template 에서 생성: {_OP_PY}")

# 운영진용 import - 파일이 없는 환경 (학생 배포본) 에서도 import 실패 안 나게 try.
try:
    from humanoid_rewards_op import REWARD_WEIGHTS as REWARD_WEIGHTS_OP
except ImportError:
    REWARD_WEIGHTS_OP = None


def _apply_common_overrides(self, source_label: str, reward_weights: dict | None) -> None:
    """학생/운영진 공통 후처리 - reward override + terrain + command 범위."""
    # reward 가중치 적용
    if reward_weights:
        print(f"[Humanoid:{source_label}] {len(reward_weights)} reward 항목 로드")
        for name, weight in reward_weights.items():
            attr = getattr(self.rewards, name, None)
            if attr is None:
                # 항목 자체 없거나, H1RoughEnvCfg 에서 None 으로 disable 된 경우.
                # Windows CP949 콘솔 대응 - ASCII 만 사용.
                print(f"  [WARN] {name} - 비활성 또는 없음 (RewTerm 정의 X). skip")
                continue
            try:
                attr.weight = float(weight)
                print(f"  [OK] {name}.weight = {weight}")
            except AttributeError:
                print(f"  [WARN] {name} - weight 속성 없음 (잘못된 이름). skip")
    else:
        print(f"[Humanoid:{source_label}] reward 비어있음 - H1RoughEnvCfg default 사용")

    # ─── 지형 학습 (Option A: sub-terrain 분리 + proportion 조정) ──────
    # 실측 이력:
    #   (1) box width (0.5, 1.8) + num↑ → 박스 step-up 가능, 계단 자빠짐.
    #   (2) box height (0.05, 0.55) 만 확장 → 박스/계단 trade-off 여전.
    #   (3) step_height_range (0.10, 0.18) 좁힘 → 분포 끝점 robust 약화.
    #
    # 새 시도 (option A):
    #   · 박스 obstacle: height (0.15, 0.50) — finals 0.45m 중심, 작은 0.05m
    #     쓸데없는 학습 제거.
    #   · 계단 step_height: default (0.05, 0.23) wide 유지 — 분포 robust 우선.
    #   · 박스 sub_terrain proportion ↑ — 박스 step-up 노출 빈도 ↑.
    # 학습 iter 25000+ 권장.
    try:
        sub = self.scene.terrain.terrain_generator.sub_terrains
        print(f"[Humanoid:{source_label}] sub_terrains keys = {list(sub.keys())}")
        # 1) 박스류 obstacle height — finals 박스 0.45m 중심으로 좁힘
        box_overridden = []
        for key in ("boxes", "discrete_obstacles", "random_rough"):
            if key not in sub:
                continue
            cfg = sub[key]
            # box_long 단일 = 0.45m → 0.50 max 면 분포 안. 확장 안 함.
            # (이전 0.65 확장 → cube z 확인 결과 단일 박스 0.45m 라 불필요했음)
            if hasattr(cfg, "grid_height_range"):
                cfg.grid_height_range = (0.15, 0.50)
                box_overridden.append(f"{key}.grid_height")
            if hasattr(cfg, "obstacle_height_range"):
                cfg.obstacle_height_range = (0.15, 0.50)
                box_overridden.append(f"{key}.obstacle_height")
            # 박스 width 도 finals 박스 범위 (1m 정도) 고려
            if hasattr(cfg, "grid_width_range"):
                cfg.grid_width_range = (0.6, 1.5)
                box_overridden.append(f"{key}.grid_width")
            if hasattr(cfg, "obstacle_width_range"):
                cfg.obstacle_width_range = (0.6, 1.5)
                box_overridden.append(f"{key}.obstacle_width")
        if box_overridden:
            print(f"[Humanoid:{source_label}] 박스류 override: {box_overridden}")
        else:
            print(f"[Humanoid:{source_label}] 박스류 sub_terrain 없음")
        # 2) 계단 — default 유지 (wide 가 robust). step_width 만 결승 0.30 확인.
        stairs_overridden = []
        for key in ("pyramid_stairs", "pyramid_stairs_inv",
                    "stairs", "stairs_up", "stairs_down",
                    "hf_pyramid_stairs", "hf_pyramid_stairs_inv"):
            if key not in sub:
                continue
            cfg = sub[key]
            if hasattr(cfg, "step_width"):
                cfg.step_width = 0.30
                stairs_overridden.append(f"{key}.step_width=0.30")
        if stairs_overridden:
            print(f"[Humanoid:{source_label}] 계단 width override: {stairs_overridden}")
        # 3) Proportion — 박스 비중 ↑ (박스 step-up 노출 빈도 ↑)
        prop_changes = []
        for key, new_prop in (
            ("boxes", 0.30),
            ("discrete_obstacles", 0.25),
            ("random_rough", 0.10),
            ("pyramid_stairs", 0.15),
            ("pyramid_stairs_inv", 0.15),
        ):
            if key not in sub:
                continue
            cfg = sub[key]
            if hasattr(cfg, "proportion"):
                old = cfg.proportion
                cfg.proportion = new_prop
                prop_changes.append(f"{key}: {old:.2f}→{new_prop:.2f}")
        if prop_changes:
            print(f"[Humanoid:{source_label}] proportion: {prop_changes}")
    except Exception as e:
        print(f"[Humanoid:{source_label}] terrain override 실패 (무시): {e}")

    # cube 수집 task - 이동 속도 적정 범위
    self.commands.base_velocity.ranges.lin_vel_x = (-1.0, 1.5)
    self.commands.base_velocity.ranges.lin_vel_y = (-0.5, 0.5)
    self.commands.base_velocity.ranges.ang_vel_z = (-1.0, 1.0)

    # 영상 녹화용 추적 카메라 (학습은 headless라 영향 없음, 표시 전용)
    # H1 은 키가 커서(~1.8m) Go2 보다 eye 를 멀리·높게.
    self.viewer.origin_type = "asset_root"   # 로봇을 계속 따라다님
    self.viewer.asset_name = "robot"
    self.viewer.eye = (-5.0, -5.0, 3.0)      # 로봇 기준 뒤-옆 5m, 높이 3m
    self.viewer.lookat = (0.0, 0.0, 0.0)
    self.viewer.resolution = (1920, 1080)


@configclass
class HumanoidRoughEnvCfg(H1RoughEnvCfg):
    """Humanoid (H1) rough terrain velocity-tracking env - 학생용."""

    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_common_overrides(self, "student", REWARD_WEIGHTS)


@configclass
class HumanoidOpEnvCfg(H1RoughEnvCfg):
    """Humanoid (H1) - 운영진 전용. humanoid_rewards_op.py 의 reward 적용.

    학생용 HumanoidRoughEnvCfg 와 완전히 독립. terrain / command 범위 동일하지만
    reward 만 다른 파일에서 로드 → 운영진 실험 영역.

    학생 배포 시 이 클래스 + humanoid_rewards_op.py + Humanoid-Op-v0 task 모두
    제외 권장.
    """

    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_common_overrides(self, "operator", REWARD_WEIGHTS_OP)
