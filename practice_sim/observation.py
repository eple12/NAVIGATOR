"""H1 휴머노이드 observation 계산 — IsaacLab H1FlatEnvCfg/H1RoughEnvCfg 미러링.

학생들이 사용하는 contest_lab task 들 (Stage 1~1.7 Flat, Stage 2 Rough) 은
모두 IsaacLab 의 `H1FlatEnvCfg` / `H1RoughEnvCfg` 를 super 상속만 하고
reward weight 만 수정. obs/action/joint order 는 IsaacLab 표준 그대로.

Obs spec (IsaacLab velocity_env_cfg.ObservationsCfg.PolicyCfg, 순서 고정):
    base_lin_vel        (3)   base frame
    base_ang_vel        (3)   base frame
    projected_gravity   (3)   base frame (world gravity rotated to base)
    velocity_commands   (3)   [vx, vy, wz]
    joint_pos_rel       (19)  joint_pos - default_joint_pos
    joint_vel_rel       (19)  joint_vel (default joint vel = 0)
    last_action         (19)
    height_scan         (187) [Rough only]

Flat = 69, Rough = 256.

Joint 순서: USD H1 articulation 의 dof_names 자연 순서.
           학습 환경도 같은 USD 를 articulation 으로 wrap 하므로 동일.
           → IsaacLab H1_CFG.init_state regex 패턴으로 default_joint_pos 동적 빌드.

Action: target = default_joint_pos + 0.5 * policy_output
       (IsaacLab JointPositionActionCfg(scale=0.5, use_default_offset=True))
"""

from __future__ import annotations

import math
import re
import torch
import numpy as np


# IsaacLab H1_CFG.init_state.joint_pos regex 패턴.
# 학생 H1_CONTEST_CFG 는 H1_CFG.deepcopy 라 동일.
# 순서 무관 — dof_names 의 각 joint 에 첫 매칭 적용.
H1_DEFAULT_JOINT_POS_PATTERNS: list[tuple[str, float]] = [
    (r".*_hip_yaw$",        0.0),
    (r".*_hip_roll$",       0.0),
    (r".*_hip_pitch$",     -0.28),
    (r".*_knee$",           0.79),
    (r".*_ankle$",         -0.52),
    (r"^torso$",            0.0),
    (r".*_shoulder_pitch$", 0.28),
    (r".*_shoulder_roll$",  0.0),
    (r".*_shoulder_yaw$",   0.0),
    (r".*_elbow$",          0.52),
]

# IsaacLab UnitreeGo2 init_state.joint_pos 패턴 (cfg 의 값 그대로).
#   ".*L_hip_joint":         0.1
#   ".*R_hip_joint":        -0.1
#   "F[L,R]_thigh_joint":    0.8
#   "R[L,R]_thigh_joint":    1.0
#   ".*_calf_joint":        -1.5
GO2_DEFAULT_JOINT_POS_PATTERNS: list[tuple[str, float]] = [
    (r"^FL_hip_joint$",      0.1),
    (r"^RL_hip_joint$",      0.1),
    (r"^FR_hip_joint$",     -0.1),
    (r"^RR_hip_joint$",     -0.1),
    (r"^FL_thigh_joint$",    0.8),
    (r"^FR_thigh_joint$",    0.8),
    (r"^RL_thigh_joint$",    1.0),
    (r"^RR_thigh_joint$",    1.0),
    (r"^[FR][LR]_calf_joint$", -1.5),
]

ACTION_SCALE = 0.5

# Height scan grid (H1RoughEnvCfg RayCasterCfg, Stage 2 만)
# pattern_cfg = GridPatternCfg(resolution=0.1, size=[1.6, 1.0]) → 17 × 11 = 187
HEIGHT_SCAN_OFFSET = 0.5
HEIGHT_SCAN_CLIP = 1.0
HEIGHT_SCAN_GRID_X = 17
HEIGHT_SCAN_GRID_Y = 11
HEIGHT_SCAN_RESOLUTION = 0.1
HEIGHT_SCAN_TOTAL = HEIGHT_SCAN_GRID_X * HEIGHT_SCAN_GRID_Y  # 187
HEIGHT_SCAN_SIZE_X = 1.6
HEIGHT_SCAN_SIZE_Y = 1.0


# ============================================================
# default joint pos 빌더
# ============================================================

def build_default_joint_pos(dof_names: list[str], robot_type: str = "humanoid") -> np.ndarray:
    """USD dof_names 순서대로 default joint pos 빌드.

    robot_type:
      - 'humanoid' (default) : H1 패턴
      - 'quadruped'          : Go2 패턴
    매칭 안 되는 joint 는 0.0 + 경고.

    robot_type 미지정 + Go2-like dof name (FL_/FR_/RL_/RR_ prefix) 감지 시
    자동으로 quadruped 모드.
    """
    # auto-detect — robot_type 안 받았는데 Go2-like dof 면 quadruped
    if robot_type == "humanoid" and any(
        n.startswith(("FL_", "FR_", "RL_", "RR_")) for n in dof_names
    ):
        robot_type = "quadruped"

    if robot_type == "quadruped":
        patterns = GO2_DEFAULT_JOINT_POS_PATTERNS
        kind = "Go2"
    else:
        patterns = H1_DEFAULT_JOINT_POS_PATTERNS
        kind = "H1"

    out = np.zeros(len(dof_names), dtype=np.float32)
    for i, name in enumerate(dof_names):
        matched = False
        for pat, val in patterns:
            if re.fullmatch(pat, name):
                out[i] = val
                matched = True
                break
        if not matched:
            print(f"[obs] ⚠️ unknown {kind} joint {name!r} — default 0.0 사용")
    return out


# ============================================================
# Quaternion 회전
# ============================================================

def quat_rotate_inverse(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """world frame vector → body frame. q = [w, x, y, z]."""
    w, x, y, z = q[0], q[1], q[2], q[3]
    q_vec = np.array([x, y, z], dtype=np.float32)
    a = v * (2.0 * w * w - 1.0)
    b = np.cross(q_vec, v) * (2.0 * w)
    c = q_vec * (2.0 * float(np.dot(q_vec, v)))
    return a - b + c


def quat_to_yaw(q: np.ndarray) -> float:
    w, x, y, z = q[0], q[1], q[2], q[3]
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


# ============================================================
# Observation 계산
# ============================================================

def compute_h1_observation(
    base_lin_vel_w: np.ndarray,
    base_ang_vel_w: np.ndarray,
    base_quat_w: np.ndarray,
    base_pos_w: np.ndarray,
    joint_pos: np.ndarray,
    joint_vel: np.ndarray,
    default_joint_pos: np.ndarray,
    velocity_command: np.ndarray,
    last_action: np.ndarray,
    height_scan_hits: np.ndarray | None = None,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """IsaacLab H1FlatEnvCfg / H1RoughEnvCfg obs.

    height_scan_hits 가 None 이면 Flat (69-dim), 아니면 Rough (256-dim).
    """
    base_lin_vel_b = quat_rotate_inverse(base_quat_w, base_lin_vel_w)
    base_ang_vel_b = quat_rotate_inverse(base_quat_w, base_ang_vel_w)

    gravity_w = np.array([0.0, 0.0, -1.0], dtype=np.float32)
    projected_gravity_b = quat_rotate_inverse(base_quat_w, gravity_w)

    joint_pos_rel = joint_pos - default_joint_pos
    joint_vel_rel = joint_vel  # default joint vel = 0

    parts = [
        base_lin_vel_b,           # 3
        base_ang_vel_b,           # 3
        projected_gravity_b,      # 3
        velocity_command,         # 3
        joint_pos_rel,            # 19
        joint_vel_rel,            # 19
        last_action,              # 19
    ]

    if height_scan_hits is not None:
        base_z = float(base_pos_w[2])
        height_rel = base_z - height_scan_hits - HEIGHT_SCAN_OFFSET
        height_rel = np.clip(height_rel, -HEIGHT_SCAN_CLIP, HEIGHT_SCAN_CLIP)
        parts.append(height_rel)  # 187

    obs_np = np.concatenate(parts).astype(np.float32)
    return torch.from_numpy(obs_np).to(device)


def policy_output_to_joint_target(
    policy_output: np.ndarray,
    default_joint_pos: np.ndarray,
) -> np.ndarray:
    """target = default + 0.5 * action."""
    return default_joint_pos + ACTION_SCALE * policy_output


def build_height_scan_offsets() -> np.ndarray:
    """187 grid 의 base frame (x, y) offset."""
    half_x = (HEIGHT_SCAN_GRID_X - 1) * HEIGHT_SCAN_RESOLUTION / 2.0
    half_y = (HEIGHT_SCAN_GRID_Y - 1) * HEIGHT_SCAN_RESOLUTION / 2.0
    xs = np.linspace(-half_x, half_x, HEIGHT_SCAN_GRID_X)
    ys = np.linspace(-half_y, half_y, HEIGHT_SCAN_GRID_Y)
    offsets = []
    for ix in range(HEIGHT_SCAN_GRID_X):
        for iy in range(HEIGHT_SCAN_GRID_Y):
            offsets.append([xs[ix], ys[iy]])
    return np.array(offsets, dtype=np.float32)


# ============================================================
# 단위 테스트
# ============================================================

if __name__ == "__main__":
    print("=" * 60)
    print("observation.py 단위 테스트")
    print("=" * 60)

    # USD H1 의 실제 dof_names 순서 (zigzag — Isaac Sim 5.x 출력)
    dof_names = [
        "left_hip_yaw", "right_hip_yaw", "torso",
        "left_hip_roll", "right_hip_roll",
        "left_shoulder_pitch", "right_shoulder_pitch",
        "left_hip_pitch", "right_hip_pitch",
        "left_shoulder_roll", "right_shoulder_roll",
        "left_knee", "right_knee",
        "left_shoulder_yaw", "right_shoulder_yaw",
        "left_ankle", "right_ankle",
        "left_elbow", "right_elbow",
    ]
    assert len(dof_names) == 19

    default_pos = build_default_joint_pos(dof_names)
    print(f"✓ default_joint_pos: {default_pos}")
    # spot check
    assert default_pos[dof_names.index("torso")] == 0.0
    assert default_pos[dof_names.index("left_knee")] == 0.79
    assert default_pos[dof_names.index("right_ankle")] == -0.52
    assert default_pos[dof_names.index("left_shoulder_pitch")] == 0.28
    print("✓ regex 매칭 정상")

    # Flat (69-dim)
    obs_flat = compute_h1_observation(
        base_lin_vel_w=np.zeros(3, dtype=np.float32),
        base_ang_vel_w=np.zeros(3, dtype=np.float32),
        base_quat_w=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        base_pos_w=np.array([0.0, 0.0, 1.05], dtype=np.float32),
        joint_pos=default_pos.copy(),
        joint_vel=np.zeros(19, dtype=np.float32),
        default_joint_pos=default_pos,
        velocity_command=np.array([0.5, 0.0, 0.0], dtype=np.float32),
        last_action=np.zeros(19, dtype=np.float32),
        height_scan_hits=None,
    )
    assert obs_flat.shape == (69,), f"Flat obs shape: {obs_flat.shape}"
    print(f"✓ Flat obs: {obs_flat.shape}")

    # Rough (256-dim)
    obs_rough = compute_h1_observation(
        base_lin_vel_w=np.zeros(3, dtype=np.float32),
        base_ang_vel_w=np.zeros(3, dtype=np.float32),
        base_quat_w=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        base_pos_w=np.array([0.0, 0.0, 1.05], dtype=np.float32),
        joint_pos=default_pos.copy(),
        joint_vel=np.zeros(19, dtype=np.float32),
        default_joint_pos=default_pos,
        velocity_command=np.array([0.5, 0.0, 0.0], dtype=np.float32),
        last_action=np.zeros(19, dtype=np.float32),
        height_scan_hits=np.zeros(187, dtype=np.float32),
    )
    assert obs_rough.shape == (256,), f"Rough obs shape: {obs_rough.shape}"
    print(f"✓ Rough obs: {obs_rough.shape}")

    # Zero action → default pose
    target = policy_output_to_joint_target(np.zeros(19, dtype=np.float32), default_pos)
    assert np.allclose(target, default_pos)
    print(f"✓ Zero action → default pose")

    # Projected gravity at identity quat
    assert torch.allclose(obs_flat[6:9], torch.tensor([0.0, 0.0, -1.0]), atol=1e-5)
    print(f"✓ projected_gravity = [0, 0, -1] (identity quat)")

    offsets = build_height_scan_offsets()
    assert offsets.shape == (187, 2)
    print(f"✓ Height scan offsets: {offsets.shape}")

    print("\n✅ 모든 단위 테스트 통과")
