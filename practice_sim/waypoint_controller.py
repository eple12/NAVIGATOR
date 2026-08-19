"""Waypoint controller — LLM waypoint (x, y) → velocity command (vx, vy, wz).

학생 정책의 input observation 중 velocity_commands (3-dim, body frame)을 채움.

설계:
    - vy = 0 (학습 cfg가 lin_vel_y=(0,0) — forward only)
    - vx, wz는 학습 range 와 일치 → OOD command 방지
    - cos(yaw_err)로 자연스러운 회전 우선 (큰 yaw_err에서 vx → 0)
    - 30cm 이내 정지 (큐브 수집 반경과 동일)

Robot 별 MAX_VX 차별화:
    - H1 (humanoid):  1.0 m/s — 학습 lin_vel_x=(-1.0, 1.5) 안
    - Go2 (quadruped): 2.0 m/s — Go2 학습 (-1.5, 2.5) 활용, 속도 장점 살림
"""

from __future__ import annotations

import math
import numpy as np

from observation import quat_to_yaw


# Robot 별 MAX_VX — 학습 lin_vel_x range 안.
MAX_VX_HUMANOID  = 1.0   # H1 학습 (-1.0, 1.5) 의 lower-mid (안전)
MAX_VX_QUADRUPED = 1.6   # Go2 학습 (-1.5, 2.5) — 2.0 너무 빠르다 피드백, 1.6 로 조정
MAX_VX = MAX_VX_HUMANOID  # legacy default (robot_type 없이 호출 시)

MAX_WZ = 1.0          # 학습 range 일치 (이전 1.5는 OOD)
APPROACH_DIST = 1.0   # 이 거리부터 감속
STOP_DIST = 0.3       # 30cm 이내 정지
YAW_GAIN = 2.0


def wrap_pi(angle: float) -> float:
    a = math.fmod(angle, 2.0 * math.pi)
    if a > math.pi:
        a -= 2.0 * math.pi
    elif a < -math.pi:
        a += 2.0 * math.pi
    return a


def waypoint_to_velocity_command(
    robot_pos: np.ndarray,
    robot_quat: np.ndarray,
    waypoint,
    robot_type: str = "humanoid",
) -> np.ndarray:
    """waypoint (x, y) world → [vx, vy=0, wz] body frame command.

    robot_type: "humanoid" / "quadruped" — robot 별 MAX_VX 적용.
                Go2 는 학습 분포 (-1.5, 2.5) 활용해 더 빠른 명령 가능.
    """
    rx = float(robot_pos[0])
    ry = float(robot_pos[1])
    wx = float(waypoint[0])
    wy = float(waypoint[1])

    # Robot 별 MAX_VX 선택
    rt = (robot_type or "humanoid").lower()
    max_vx = MAX_VX_QUADRUPED if rt == "quadruped" else MAX_VX_HUMANOID

    dx = wx - rx
    dy = wy - ry
    dist = math.sqrt(dx * dx + dy * dy)

    if dist < STOP_DIST:
        return np.zeros(3, dtype=np.float32)

    robot_yaw = quat_to_yaw(np.asarray(robot_quat))
    target_yaw = math.atan2(dy, dx)
    yaw_err = wrap_pi(target_yaw - robot_yaw)

    # 회전 명령
    wz = max(-MAX_WZ, min(MAX_WZ, YAW_GAIN * yaw_err))

    # 전진 명령 — cos(yaw_err)로 자연 감속
    #   yaw_err 0°  → 1.0 (전진)
    #   yaw_err 60° → 0.5
    #   yaw_err 90° → 0.0 (회전만)
    #   yaw_err > 90° → 0.0 (양수 clamp)
    forward_factor = max(0.0, math.cos(yaw_err))
    speed_factor = min(1.0, dist / APPROACH_DIST)
    vx = max_vx * forward_factor * speed_factor

    return np.array([vx, 0.0, wz], dtype=np.float32)


if __name__ == "__main__":
    print("waypoint_controller.py 단위 테스트")
    identity_quat = np.array([1.0, 0.0, 0.0, 0.0])

    # H1 (default humanoid)
    v = waypoint_to_velocity_command(np.array([0, 0]), identity_quat, (5.0, 0.0))
    print(f"H1 정면 5m: vx={v[0]:.3f}, wz={v[2]:.3f}")
    assert abs(v[0] - MAX_VX_HUMANOID) < 0.01, f"H1 max vx 기대 {MAX_VX_HUMANOID}"

    # Go2 (quadruped) — 더 빠름
    v = waypoint_to_velocity_command(np.array([0, 0]), identity_quat, (5.0, 0.0),
                                       robot_type="quadruped")
    print(f"Go2 정면 5m: vx={v[0]:.3f}, wz={v[2]:.3f}")
    assert abs(v[0] - MAX_VX_QUADRUPED) < 0.01, f"Go2 max vx 기대 {MAX_VX_QUADRUPED}"

    v = waypoint_to_velocity_command(np.array([0, 0]), identity_quat, (0.0, 5.0))
    print(f"좌측 5m: vx={v[0]:.3f}, wz={v[2]:.3f}")
    assert v[0] < 0.05 and v[2] >= 0.99

    v = waypoint_to_velocity_command(np.array([0, 0]), identity_quat, (0.2, 0.0))
    print(f"0.2m: vx={v[0]:.3f}, wz={v[2]:.3f}")
    assert v[0] == 0 and v[2] == 0

    # 학습 range 검증
    assert MAX_WZ == 1.0, "ang_vel_z 학습 range와 일치해야"
    assert MAX_VX_HUMANOID == 1.0, "H1 lin_vel_x 학습 range 안"
    assert MAX_VX_QUADRUPED == 1.6, "Go2 lin_vel_x 학습 range 안"

    print("✅ 모든 테스트 통과")
