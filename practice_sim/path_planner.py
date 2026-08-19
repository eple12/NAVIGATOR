"""Middleware path planner — robot pose + target cube → 다음 waypoint 자동.

설계: LLM 은 priority_order (cube ID 순서) 만 결정. 실제 path 는 미들웨어가 계산.
- ON-HEXAGON / IN-CONTAINER cube: ramp/stairs marker → top → cube 자동 단계 진행
- ON-BOX-SMALL / GROUND cube: 직접 접근
- 플랫폼 → 플랫폼 transit: 자동 chain (현재 플랫폼 하강 → 다음 플랫폼 상승)
"""

from __future__ import annotations

import math
from typing import Optional


REACH_TOL = 1.8          # marker / top 도달 인정 거리
ON_PLATFORM_Z = 1.4      # robot pelvis z >= 1.4 면 플랫폼 위


def _dist(a, b) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


def _axis_projection(robot_xy, entry_mk, high_mk):
    """Robot 의 entry → high axis projection.

    Returns: (t_along, lateral, ux, uy, dlen_axis)
      - t_along: along-axis projection (entry=0, high=dlen_axis. 음수 가능)
      - lateral: axis 에서 직교 거리 (abs)
      - ux, uy: entry → high unit vector
      - dlen_axis: entry-high 직선 거리
    entry == high (dlen_axis < 1e-6) 면 (0, 0, 0, 0, 0) 반환.
    """
    rx, ry = robot_xy
    dlen_axis = _dist(entry_mk, high_mk)
    if dlen_axis < 1e-6:
        return (0.0, 0.0, 0.0, 0.0, 0.0)
    ux = (high_mk[0] - entry_mk[0]) / dlen_axis
    uy = (high_mk[1] - entry_mk[1]) / dlen_axis
    ex = rx - entry_mk[0]
    ey = ry - entry_mk[1]
    t_along = ex * ux + ey * uy
    lateral = abs(ex * uy - ey * ux)
    return (t_along, lateral, ux, uy, dlen_axis)


# 박스언덕(box_long) climb 은 boxlong 마커 근처에서만 가능 — 이 거리 안의 z>=0.7 큐브만
#   'ON-BOX-HIGH(박스언덕)'. (박스언덕 길이 ~5m 커버, on-box-direct 6.0m 와 동일.)
_BOXHILL_MARKER_REACH = 6.0


def categorize_cube(cube, platforms, climb_entries=None) -> str:
    """cube → 카테고리. None 이면 'NONE'.
    ⚠️ z>=0.7 라도 '박스언덕(ON-BOX-HIGH)'은 *boxlong 마커(박스언덕 진입점) 근처*일 때만.
    멀면(또는 마커 없으면) 높은 큐브라도 박스언덕이 아니라 (미로/지상의) 떠 있는 큐브 →
    ON-BOX-SMALL (지상 A* 로 XY 접근; z-gate 가 ~0.7m 위까지 허용). 안 그러면 북쪽 미로의
    높은 큐브(z>=0.7)가 멀리 떨어진 남쪽 boxlong 마커로 라우팅→헛등반·정체
    (data-driven: 하드코딩 좌표 X — 마커 위치로 판정, 2026-06-18 원칙)."""
    if cube is None:
        return "NONE"
    z = cube.z
    if z < 0.4:
        return "GROUND"
    # 플랫폼 반경 안인지 확인
    for pf in platforms:
        if _dist(pf.pos_xy, cube.pos_xy) < pf.radius + 0.5:
            if pf.name.startswith("hexagon"):
                return "ON-HEXAGON"
            if pf.name.startswith("container"):
                return "IN-CONTAINER"
    if 0.4 <= z < 0.7:
        return "ON-BOX-SMALL"
    # z >= 0.7 — 박스언덕은 boxlong 마커 근처일 때만. 멀면 지상/미로 nav 로 수집.
    if climb_entries:
        boxlong = [xy for n, xy in climb_entries.items() if n.startswith("boxlong")]
        if boxlong:
            near = min(_dist(mk, cube.pos_xy) for mk in boxlong) < _BOXHILL_MARKER_REACH
            return "ON-BOX-HIGH" if near else "ON-BOX-SMALL"
    return "ON-BOX-HIGH"   # box_long 위 또는 stacked box (마커정보 없으면 옛 동작)


def _matches_platform(climb_name: str, platform_kind: str) -> bool:
    """ramp_* → hexagon, stairs_* → container."""
    if platform_kind == "hexagon":
        return climb_name.startswith("ramp")
    if platform_kind == "container":
        return climb_name.startswith("stairs")
    return False


def _find_platform_by_kind(platforms, kind: str):
    for pf in platforms:
        if pf.name.startswith(kind):
            return pf
    return None


def _on_climb_axis(robot_xy, marker_xy, platform_xy,
                   lateral_tol: float = 2.0, overshoot: float = 1.5) -> bool:
    """robot 이 marker → platform 직선 (climb 축) 위에 있는지.

    Footprint 3m 체크는 stair 길이 (7-8m) 보다 짧아서 robot 이 mid-stair 면
    "off footprint" 로 잘못 판정. 그러면 path_planner 가 robot 을 platform 위
    로 착각해 descent chain 시도 → fall.

    축 위 판정: marker→platform 단위벡터에 robot-marker 투영.
      - 진행도 proj 가 [0, L+overshoot] 범위
      - 측면 거리 cross < lateral_tol
    이면 still on stair → ramp_up 유지.
    """
    dx, dy = platform_xy[0] - marker_xy[0], platform_xy[1] - marker_xy[1]
    L = (dx * dx + dy * dy) ** 0.5
    if L < 0.1:
        return False
    ux, uy = dx / L, dy / L
    rx_off, ry_off = robot_xy[0] - marker_xy[0], robot_xy[1] - marker_xy[1]
    proj = rx_off * ux + ry_off * uy
    cross = abs(rx_off * (-uy) + ry_off * ux)
    return -0.5 < proj < L + overshoot and cross < lateral_tol


def _past_marker_along_ascent(robot_xy, marker_xy, platform_xy, threshold: float = 0.3,
                               max_cross: float = 2.0) -> bool:
    """marker → platform 축에서 robot 이 marker 를 threshold 이상 지나갔는지.

    이전 거리 기반 임계 (d_marker > 1.0) 은 oscillation 발생:
      - 로봇이 ramp_up 으로 platform 향해 north 이동
      - 1m+ 멀어지면 다시 to_marker → 다시 marker 향해 south 이동
      - 다시 1m 가까워지면 ramp_up → ... 무한 진동

    방향 기반: marker → platform 단위 벡터에 robot-marker 벡터 투영.
    투영 > threshold 면 ascent 방향으로 진행 중 → 절대 marker 로 안 돌아감.

    ★ Cross-track gate (max_cross): robot 이 axis 옆 멀리 (>max_cross m) 떨어져
    있으면 axis 위에 없는 것이므로 past=False. 박스 미로 안에 있는 robot 이
    멀리 떨어진 ramp 의 axis 위 projection 만 보고 past=True 가 되는 버그 방지.
    """
    dx, dy = platform_xy[0] - marker_xy[0], platform_xy[1] - marker_xy[1]
    L = (dx * dx + dy * dy) ** 0.5
    if L < 1e-3:
        return False
    ux, uy = dx / L, dy / L
    rx_off, ry_off = robot_xy[0] - marker_xy[0], robot_xy[1] - marker_xy[1]
    proj = rx_off * ux + ry_off * uy
    # cross-track 측면 거리
    cross = abs(rx_off * (-uy) + ry_off * ux)
    if cross > max_cross:
        return False
    return proj > threshold


def _axis_cross_distance(robot_xy, marker_xy, platform_xy) -> float:
    """robot 이 marker→platform 축에서 측면으로 얼마나 떨어졌는지 (m).

    0 = 정확히 축 위. ramp 폭 ~1m 라면 cross > 0.5 는 ramp 옆/단상 측벽 위험.
    ramp_up phase 진입 전 이 값이 작아야 안전 (옆에서 ramp 측면 박치기 방지).
    """
    dx, dy = platform_xy[0] - marker_xy[0], platform_xy[1] - marker_xy[1]
    L = (dx * dx + dy * dy) ** 0.5
    if L < 1e-3:
        return 0.0
    ux, uy = dx / L, dy / L
    rx_off, ry_off = robot_xy[0] - marker_xy[0], robot_xy[1] - marker_xy[1]
    # axis 에 수직 unit vec: (-uy, ux)
    cross = abs(rx_off * (-uy) + ry_off * ux)
    return cross


def _climb_endpoints(climb, climb_entries, platforms=None):
    """climb → (marker_xy, top_xy). marker 없으면 None.

    top 결정 우선순위:
      1. platforms 주어지면 → 해당 climb 가 연결되는 platform center (가장 안정)
      2. platforms 없으면 → 옛 공식 (anchor 미러)
    옛 공식은 anchor 가 climb 의 중앙에 있다는 가정 — 새 맵에서 깨짐
    (예: stairs_01 anchor=(-4.01,9.41), marker=(-4.62,9.37) — 0.6m 차이뿐이라
    옛 공식의 top 은 (-3.40,9.45) 가 되어 컨테이너 반대편을 가리킴).
    """
    mk = climb_entries.get(climb.name)
    if mk is None:
        return None, None
    mx, my = mk
    # Platform-aware: top = 해당 platform 중심
    if platforms is not None:
        target_kind = "hexagon" if climb.name.startswith("ramp") else "container"
        target_pf = next((p for p in platforms if p.name.startswith(target_kind)), None)
        if target_pf is not None:
            return (mx, my), target_pf.pos_xy
    # Fallback: 옛 미러 공식 (deprecated — anchor 가 중앙일 때만 OK)
    cx, cy = climb.pos_xy
    top_x = cx + (cx - mx)
    top_y = cy + (cy - my)
    return (mx, my), (top_x, top_y)


def _nearest_climb_to_xy(xy, climbs, climb_entries, kind_filter: Optional[str] = None):
    """xy 와 marker 가 가장 가까운 climb 반환. kind_filter='hexagon' 이면 ramp 만, 'container' 면 stairs 만."""
    best = None
    best_d = float("inf")
    for c in climbs:
        if kind_filter is not None and not _matches_platform(c.name, kind_filter):
            continue
        mk = climb_entries.get(c.name)
        if mk is None:
            continue
        d = _dist(mk, xy)
        if d < best_d:
            best_d = d
            best = c
    return best


def _nearest_climb_top_to_robot(robot_xy, climbs, climb_entries, platforms=None,
                                 target_xy=None):
    """robot 에서 하강할 climb 선택.

    Sticky 우선순위 (descent 도중 climb 변경 방지):
      1. robot 이 climb axis (top↔marker) 위 → 그 climb 고정 (이미 descent 진행 중)
      2. robot 이 climb anchor 2.5m 안 → 그 climb 고정 (footprint 안)
      3. score-based (top→robot + marker→target) fallback

    이전엔 매 step score 계산으로 robot 이 stair 내려가는 중 다른 단상의 climb
    score 가 작아지면 phase 가 갑자기 바뀌어 단상 경계에서 stuck → 이 fix 로
    한번 descent 시작한 climb 으로 끝까지.
    """
    # 1. axis 위 climb 우선 (descent direction: top → marker)
    for c in climbs:
        mk, top = _climb_endpoints(c, climb_entries, platforms)
        if mk is None or top is None:
            continue
        # _on_climb_axis(robot, start, end, ...) — descent 는 top→marker 방향.
        # ⚠️ sticky 는 *실제 하강 중*(top 을 0.5m+ 지나 marker 쪽)일 때만 — top 도달 전
        #   (platform 위에 서 있음)엔 sticky 금지. 안 그러면 cube 줍고 platform 위
        #   아무 계단 정상 근처에 서면 그 계단으로 잠겨 타겟 반대로 하강(cube_7→stairs_02 버그).
        #   top 도달 전엔 step3(타겟 방향 score)가 타겟 쪽 계단 선택. 하강 시작하면 다시 sticky.
        dxm, dym = mk[0] - top[0], mk[1] - top[1]
        Lm = (dxm * dxm + dym * dym) ** 0.5
        if Lm >= 0.1:
            uxm, uym = dxm / Lm, dym / Lm
            proj = (robot_xy[0] - top[0]) * uxm + (robot_xy[1] - top[1]) * uym
            cross = abs((robot_xy[0] - top[0]) * (-uym) + (robot_xy[1] - top[1]) * uxm)
            if 0.5 < proj < Lm + 0.5 and cross < 1.2:   # top 을 0.5m+ 지나 하강 중
                return c

    # 2. footprint 안 climb 우선 (anchor 2.5m)
    on_footprint = []
    for c in climbs:
        if _dist(c.pos_xy, robot_xy) < 2.5:
            on_footprint.append(c)
    if on_footprint:
        # 그 중 가장 가까운 (보통 1개만 있을 것)
        return min(on_footprint, key=lambda c: _dist(c.pos_xy, robot_xy))

    # 3. 기존 score-based — robot 이 어떤 climb 의 위/footprint 도 아닌 평지 위
    # ★ score = d_top_robot + d_marker_target + perpendicular_penalty
    # perpendicular_penalty: robot→target 직선에서 marker 가 옆으로 벗어나면 penalty.
    # 시각적으로 "돌아서 나오는" descent 방지 (robot 진행 방향과 일치하는 climb 선택).
    best = None
    best_score = float("inf")
    rx, ry = float(robot_xy[0]), float(robot_xy[1])
    # robot → target 단위 벡터 (방향 penalty 계산용)
    ux_t = uy_t = 0.0
    if target_xy is not None:
        ax = float(target_xy[0]) - rx
        ay = float(target_xy[1]) - ry
        la = (ax * ax + ay * ay) ** 0.5
        if la > 0.1:
            ux_t, uy_t = ax / la, ay / la
    for c in climbs:
        mk, top = _climb_endpoints(c, climb_entries, platforms)
        if top is None or mk is None:
            continue
        d_top_robot = _dist(top, robot_xy)
        if target_xy is not None:
            # marker → target 거리도 포함 — descent 후 어디로 갈지
            d_marker_target = _dist(mk, target_xy)
            # perpendicular distance from robot→target line to marker
            perp_penalty = 0.0
            if ux_t != 0.0 or uy_t != 0.0:
                bx = float(mk[0]) - rx
                by = float(mk[1]) - ry
                # |b × u| = perpendicular component
                perp = abs(bx * uy_t - by * ux_t)
                perp_penalty = perp * 2.0   # weight 2.0 — 진행 방향 벗어나면 큰 penalty
            score = d_top_robot + d_marker_target + perp_penalty
        else:
            score = d_top_robot
        if score < best_score:
            best_score = score
            best = c
    return best


def _ramp_up_waypoint(robot_xy, marker_xy, platform_xy, look_ahead: float = 2.0) -> tuple:
    """ramp_up phase 의 dynamic waypoint — robot 을 marker→platform 직선에
    projection 한 후 look_ahead (m) 앞 점을 waypoint 로.

    이유: 기존엔 ramp_up waypoint = platform_center (직선 끝). robot 이 옆으로
    살짝 빠지면 stair 측면으로 진행 → 떨어짐. dynamic 방식은 robot 이 axis 에서
    이탈하면 *axis 위 새 점* 으로 끌어당김 → stair 위 유지.

    Returns: (wp_x, wp_y) — 항상 axis 위 점. robot 이 axis 끝 (platform) 가까우면
    platform_xy 그대로 반환.
    """
    mx, my = marker_xy
    px, py = platform_xy
    dx = px - mx
    dy = py - my
    L = math.sqrt(dx * dx + dy * dy)
    if L < 1e-3:
        return platform_xy
    # axis 단위벡터
    ux, uy = dx / L, dy / L
    rx, ry = robot_xy
    # robot 의 axis 위 projection 거리 (marker 기준)
    proj = (rx - mx) * ux + (ry - my) * uy
    proj = max(0.0, min(L, proj))
    # look_ahead 만큼 앞 점 (단 platform 넘어가지 않게 clamp)
    target_dist = min(L, proj + look_ahead)
    return (mx + target_dist * ux, my + target_dist * uy)


def _ascend_path(robot_xyz, climb, climb_entries, target_cube, platforms=None):
    """지상 → marker → top(platform) → cube 3단계.

    Marker = 계단 시작점 (centerline 첫 칸). USD 에서 운영자가 직접 정확한 위치 배치.
    marker → top 직선이 곧 계단 centerline 이 되어야 함 (marker 가 올바른 위치라면).
    """
    rx, ry, rz = robot_xyz
    marker, top = _climb_endpoints(climb, climb_entries, platforms)
    if marker is None:
        return target_cube.pos_xy, "ascend_fallback_no_marker"
    d_marker = _dist(marker, (rx, ry))
    d_top    = _dist(top, (rx, ry))
    tol = 1.0 if climb.name.startswith("stairs") else 1.5
    # 방향 기반 hysteresis: marker 를 지나갔으면 to_marker 로 절대 안 돌아감.
    # ★ max_cross=1.5 — robot 이 axis 옆 1.5m+ 떨어진 상태에서 우연히 axis
    # 방향 진행도 있는 케이스 past=True 잘못 판정 방지 (ramp 옆 평지에서
    # ramp_up 시도 → 측벽 박치기 버그).
    past = _past_marker_along_ascent((rx, ry), marker, top,
                                       threshold=0.3, max_cross=1.5)
    # ★ Cross-track gate — ramp 옆 0.8m+ 떨어졌고 marker 도달 안 함 → marker 우선
    cross_off_axis = _axis_cross_distance((rx, ry), marker, top)
    if d_marker > 0.8 and cross_off_axis > 0.8 and not past:
        return marker, f"to_marker[{climb.name}]"
    if d_marker > tol and not past:
        return marker, f"to_marker[{climb.name}]"
    elif d_top > tol:
        # Dynamic axis-following waypoint — robot 이 옆으로 빠져도 stair axis 위로
        # 매번 끌어당김. 기존 platform_center 직선 추종은 측면 이탈 시 stair 끝.
        wp = _ramp_up_waypoint((rx, ry), marker, top, look_ahead=2.0)
        return wp, f"ramp_up[{climb.name}]"
    else:
        return target_cube.pos_xy, f"to_cube_after_ascent[{climb.name}]"


def _ramp_down_waypoint(robot_xy, top_xy, marker_xy, look_ahead: float = 0.8) -> tuple:
    """ramp_down phase 의 dynamic waypoint — robot 을 top→marker 직선에 projection
    한 후 look_ahead 앞 점을 waypoint 로.

    이유: 기존엔 ramp_down waypoint = marker (직선 끝). robot 이 옆으로 빠지면
    (특히 사족 robot, gravity 가속으로 균형 깸) ramp 측면으로 진행 → 떨어짐.
    dynamic 방식은 robot 이 axis 에서 이탈해도 *axis 위 새 점* 으로 끌어당김.

    look_ahead 0.8m — 짧게 잡아 robot yaw 가 axis 방향과 빠르게 정렬되도록.
    (기존 1.5m 는 너무 멀어 robot 이 axis 옆으로 평행 진행하다 떨어짐)
    """
    tx, ty = top_xy
    mx, my = marker_xy
    dx = mx - tx
    dy = my - ty
    L = math.sqrt(dx * dx + dy * dy)
    if L < 1e-3:
        return marker_xy
    ux, uy = dx / L, dy / L
    rx, ry = robot_xy
    proj = (rx - tx) * ux + (ry - ty) * uy
    proj = max(0.0, min(L, proj))
    proj_ahead = min(L, proj + look_ahead)
    return (tx + proj_ahead * ux, ty + proj_ahead * uy)


def _descend_path(robot_xyz, climb, climb_entries, target_xy, platforms=None):
    """플랫폼 → top → marker → target_xy 단계.

    Hysteresis: top→marker 방향으로 robot 이 진행했으면 ramp_down 고정.
    이전 거리 기반 임계만 쓰면 top ↔ ramp_down phase 진동.
    """
    rx, ry, rz = robot_xyz
    marker, top = _climb_endpoints(climb, climb_entries, platforms)
    if marker is None:
        return target_xy, "descend_fallback_no_marker"
    d_top    = _dist(top, (rx, ry))
    d_marker = _dist(marker, (rx, ry))
    tol = 1.0 if climb.name.startswith("stairs") else 1.5
    # hysteresis: top → marker 축 (descent 방향) 에서 robot 진행도.
    # top 을 0.3m 이상 지나가면 ramp_down 고정.
    past_top = _past_marker_along_ascent((rx, ry), top, marker, 0.3)  # top→marker 방향
    # 1) platform 위 (z > 1.3) 이고 top 도달 안 했으면 top 우선
    if rz > 1.3 and d_top > 0.5 and not past_top:
        return top, f"to_top_descent[{climb.name}]"
    # 2) top 안 지났고 멀면 top
    if d_top > tol and not past_top:
        return top, f"to_top_descent[{climb.name}]"
    # 3) top 지나갔거나 가까움 → marker 방향 (dynamic axis-following)
    if d_marker > tol:
        wp = _ramp_down_waypoint((rx, ry), top, marker, look_ahead=0.8)
        return wp, f"ramp_down[{climb.name}]"
    # 4) marker 도달 → ground target
    return target_xy, f"to_target_after_descent[{climb.name}]"


def _on_descent_axis(robot_xyz, climbs, climb_entries, platforms):
    """robot 이 descent climb (top→marker 방향) axis 위 + descent 진행 중 → 그 climb 반환.

    Hysteresis 용 — cube 수집 후 새 target 계산 시 robot z 가 떨어지면 path_planner
    가 'ground 인식 → direct path' 로 빠지는 문제 fix. ramp_down 끝까지 유지.

    중요: ramp_up 과 ramp_down *방향 구분 필수*. 둘 다 같은 axis 위에 있음.
    → top→marker 방향으로 *top 을 0.5m+ 지났는지* (past_top_along_descent) 확인.
      ramp_up 시작 또는 진행 중이면 *top 근처 또는 top 미도달* → descent 활성 X.
      ramp_down 진행 중이면 *top 지나서 marker 쪽* → descent 활성 ✓.

    조건:
      1. z > 0.2m (ramp 위)
      2. axis lateral_tol 1.0m 안
      3. top 지난 후 marker 방향으로 0.5m+ 진행 (★ descent 방향 검증)
      4. marker 1.0m+ 안 도달 (아직 descent 끝 X)
    """
    rx, ry, rz = float(robot_xyz[0]), float(robot_xyz[1]), float(robot_xyz[2])
    if rz < 0.2:  # ground 가까이 — descent 사실상 완료
        return None
    for c in climbs:
        mk, top = _climb_endpoints(c, climb_entries, platforms)
        if not mk or not top:
            continue
        # axis 위 (lateral_tol 1.0m)
        if not _on_climb_axis((rx, ry), top, mk, lateral_tol=1.0, overshoot=0.5):
            continue
        # ★ descent 방향 검증 — top→marker 축에서 top 을 0.5m+ 지나감
        # (ramp_up 중이면 top 못 지났음 → False → descent 활성 X)
        if not _past_marker_along_ascent((rx, ry), top, mk, threshold=0.5, max_cross=1.0):
            continue
        d_marker = _dist(mk, (rx, ry))
        if d_marker <= 1.0:  # marker 도달 = descent 완료
            continue
        return c
    return None


def compute_waypoint(robot_xyz, target_cube, climb_entries: dict, climbs: list, platforms: list,
                     last_phase: Optional[str] = None) -> tuple:
    """target cube 까지 자동으로 다음 단계 waypoint 결정.

    Args:
        robot_xyz: (x, y, z) — z 는 robot pelvis (standing ~1.05, 0.5m 플랫폼 위 ~1.55).
        target_cube: Cube object 또는 None.
        climb_entries: {climb_name: (mx, my)}.
        climbs: kind='climb' obstacle list.
        platforms: kind='platform' obstacle list.
        last_phase: 직전 호출의 phase 결과. state-aware hysteresis 용 —
                    "ramp_up[X]" 진행 중이면 top 도달까지 유지.
                    "ramp_down[X]" 진행 중이면 marker 도달까지 유지.

    Returns:
        (waypoint_xy, phase_label)
        waypoint_xy = None 이면 정지.
    """
    if target_cube is None:
        return None, "no_target"

    rx, ry, rz = float(robot_xyz[0]), float(robot_xyz[1]), float(robot_xyz[2])

    # ★ State-aware hysteresis — last_phase 가 ramp_up/ramp_down 진행 중이면
    # 끝까지 유지. 부작용 방지 — last_phase 명시적 검증 (state 기반):
    #   - ramp_up: top 도달 (d_top < 0.5) 또는 axis 이탈 (lateral > 1.2) 시 종료
    #   - ramp_down: marker 도달 (d_marker < 1.0) 또는 axis 이탈 시 종료
    if last_phase:
        import re as _re
        _m = _re.match(r'^(ramp_up|ramp_down)\[(\w+)\]$', last_phase)
        if _m:
            last_kind, climb_name = _m.group(1), _m.group(2)
            the_climb = next((c for c in climbs if c.name == climb_name), None)
            if the_climb is not None:
                mk, top = _climb_endpoints(the_climb, climb_entries, platforms)
                if mk and top:
                    d_top = _dist(top, (rx, ry))
                    d_marker = _dist(mk, (rx, ry))
                    if last_kind == "ramp_up":
                        # axis 위 (marker→top 방향) + top 미도달 → 계속
                        on_axis = _on_climb_axis((rx, ry), mk, top, lateral_tol=1.2, overshoot=0.5)
                        if on_axis and d_top > 0.5:
                            wp = _ramp_up_waypoint((rx, ry), mk, top, look_ahead=2.0)
                            return wp, f"ramp_up[{climb_name}]"
                    else:  # ramp_down
                        # axis 위 (top→marker 방향) + marker 미도달 → 계속
                        on_axis = _on_climb_axis((rx, ry), top, mk, lateral_tol=1.2, overshoot=0.5)
                        if on_axis and d_marker > 1.0:
                            wp = _ramp_down_waypoint((rx, ry), top, mk, look_ahead=0.8)
                            return wp, f"ramp_down[{climb_name}]"

    on_platform = rz >= ON_PLATFORM_Z
    cat = categorize_cube(target_cube, platforms, climb_entries)

    # ★ 박스언덕 하산 가드 (2026-06-01): robot 가 박스언덕 위 (rz>1.30) 인데
    #   타겟이 단상/컨테이너 (ON-HEXAGON/IN-CONTAINER) 면 → 먼저 가까운 boxlong
    #   marker 로 내려옴. 기존 box_descent 는 GROUND/ON-BOX-SMALL 만 처리해서,
    #   박스언덕 위 robot 이 단상으로 갈 때 하산 로직 없이 ground 직선 path 따라가다
    #   박스 가장자리로 걸어나가 추락 (cube_9 후 cube_4 가다 넘어짐).
    #   - 단, robot 이 실제 *단상/컨테이너 위* (platform 반경 안) 면 제외 (정상 climb).
    #   - boxlong marker 4m 안일 때만 (박스언덕 위 확인, hexagon 위 오작동 방지).
    if rz > 1.30 and cat in ("ON-HEXAGON", "IN-CONTAINER"):
        on_pf = any(_dist(pf.pos_xy, (rx, ry)) < pf.radius + 0.6 for pf in platforms)
        bm = [(n, xy) for n, xy in (climb_entries or {}).items()
              if n.startswith("boxlong")]
        if bm and not on_pf:
            bm_by_robot = sorted(bm, key=lambda nm: _dist(nm[1], (rx, ry)))
            descent_name, descent_mk = bm_by_robot[0]
            d_mk = _dist(descent_mk, (rx, ry))
            if 1.0 < d_mk < 4.0:   # 박스언덕 근처 + marker 미도달 → 하산
                return descent_mk, f"box_descent[{descent_name}]"

    # --- Case 1: 평지 cube (GROUND, ON-BOX-SMALL, ON-BOX-HIGH) ---
    if cat in ("GROUND", "ON-BOX-SMALL", "ON-BOX-HIGH"):
        if not on_platform:
            # ★ box_descent — robot 가 박스언덕 위 (rz>1.30) + target 이 박스언덕
            # cube 가 아니면 (GROUND / ON-BOX-SMALL 미로 / 단독박스) →
            # 박스 끝 가장자리 (target 과 가까운 boxlong marker) 로 먼저 내려옴.
            # 직선 path 는 hexagon ramp 가로지르다 자빠짐.
            if cat in ("GROUND", "ON-BOX-SMALL") and rz > 1.30:
                bm = [(n, xy) for n, xy in (climb_entries or {}).items()
                      if n.startswith("boxlong")]
                if bm:
                    # target 과 가까운 boxlong marker = 박스 끝 descent point
                    bm_by_target = sorted(bm, key=lambda nm: _dist(nm[1], target_cube.pos_xy))
                    descent_name, descent_mk = bm_by_target[0]
                    if _dist(descent_mk, (rx, ry)) > 1.0:
                        return descent_mk, f"box_descent[{descent_name}]"
                    # marker 도달 → 일반 direct path (지면 진입 완료)
            # ON-BOX-HIGH — 박스언덕 등반. boxlong marker 가 2개면 2단 경로:
            #   robot → low_marker (cube 에서 먼 쪽, 진입) → high_marker (cube 쪽 정상)
            #   → cube. 1개면 옛 동작 (단일 marker → cube).
            # hysteresis: low_marker 를 low→high 축에서 0.3m 지나갔으면 절대 안 돌아감.
            if cat == "ON-BOX-HIGH":
                # ★ robot 가 이미 박스언덕 위 (pelvis z > 1.30) → 큐브로 직진.
                # H1 standing: 지면 ~1.05, 박스 위 (0.40) ~1.45.
                # ★ 2026-05-31: 2.5m → 6.0m 복원. marker (boxlong_*) 는 박스 *서쪽
                #   바닥 진입점* 이라, 박스 위 robot 을 box_traverse/box_axis_align 로
                #   marker 에 보내면 서쪽 가장자리로 걸어 내려감 → 재climb (ping-pong).
                #   박스 위 plane 은 solid (invisible collision plane) 라 큐브로 직진이
                #   안전. momentum 가장자리 추락은 post_collect 2단계 freeze 가 잡음.
                #   6m = 박스언덕 길이 (~5m) 커버, 미로 small box (>6m) false-trigger 제외.
                if rz > 1.30 and _dist((rx, ry), target_cube.pos_xy) < 6.0:
                    # ★ 2026-05-31 (B): 박스 위에서 cube 의 x 축 (세로 통로) 으로 먼저
                    #   정렬. climb lunge 로 robot 이 가장자리 (cube_x 에서 lateral>0.6)
                    #   로 밀리면, cube 로 직진 시 대각선 → 가장자리 추락. 먼저
                    #   (cube_x, robot_y) 로 횡이동해 통로 중앙 복귀 후 직진.
                    if abs(rx - target_cube.pos_xy[0]) > 0.6:
                        return (target_cube.pos_xy[0], ry), f"box_axis_align[on-box]"
                    return target_cube.pos_xy, f"box_climb[on-box-direct]"
                bm = [(n, xy) for n, xy in (climb_entries or {}).items()
                      if n.startswith("boxlong")]
                if len(bm) >= 2:
                    # ★ robot 에서 가까운 marker = entry (진입점),
                    #    cube 에서 가까운 marker = high (정상).
                    # entry == high 면 traverse 불필요. 다르면 entry → high 순.
                    bm_by_robot = sorted(bm, key=lambda nm: _dist(nm[1], (rx, ry)))
                    entry_name, entry_mk = bm_by_robot[0]
                    bm_by_cube = sorted(bm, key=lambda nm: _dist(nm[1], target_cube.pos_xy))
                    high_name, high_mk = bm_by_cube[0]

                    # ★ Robot 박스 아래 (rz<1.30) → climb 시도 단계.
                    #   box_traverse / box_climb 는 절대 안 함 (ground 위에서 호출 시
                    #   박스 옆벽에 박치기 → detour 루프).
                    #   - marker 멀리 (>1.5m) OR 축 lateral 큰 (>0.6m) → to_marker
                    #     (정상 접근 — A* 가 박스 우회)
                    #   - marker 근접 + 축 정렬 → marker 너머 push waypoint
                    #     (전진 명령 유지 → policy 가 박스에 부딪치며 step-up 시도)
                    # ★ Hysteresis (2026-05-28): robot 가 entry→high 축 따라 0.5m 이상
                    #   진행한 후엔 entry 를 high marker 로 전환. 다시 entry 로 끌어내려
                    #   ping-pong 방지 (push 후 d_entry=1.5m → 임계값 toggle 문제).
                    if rz < 1.30:
                        # ★ 2026-06-06: entry≠high (cube 가 먼 쪽 marker) → cube 자기
                        #   marker(high)로 *직접* 접근. 이전엔 robot 가까운 marker(entry)를
                        #   먼저 가서, 리스폰(남쪽 spawn) 후 cube_9(북) 타겟인데 남쪽
                        #   boxlong_01 로 갔다가 북쪽 boxlong_02 로 재라우팅 → "첫 마커서
                        #   한참 망설이다 두 번째로" (사용자 관측). cube 의 marker 로 바로
                        #   가면 on-top 긴 traverse(~8m, 가장자리 추락 위험) 없이 그 자리서
                        #   climb → 안정적 (2026-06-01 "cube_9 는 바닥서 새 접근" 의도와 일치).
                        #   climb 메커니즘(push 3.5, rz 2단 vx) 불변 — 진입 marker 만 바뀜.
                        #   이전 t_along>0.5 hysteresis + rx>entry+0.8 override 를 포섭/대체
                        #   (rx override 는 임계 근처 flicker: robot 접근하며 rx 줄면 off).
                        if entry_name != high_name:
                            entry_name, entry_mk = high_name, high_mk
                        d_entry_now = _dist(entry_mk, (rx, ry))
                        # ★ ping-pong 방지 (2026-05-29 ~ 2026-05-31 2차 정정):
                        #   committed = "마커 도착해서 축 위에서 push 중" 일 때만 True
                        #   → push target (entry+1.5m) 도달 시 d_entry≈1.5 toggle 차단.
                        #   조건 3개 모두: d_entry<2.5 + tc>0.3 (cube 쪽 진행) +
                        #   lateral<0.6 (entry→cube 축 정렬).
                        #   ★ lateral 조건 필수: 없으면 마커 *남쪽에서 비스듬히* 접근하는
                        #     robot (cube 동쪽이라 tc>0.3 이지만 lateral 2m+) 도 committed
                        #     → 마커 안 거치고 박스에 corner-cut 진입 → climb 실패/넘어짐.
                        #     마커 도착해 축에 정렬된 (lateral 작은) robot 만 push 유지.
                        committed_climb = False
                        if entry_name == high_name and d_entry_now < 2.5:
                            tc, lat_c, _, _, _ = _axis_projection(
                                (rx, ry), entry_mk, target_cube.pos_xy)
                            committed_climb = (tc > 0.3 and lat_c < 0.6)
                        if d_entry_now > 1.5 and not committed_climb:
                            return entry_mk, f"to_marker[{entry_name}]"
                        # marker 근접 — push 방향 결정.
                        # 방향: entry != high 면 high marker 향, 같으면 cube 향.
                        if entry_name != high_name:
                            dirx = high_mk[0] - entry_mk[0]
                            diry = high_mk[1] - entry_mk[1]
                        else:
                            dirx = target_cube.pos_xy[0] - entry_mk[0]
                            diry = target_cube.pos_xy[1] - entry_mk[1]
                        dlen = (dirx * dirx + diry * diry) ** 0.5
                        if dlen > 1e-6:
                            ux, uy = dirx / dlen, diry / dlen
                            # Robot 의 축 lateral offset — robot 가 entry → high
                            # 축에서 얼마나 옆으로 벗어났는지.
                            # 큰 lateral 에서 push 하면 박스 가로질러야 → climb 실패.
                            # 0.6m 초과 → 일단 entry marker 로 정확 진입.
                            # (단, 이미 cube 향해 진행 중이면 toggle 방지 위해 push 유지)
                            ex, ey = rx - entry_mk[0], ry - entry_mk[1]
                            # cross product magnitude = lateral 거리 (signed → abs)
                            lateral = abs(ex * uy - ey * ux)
                            if lateral > 0.6 and not committed_climb:
                                return entry_mk, f"to_marker[{entry_name}]"
                            # ★ push 3.5m (2026-06-02: 1.5→3.5, 단 앞 감속 제거).
                            #   "다리는 드는데 앞으로 잘 못가" — 1.5m push 는 controller 가
                            #   목표 1.0m 안서 감속(speed_factor=dist/1.0)해 *단 앞에서
                            #   vx→0* → 다리는 드나(저속) 몸을 *앞으로 못 밀어* 정체.
                            #   ⚠️ 정정: leg-lift 트리거는 "정지"가 아니라 *저속(cap 0.15)
                            #   자체* — 단에서 vx 는 push 1.5/3.5 둘 다 ~0.15(cap 지배)로
                            #   동일하게 다리 듦. 차이는 그 *다음*: 3.5m 면 감속 없이 0.15
                            #   가 유지돼 다리 들고 *앞으로 전진* → 단 위로 올라탐 (사용자:
                            #   "다리들고 앞으로 가면 성공"). rz≥1.15 상승 국면 0.5 도 감속
                            #   안 받아 full → 몸 push up. overshoot 는 감수.
                            push_x = entry_mk[0] + ux * 3.5
                            push_y = entry_mk[1] + uy * 3.5
                            return (push_x, push_y), f"box_climb_attempt[{entry_name}]"
                        return entry_mk, f"to_marker[{entry_name}]"

                    # ─ 여기부터 rz > 1.30 보장 (박스 위 standing) ─
                    # ★ 박스 위 axis 정렬 (2026-05-28): cube 수집 후 robot 가 박스
                    #   가장자리 (axis lateral > 0.5m) 에 있고 box_traverse 필요할 때,
                    #   먼저 axis 로 정렬 → 박스 가운데 안전 path → 그 후 traverse.
                    #   증상: cube_8 수집 후 (10.1, 4.8) 에서 (8.8, 9.9) 직진 → 동쪽
                    #   가장자리 추락 → marker_01 으로 다시 떨어짐 → re-climb.
                    if entry_name != high_name:
                        t_along_box, lateral_box, ux_a, uy_a, dlen_axis = \
                            _axis_projection((rx, ry), entry_mk, high_mk)
                        if dlen_axis > 1e-6 and lateral_box > 0.5:
                            # along-axis projection 을 [0, dlen_axis] clamp → axis 좌표
                            t_clamped = max(0.0, min(dlen_axis, t_along_box))
                            axis_x = entry_mk[0] + t_clamped * ux_a
                            axis_y = entry_mk[1] + t_clamped * uy_a
                            return (axis_x, axis_y), \
                                f"box_axis_align[{entry_name}->{high_name}]"
                    d_entry = _dist(entry_mk, (rx, ry))
                    d_high  = _dist(high_mk, (rx, ry))
                    # entry==high → 직접 cube (이미 cube 쪽 marker 위)
                    if entry_name == high_name:
                        return target_cube.pos_xy, f"box_climb[{high_name}]"
                    # entry != high → 박스 위 traverse to high marker
                    if d_high > 1.0:
                        return high_mk, f"box_traverse[{entry_name}->{high_name}]"
                    # high 도달 → cube 로 (정책 자력 final climb)
                    return target_cube.pos_xy, f"box_climb[{high_name}]"
                elif len(bm) == 1:
                    # 1-marker fallback (옛 동작)
                    name, mk = bm[0]
                    if _dist(mk, (rx, ry)) > 1.0:
                        return mk, f"to_marker[{name}]"
                    return target_cube.pos_xy, f"box_climb[{name}]"
            # 기본: 직접
            return target_cube.pos_xy, f"direct[{cat}]"
        # robot 플랫폼 위 + target 평지 → 가까운 climb 으로 하강 chain
        climb = _nearest_climb_top_to_robot((rx, ry), climbs, climb_entries, platforms, target_xy=target_cube.pos_xy)
        if climb is None:
            return target_cube.pos_xy, "descend_fallback"
        return _descend_path((rx, ry, rz), climb, climb_entries, target_cube.pos_xy, platforms)

    # --- Case 2: ON-HEXAGON cube → ramp 경유 ---
    if cat == "ON-HEXAGON":
        target_pf_kind = "hexagon"
        relevant_climbs = [c for c in climbs
                           if _matches_platform(c.name, target_pf_kind)
                           and c.name in climb_entries]
        if not relevant_climbs:
            return target_cube.pos_xy, "no_ramp"
        def _hex_cost(c):
            mk, tp = _climb_endpoints(c, climb_entries, platforms)
            return _dist(mk, (rx, ry)) + _dist(tp, target_cube.pos_xy)
        best = min(relevant_climbs, key=_hex_cost)
        pf = _find_platform_by_kind(platforms, target_pf_kind)
        # 🔑 robot 이 best climb footprint (2.5m) 안 → 무조건 top 방향 (climbing 진행).
        # 단, hexagon 중심 가까이 도달했으면 cube 로 직접.
        # footprint 3.0m — ramp/stairs 길이 ~4.5m 이므로 중심 3m 안이면 climb 안.
        marker = climb_entries.get(best.name)
        # on_best_footprint: anchor 3m 안 OR marker→platform 축 위 (climb 길이 보강)
        on_axis = pf is not None and marker is not None and \
                  _on_climb_axis((rx, ry), marker, pf.pos_xy)
        on_best_footprint = _dist(best.pos_xy, (rx, ry)) < 3.0 or on_axis
        if on_best_footprint:
            if pf is not None and _dist((rx, ry), pf.pos_xy) < pf.radius + 0.5:
                return target_cube.pos_xy, f"to_cube_after_ascent[{best.name}]"
            # 방향 기반 hysteresis — max_cross=1.0 명시 (default 2.0 은 ramp 옆 1.5m
            # 떨어진 robot 도 past=True 로 잘못 판정 → cross gate 무효화 버그).
            past = pf is not None and marker is not None and \
                   _past_marker_along_ascent((rx, ry), marker, pf.pos_xy,
                                              threshold=0.3, max_cross=1.0)
            # ★ Cross-track gate — ramp 옆에서 측벽 박치기 방지.
            # robot 이 axis 옆 0.6m+ 이탈한 채 ramp_up 으로 가면 ramp 측면/단상
            # 벽에 박혀 climb-stuck. marker 정렬 후 ramp_up 시작해야 안전.
            cross_off_axis = 0.0
            if pf is not None and marker is not None:
                cross_off_axis = _axis_cross_distance((rx, ry), marker, pf.pos_xy)
            if (pf is not None and marker is not None and
                    rz < ON_PLATFORM_Z and not past and cross_off_axis > 0.6):
                return marker, f"to_marker[{best.name}]"
            if (rz < ON_PLATFORM_Z and marker is not None and
                    _dist(marker, (rx, ry)) > 1.0 and not past):
                return marker, f"to_marker[{best.name}]"
            # Dynamic axis-following waypoint (D 옵션) — marker→platform 직선 위
            # robot projection + look_ahead 2m. 측면 이탈 시 자동 복귀.
            if pf is not None and marker is not None:
                wp = _ramp_up_waypoint((rx, ry), marker, pf.pos_xy, look_ahead=2.0)
                return wp, f"ramp_up[{best.name}]"
            _, top = _climb_endpoints(best, climb_entries, platforms)
            if marker is not None and top is not None:
                wp = _ramp_up_waypoint((rx, ry), marker, top, look_ahead=2.0)
                return wp, f"ramp_up[{best.name}]"
            return top, f"ramp_up[{best.name}]"
        if not on_platform:
            return _ascend_path((rx, ry, rz), best, climb_entries, target_cube, platforms)
        if pf is not None and _dist((rx, ry), pf.pos_xy) < pf.radius + 1.5:
            return target_cube.pos_xy, "on_hexagon_to_cube"
        # 다른 플랫폼 위 → 하강 chain
        descent_climb = _nearest_climb_top_to_robot((rx, ry), climbs, climb_entries, platforms, target_xy=target_cube.pos_xy)
        if descent_climb is not None:
            descent_marker, _ = _climb_endpoints(descent_climb, climb_entries, platforms)
            return _descend_path((rx, ry, rz), descent_climb, climb_entries, descent_marker or target_cube.pos_xy, platforms)
        return target_cube.pos_xy, "transit_fallback"

    # --- Case 3: IN-CONTAINER cube → stairs 경유 ---
    if cat == "IN-CONTAINER":
        target_pf_kind = "container"
        relevant_climbs = [c for c in climbs
                           if _matches_platform(c.name, target_pf_kind)
                           and c.name in climb_entries]
        if not relevant_climbs:
            return target_cube.pos_xy, "no_stairs"
        def _ctn_cost(c):
            mk, tp = _climb_endpoints(c, climb_entries, platforms)
            return _dist(mk, (rx, ry)) + _dist(tp, target_cube.pos_xy)
        best = min(relevant_climbs, key=_ctn_cost)
        pf = _find_platform_by_kind(platforms, target_pf_kind)
        # 🔑 stairs footprint (2.5m) 안 → 무조건 top 방향. container 도달 시 cube 로.
        # footprint 3.0m — ramp/stairs 길이 ~4.5m 이므로 중심 3m 안이면 climb 안.
        marker = climb_entries.get(best.name)
        # on_best_footprint: anchor 3m OR marker→platform 축 위 (climb 길이 보강)
        on_axis = pf is not None and marker is not None and \
                  _on_climb_axis((rx, ry), marker, pf.pos_xy)
        on_best_footprint = _dist(best.pos_xy, (rx, ry)) < 3.0 or on_axis
        if on_best_footprint:
            if pf is not None and _dist((rx, ry), pf.pos_xy) < pf.radius + 0.5:
                return target_cube.pos_xy, f"to_cube_after_ascent[{best.name}]"
            # 방향 기반 hysteresis — max_cross=1.0 (default 2.0 은 너무 관대)
            past = pf is not None and marker is not None and \
                   _past_marker_along_ascent((rx, ry), marker, pf.pos_xy,
                                              threshold=0.3, max_cross=1.0)
            # ★ Cross-track gate — stair 옆에서 측벽 박치기 방지.
            cross_off_axis = 0.0
            if pf is not None and marker is not None:
                cross_off_axis = _axis_cross_distance((rx, ry), marker, pf.pos_xy)
            if (pf is not None and marker is not None and
                    rz < ON_PLATFORM_Z and not past and cross_off_axis > 0.6):
                return marker, f"to_marker[{best.name}]"
            if (rz < ON_PLATFORM_Z and marker is not None and
                    _dist(marker, (rx, ry)) > 1.0 and not past):
                return marker, f"to_marker[{best.name}]"
            # Dynamic axis-following waypoint (D 옵션) — marker→platform 직선 위
            # robot projection + look_ahead 2m. 측면 이탈 시 자동 복귀.
            if pf is not None and marker is not None:
                wp = _ramp_up_waypoint((rx, ry), marker, pf.pos_xy, look_ahead=2.0)
                return wp, f"ramp_up[{best.name}]"
            _, top = _climb_endpoints(best, climb_entries, platforms)
            if marker is not None and top is not None:
                wp = _ramp_up_waypoint((rx, ry), marker, top, look_ahead=2.0)
                return wp, f"ramp_up[{best.name}]"
            return top, f"ramp_up[{best.name}]"
        if not on_platform:
            return _ascend_path((rx, ry, rz), best, climb_entries, target_cube, platforms)
        if pf is not None and _dist((rx, ry), pf.pos_xy) < pf.radius + 1.5:
            return target_cube.pos_xy, "in_container_to_cube"
        # 다른 플랫폼 (단상) 위 → 하강 chain
        descent_climb = _nearest_climb_top_to_robot((rx, ry), climbs, climb_entries, platforms, target_xy=target_cube.pos_xy)
        if descent_climb is not None:
            descent_marker, _ = _climb_endpoints(descent_climb, climb_entries, platforms)
            return _descend_path((rx, ry, rz), descent_climb, climb_entries, descent_marker or target_cube.pos_xy, platforms)
        return target_cube.pos_xy, "transit_fallback"

    # Default fallback
    return target_cube.pos_xy, "fallback"


# ─────────────────────────────────────────────────────────────────────────
#  PathRouter — A* 기반 wrapper. 장애물 우회 path 자동.
# ─────────────────────────────────────────────────────────────────────────

def _densify_path(path: list, max_step: float = 2.0) -> list:
    """Smoothed A* path → 균등 dense waypoint. 각 segment 를 max_step 간격으로 쪼개기.
    자율주행처럼 wp 별 추종 → robot 이 경로 잘 따라감.
    """
    import math
    if len(path) < 2:
        return list(path)
    out = [path[0]]
    for i in range(1, len(path)):
        ax, ay = path[i-1]
        bx, by = path[i]
        dx, dy = bx - ax, by - ay
        d = math.sqrt(dx*dx + dy*dy)
        n = max(1, int(d / max_step))
        for k in range(1, n+1):
            t = k / n
            out.append((ax + dx*t, ay + dy*t))
    return out


class PathRouter:
    """compute_waypoint 결과를 받아 ground 이동 시 A* path 적용.

    - climb 단계 (ramp_up, ramp_down, on_X_to_cube 등): A* 안 씀 (이미 marker 라우팅)
    - ground 단계 (direct, to_marker): A* 로 장애물 (단상, 컨테이너, 박스) 우회
    """

    def __init__(self, climbs: list, platforms: list, blocks: list, climb_entries: dict,
                 robot_type: str = "humanoid"):
        from grid_nav import GridAStar
        self.climbs = climbs
        self.platforms = platforms
        self.blocks = blocks
        self.climb_entries = climb_entries
        self.robot_type = (robot_type or "humanoid").lower()
        # Robot 별 box inflate radius — 안전 마진. H1/Go2 경로 분리.
        #   H1 (이족, 좁음 ~0.16 half-width): box.radius + 0.3.
        #   Go2 (사족, 몸통 길음 ~0.33 half-length): box.radius + 0.5.
        # ★ 2026-05-31: Go2 0.35 → 0.5. inflate 0.35 면 경로가 박스 표면 0.35m
        #   인데 Go2 몸통이 0.33m 까지 뻗어 실질 간격 ~0.02m (브러싱). 0.5 로
        #   올려 긴 몸통 여유 ~0.17m 확보 → 미로에서 박스 덜 스침. A* 가 넓은
        #   통로 우선 (= H1 과 다른 경로). 통로 너무 좁아 A* 실패 시 goal 직진
        #   fallback (grid_nav find_path []→ next_waypoint goal 직접) → 끼임 X.
        self._box_inflate = 0.5 if self.robot_type == "quadruped" else 0.3
        # 그리드 범위 — obstacle 분포로부터 자동 계산 (red 팀 +50 X 오프셋 자동 대응).
        all_obs = list(platforms) + list(blocks) + list(climbs)
        if all_obs:
            xs = [o.pos_xy[0] for o in all_obs]
            ys = [o.pos_xy[1] for o in all_obs]
            cx_world = (min(xs) + max(xs)) / 2
            cy_world = (min(ys) + max(ys)) / 2
        else:
            cx_world, cy_world = 0.0, 0.0
        # 30m × 30m 정사각 그리드, 장애물 중심을 기준으로
        half = 15.0
        self.nav = GridAStar(cell_size=0.25,
                             x_range=(cx_world - half, cx_world + half),
                             y_range=(cy_world - half, cy_world + half))
        self.nav.mark_outer_boundary(inner_half=13.0)   # 그리드 중심 기준 외벽 차단
        print(f"[PathRouter] grid center=({cx_world:.1f},{cy_world:.1f}) "
              f"range x=[{cx_world-half:.1f},{cx_world+half:.1f}]")
        # platform (hexagon/container) inflate ↑ — 단상 / 그 옆 ramp/stairs 영역
        # 모두 회피.  ramp 가로질러 가다 자빠지는 문제 fix.
        # (이전 +1.5 → +2.0).  단상 등반 시엔 marker 가 mark_free 되므로 영향 X.
        for pf in platforms:
            self.nav.mark_blocked(pf.pos_xy[0], pf.pos_xy[1], pf.radius + 2.0)
        for b in blocks:
            self.nav.mark_blocked(b.pos_xy[0], b.pos_xy[1], b.radius + self._box_inflate)
        for c in climbs:
            # cell_size 0.25:
            #   ramp marker dist²=82 → r_cells ≤ 9 (r ≤ 2.24) 안전
            #   stairs marker dist²=64 → r_cells ≤ 7 (r ≤ 1.74) 안전
            br = 2.24 if c.name.startswith("ramp") else 1.5
            self.nav.mark_blocked(c.pos_xy[0], c.pos_xy[1], br)
        # ★ ramp / stairs 도 axis 따라 segment block 추가 — anchor circle 만으론
        # 길쭉한 mesh 의 일부 (예: ramp 끝 marker 쪽) 가 block 밖이라 robot 이
        # 거기 들어가 발을 디딤 → climb 안 하려는데 비탈 위에서 머뭇거림.
        # 단, marker 자체는 mark_free 가 다시 풀어줘서 path 접근 가능.
        for c in climbs:
            mk_xy = (climb_entries or {}).get(c.name)
            # platform 위치 추정 — climb 이름의 platform 종류 찾기
            pf_kind = None
            if c.name.startswith("stairs"):
                pf_kind = "container"
            elif c.name.startswith("ramp"):
                pf_kind = "hexagon"
            if mk_xy is None or pf_kind is None:
                continue
            pf = next((p for p in platforms if p.name.startswith(pf_kind)), None)
            if pf is None:
                continue
            # axis = marker → platform 중심. half_width = ramp 폭 (~0.7m) + 여유.
            half_width = 0.8 if c.name.startswith("ramp") else 1.0
            try:
                self.nav.mark_blocked_segment(mk_xy, pf.pos_xy, half_width)
            except Exception:
                pass
        # 박스언덕 (boxlong) — climb obstacle 없이 marker 2개로 정의된 구조.
        # 두 marker 사이 선분을 블록 → A* 가 박스 본체 가로질러 미로 박스에 끼지 않게.
        boxlong = [(n, xy) for n, xy in (climb_entries or {}).items()
                   if n.startswith("boxlong")]
        if len(boxlong) >= 2:
            # 모든 boxlong pair 의 선분을 블록 (단일 hill = 2개 marker 가정).
            # half_width 0.9m — 박스언덕 본체 폭 + 약간 여유.
            for i in range(len(boxlong)):
                for j in range(i + 1, len(boxlong)):
                    self.nav.mark_blocked_segment(boxlong[i][1], boxlong[j][1], 0.9)
            print(f"[PathRouter] boxlong {len(boxlong)}개 marker — 선분 블록 적용")
        # 마커 주변 (1.2m) 강제 unblock — A* 가 marker 까지 도달 가능하게.
        # 0.6m 이면 climb 1.5m block 안에 marker 가 isolated pocket → BFS 단절.
        # 1.2m 이면 외부 free space 와 연결.
        for name, (mx, my) in (climb_entries or {}).items():
            self.nav.mark_free(mx, my, 1.2)
        # 캐시 — target 안 바뀌면 path 재사용
        self._cached_path: list = []
        self._cached_goal_key = None
        # state-aware hysteresis — 직전 phase 저장. ramp_up/ramp_down 끝까지 유지용.
        self._last_phase: Optional[str] = None
        self._last_target_id = None
        # 박스언덕 rz hysteresis — 한번 박스 위 (rz>1.30) 면 보행 중 pelvis dip
        # (rz>1.15) 해도 "박스 위" 유지. dip → to_marker (서쪽 바닥) 오라우팅 →
        # 진짜 하강 → 재climb 진동 방지.
        self._was_on_box = False
        # detour 루프 박스의 추가 inflate 누적 — 같은 박스 반복 충돌 시 더 멀리 우회.
        self._extra_inflate: dict = {}   # {block_name: total_extra_radius}
        print(f"[PathRouter] A* 그리드 빌드 — {len(platforms)} 플랫폼, {len(blocks)} 박스, {len(climbs)} climb blocked")

    def expand_block_inflation(self, block_name: str, extra_radius: float = 0.5) -> bool:
        """detour 루프 반복 시 호출 — 해당 박스 inflate 확장 (A* 가 더 멀리 우회).
        Returns True 성공, False 박스 못 찾음."""
        for b in self.blocks:
            if b.name == block_name:
                prev = self._extra_inflate.get(block_name, 0.0)
                new_total = prev + extra_radius
                self._extra_inflate[block_name] = new_total
                # 같은 박스에 mark_blocked 누적 호출 — A* grid 점진 확장
                self.nav.mark_blocked(b.pos_xy[0], b.pos_xy[1],
                                       b.radius + self._box_inflate + new_total)
                # cached path 무효화 — 다음 next_waypoint 에서 새 경로
                self._cached_path = []
                self._cached_goal_key = None
                print(f"[PathRouter] 박스 inflate ↑ {block_name}: +{new_total:.2f}m "
                      f"(누적, base={b.radius + self._box_inflate:.2f}m)")
                return True
        return False

    def next_waypoint(self, robot_xyz, target_cube) -> tuple:
        """단계별 wp + A* path 결합. Returns (waypoint_xy, phase_label).

        state-aware: 같은 target 이면 last_phase 전달 (ramp hysteresis).
        target 바뀌면 last_phase=None (새 cube 시작 시 fresh 분기).
        """
        # target 바뀌면 phase state reset
        target_id = target_cube.id if target_cube is not None else None
        if target_id != self._last_target_id:
            self._last_phase = None
            self._last_target_id = target_id
            # ★ 2026-06-02: _was_on_box 는 여기서 강제 리셋하지 않음.
            #   박스언덕 위는 *연속 collision plane* 이라 cube_8→cube_9(둘 다
            #   ON-BOX-HIGH) 전환 시 로봇은 여전히 plane 위 — 리셋하면 수집 직후
            #   rz dip(1.2) 이 "바닥"으로 오판돼 off-plane 라우팅→추락.
            #   아래 rz 로직이 매 호출 rz+카테고리로 _was_on_box 를 정확히 갱신함
            #   (ON-BOX-HIGH 아니면 False, rz<1.15 면 False) — 별도 리셋 불필요.
        # ★ 박스언덕 rz hysteresis (2026-05-31): ON-BOX-HIGH 타겟에서만.
        #   한번 박스 위 (rz>1.30) 면 보행 dip (rz>1.15) 동안 박스 위 유지 →
        #   dip → to_marker(서쪽 바닥) 오라우팅 → 진짜 하강 → 재climb 진동 방지.
        cat = categorize_cube(target_cube, self.platforms, self.climb_entries) if target_cube is not None else "NONE"
        if cat == "ON-BOX-HIGH":
            rz_raw = float(robot_xyz[2])
            if rz_raw > 1.30:
                self._was_on_box = True
            elif rz_raw < 1.15:
                self._was_on_box = False
            if self._was_on_box and rz_raw > 1.15 and rz_raw <= 1.30:
                # dip 보정 — 박스 위로 간주 (1.31)
                robot_xyz = (robot_xyz[0], robot_xyz[1], 1.31)
        else:
            self._was_on_box = False
        wp, phase = compute_waypoint(
            robot_xyz, target_cube, self.climb_entries, self.climbs, self.platforms,
            last_phase=self._last_phase,
        )
        # 다음 호출용 phase 저장
        self._last_phase = phase
        if wp is None:
            return None, phase
        rz = float(robot_xyz[2])
        on_platform = rz >= ON_PLATFORM_Z
        # 플랫폼 위 / climb 단계 → A* 안 씀 (직선)
        if on_platform or not (phase.startswith("direct") or phase.startswith("to_marker")):
            # ★ A* 캐시 클리어 — 안 그러면 stale cached_path 가 cte 계산에 사용돼
            # ramp_up phase 에서 fake OFF-PATH 경고 발생.
            self._cached_path = []
            self._cached_goal_key = None
            self._last_passed_wp = None
            return wp, phase
        # Ground 이동 — A* 로 우회 path
        goal_key = (round(wp[0], 1), round(wp[1], 1))
        rx, ry = float(robot_xyz[0]), float(robot_xyz[1])
        # 재계산 트리거:
        #   (a) target (goal) 바뀜
        #   (b) robot 이 path 에서 2m+ 벗어남 (밀려나거나 reactive 영향)
        need_replan = False
        if self._cached_goal_key != goal_key:
            need_replan = True
        elif self._cached_path:
            # 다음 wp 와의 거리 — 너무 멀면 strayed
            d_next = ((self._cached_path[0][0] - rx) ** 2 + (self._cached_path[0][1] - ry) ** 2) ** 0.5
            if d_next > 3.0:
                need_replan = True
        if need_replan:
            raw_path = self.nav.find_path((rx, ry), wp)
            # Line-of-sight 평활화 (zigzag 제거) + 균등 dense waypoint 화 (2m 간격)
            # → 자율주행처럼 단계별 추종. robot 이 wp 마다 진행 확인.
            smoothed = self.nav.smooth_path(raw_path)
            self._cached_path = _densify_path(smoothed, max_step=2.0)
            self._cached_goal_key = goal_key
        # 도달한 wp 제거 (1m 이내). 통과한 마지막 wp 는 cross-track 계산 용 저장.
        while self._cached_path:
            dx = self._cached_path[0][0] - rx
            dy = self._cached_path[0][1] - ry
            if dx * dx + dy * dy < 1.0 ** 2:
                self._last_passed_wp = self._cached_path.pop(0)
            else:
                break
        if self._cached_path:
            return self._cached_path[0], f"{phase}+astar"
        # Path 비었으면 goal 직접
        return wp, phase

    def cross_track_error(self, robot_xyz) -> float:
        """현재 path segment 에서 robot 까지의 lateral 거리 (m). 자율주행 cross-track.
        path 따라 가고 있는지 검증용. 0 = 정확히 path 위, 크면 이탈.
        """
        if not self._cached_path or len(self._cached_path) < 1:
            return 0.0
        rx, ry = float(robot_xyz[0]), float(robot_xyz[1])
        # 현재 segment = (이전 wp, 다음 wp). 이전 wp 가 없으면 robot pos.
        b = self._cached_path[0]
        prev = getattr(self, "_last_passed_wp", None) or (rx, ry)
        # robot 의 segment 에 대한 수직 거리
        ax, ay = prev
        bx, by = b
        dx, dy = bx - ax, by - ay
        L2 = dx*dx + dy*dy
        if L2 < 1e-6:
            return ((rx-bx)**2 + (ry-by)**2) ** 0.5
        t = ((rx-ax)*dx + (ry-ay)*dy) / L2
        t = max(0.0, min(1.0, t))
        cx = ax + dx*t
        cy = ay + dy*t
        return ((rx-cx)**2 + (ry-cy)**2) ** 0.5

    def get_nav_status(self, robot_xyz) -> dict:
        """네비게이션 상태 — 현재 robot 위치, 다음 wp, 남은 path. 디버그 로그용."""
        rx, ry = float(robot_xyz[0]), float(robot_xyz[1])
        remaining = self._cached_path or []
        total_segments = len(remaining)
        if remaining:
            next_wp = remaining[0]
            d_next = ((next_wp[0] - rx) ** 2 + (next_wp[1] - ry) ** 2) ** 0.5
            # 남은 path 의 총 거리 (현재 → wp[0] → wp[1] → ... → wp[-1])
            total_dist = d_next
            for i in range(len(remaining) - 1):
                a, b = remaining[i], remaining[i+1]
                total_dist += ((b[0]-a[0])**2 + (b[1]-a[1])**2) ** 0.5
        else:
            next_wp = None
            d_next = 0.0
            total_dist = 0.0
        return {
            "robot": (rx, ry),
            "next_wp": next_wp,
            "dist_to_next": d_next,
            "remaining_segments": total_segments,
            "remaining_path": list(remaining),
            "total_remaining_dist": total_dist,
            "goal_key": self._cached_goal_key,
        }


# ─────────────────────────────────────────────────────────────────────────
#  단위 테스트 — pure function 이라 mock 가능.
# ─────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("path_planner.py 단위 테스트")

    class FakeCube:
        def __init__(self, id, pos_xy, z):
            self.id = id
            self.pos_xy = pos_xy
            self.z = z

    class FakeObstacle:
        def __init__(self, name, pos_xy, radius=1.0):
            self.name = name
            self.pos_xy = pos_xy
            self.radius = radius

    hexagon = FakeObstacle("hexagon", (0.0, 0.0), 1.5)
    container = FakeObstacle("container", (-9.0, 9.0), 1.5)
    ramp_02 = FakeObstacle("ramp_02", (0.0, -3.0), 1.0)
    stairs_02 = FakeObstacle("stairs_02", (-9.0, 4.0), 1.0)
    climbs = [ramp_02, stairs_02]
    platforms = [hexagon, container]
    climb_entries = {
        "ramp_02": (0.0, -5.0),
        "stairs_02": (-9.0, 2.0),
    }

    # 1) Ground cube — 직접
    cube_ground = FakeCube(1, (5.0, -5.0), 0.1)
    wp, ph = compute_waypoint((10, -10, 1.05), cube_ground, climb_entries, climbs, platforms)
    assert wp == (5.0, -5.0), f"ground 직접: {wp}"
    assert ph.startswith("direct"), f"phase: {ph}"
    print(f"  1) ground 직접: wp={wp} phase={ph} ✓")

    # 2) ON-HEXAGON cube, robot 지상 멀리 — marker 로
    cube_hex = FakeCube(2, (0.0, 0.0), 1.2)
    wp, ph = compute_waypoint((10, -10, 1.05), cube_hex, climb_entries, climbs, platforms)
    assert wp == (0.0, -5.0), f"hex marker: {wp}"
    assert "to_marker" in ph, f"phase: {ph}"
    print(f"  2) hex cube + robot 멀리: wp=marker {wp} phase={ph} ✓")

    # 3) ON-HEXAGON cube, robot marker 1.5m 안 (d_marker<tol) — top 으로
    wp, ph = compute_waypoint((0.0, -4.5, 1.05), cube_hex, climb_entries, climbs, platforms)
    assert "ramp_up" in ph, f"phase: {ph}"
    print(f"  3) hex cube + marker 근접: wp=top {wp} phase={ph} ✓")

    # 4) ON-HEXAGON cube, robot 단상 위 — cube 로
    wp, ph = compute_waypoint((0.0, 0.0, 1.55), cube_hex, climb_entries, climbs, platforms)
    assert wp == (0.0, 0.0), f"hex on platform: {wp}"
    print(f"  4) hex cube + robot 단상 위: wp=cube {wp} phase={ph} ✓")

    # 5) IN-CONTAINER cube, robot 단상 위 — 하강 chain
    cube_cont = FakeCube(3, (-9.0, 9.0), 1.5)
    wp, ph = compute_waypoint((0.0, 0.0, 1.55), cube_cont, climb_entries, climbs, platforms)
    assert "descent" in ph or "ramp_down" in ph, f"phase: {ph}"
    print(f"  5) container cube + robot 단상 위: wp={wp} phase={ph} ✓ (하강 시작)")

    # 6) ON-BOX-SMALL cube, robot 지상 — 직접
    cube_box = FakeCube(4, (5.0, 0.0), 0.55)
    wp, ph = compute_waypoint((10, -10, 1.05), cube_box, climb_entries, climbs, platforms)
    assert wp == (5.0, 0.0), f"box direct: {wp}"
    assert "direct" in ph, f"phase: {ph}"
    print(f"  6) ON-BOX-SMALL + robot 지상: wp=cube 직접 {wp} phase={ph} ✓")

    print("✅ path_planner.py 통과")
