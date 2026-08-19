"""Grid-based A* pathfinding — robot 이 장애물 우회해서 목표 도달.

설계:
  - 30m × 30m arena 를 0.5m cell 로 분할 (60 × 60 = 3600 cells)
  - obstacle 위치에 원형 영역 마킹 (radius + 안전 margin)
  - A* 8-direction, heuristic = euclidean
  - 한 번 계산한 path 는 캐시 — target 변경 시만 재계산
"""

from __future__ import annotations

import heapq
import math
from typing import Optional


class GridAStar:
    """30×30m 그리드 A* — pure ground-level navigation."""

    def __init__(self, cell_size: float = 0.5,
                 x_range: tuple = (-15.0, 15.0),
                 y_range: tuple = (-15.0, 15.0)):
        self.cell_size = cell_size
        self.x_min, self.x_max = x_range
        self.y_min, self.y_max = y_range
        self.gw = int((self.x_max - self.x_min) / cell_size)
        self.gh = int((self.y_max - self.y_min) / cell_size)
        # bool 2D — True = blocked
        self.grid = [[False] * self.gh for _ in range(self.gw)]

    def mark_blocked(self, world_x: float, world_y: float, radius: float):
        """원형 영역을 blocked 마킹 (radius 안의 모든 cell)."""
        r_cells = int(radius / self.cell_size) + 1
        cx, cy = self._xy_to_cell(world_x, world_y)
        for dx in range(-r_cells, r_cells + 1):
            for dy in range(-r_cells, r_cells + 1):
                if dx * dx + dy * dy > r_cells * r_cells:
                    continue
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < self.gw and 0 <= ny < self.gh:
                    self.grid[nx][ny] = True

    def mark_blocked_segment(self, start_xy, end_xy, half_width: float):
        """선분 (start → end) 따라 half_width 두께로 blocked 마킹.
        ramp/stairs/박스언덕 처럼 길쭉한 obstacle 표현용 (원형 마킹의 옆구리 누락 방지).
        """
        sx, sy = float(start_xy[0]), float(start_xy[1])
        ex, ey = float(end_xy[0]), float(end_xy[1])
        dx, dy = ex - sx, ey - sy
        L = (dx * dx + dy * dy) ** 0.5
        if L < 1e-3:
            self.mark_blocked(sx, sy, half_width)
            return
        # cell_size 의 절반씩 stepping → capsule-like 블록
        steps = max(2, int(L / (self.cell_size * 0.5)))
        for i in range(steps + 1):
            t = i / steps
            self.mark_blocked(sx + dx * t, sy + dy * t, half_width)

    def mark_free(self, world_x: float, world_y: float, radius: float):
        """원형 영역을 free 마킹 (blocked 영역 무효화 — marker 도달용)."""
        r_cells = int(radius / self.cell_size) + 1
        cx, cy = self._xy_to_cell(world_x, world_y)
        for dx in range(-r_cells, r_cells + 1):
            for dy in range(-r_cells, r_cells + 1):
                if dx * dx + dy * dy > r_cells * r_cells:
                    continue
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < self.gw and 0 <= ny < self.gh:
                    self.grid[nx][ny] = False

    def mark_outer_boundary(self, inner_half: float = 13.0):
        """Arena 외곽 wall 영역 blocked. 그리드 중심 기준 (red 팀 +50 X 오프셋 대응).
        wall_30x30 같은 벽 prim 은 OBSTACLE_PREFIXES 에 없어 추출 안 됨 → 별도 처리.
        """
        cx_world = (self.x_min + self.x_max) / 2
        cy_world = (self.y_min + self.y_max) / 2
        for cx in range(self.gw):
            for cy in range(self.gh):
                wx, wy = self._cell_to_xy(cx, cy)
                if abs(wx - cx_world) > inner_half or abs(wy - cy_world) > inner_half:
                    self.grid[cx][cy] = True

    def _xy_to_cell(self, x: float, y: float) -> tuple:
        cx = int((x - self.x_min) / self.cell_size)
        cy = int((y - self.y_min) / self.cell_size)
        return cx, cy

    def _cell_to_xy(self, cx: int, cy: int) -> tuple:
        x = cx * self.cell_size + self.x_min + self.cell_size / 2
        y = cy * self.cell_size + self.y_min + self.cell_size / 2
        return x, y

    def _in_bounds(self, cx: int, cy: int) -> bool:
        return 0 <= cx < self.gw and 0 <= cy < self.gh

    def is_blocked(self, world_x: float, world_y: float) -> bool:
        cx, cy = self._xy_to_cell(world_x, world_y)
        if not self._in_bounds(cx, cy):
            return False
        return self.grid[cx][cy]

    def find_path(self, start_xy: tuple, goal_xy: tuple) -> list:
        """A* — start → goal. blocked cell 회피.
        Returns: list of (x, y) waypoints (cell 중심). 못 찾으면 [].
        """
        start = self._xy_to_cell(*start_xy)
        goal = self._xy_to_cell(*goal_xy)
        if not self._in_bounds(*start) or not self._in_bounds(*goal):
            return []
        if self.grid[goal[0]][goal[1]]:
            # Goal blocked — 가장 가까운 unblocked cell 찾기
            goal = self._nearest_unblocked(goal)
            if goal is None:
                return []
        if self.grid[start[0]][start[1]]:
            # Start blocked (큐브가 box 위에 있는 경우 등) — nearest_unblocked 로 이동 후 A*
            new_start = self._nearest_unblocked(start)
            if new_start is None:
                return [self._cell_to_xy(*goal)]
            start = new_start

        open_q = [(0.0, start)]
        came_from: dict = {}
        g_score = {start: 0.0}
        closed = set()
        while open_q:
            _, current = heapq.heappop(open_q)
            if current in closed:
                continue
            if current == goal:
                path = []
                while current in came_from:
                    path.append(self._cell_to_xy(*current))
                    current = came_from[current]
                path.reverse()
                return path
            closed.add(current)
            cx, cy = current
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    nx, ny = cx + dx, cy + dy
                    if not self._in_bounds(nx, ny) or self.grid[nx][ny]:
                        continue
                    cost = 1.414 if dx != 0 and dy != 0 else 1.0
                    new_g = g_score[current] + cost
                    nb = (nx, ny)
                    if nb in g_score and new_g >= g_score[nb]:
                        continue
                    g_score[nb] = new_g
                    h = math.sqrt((goal[0] - nx) ** 2 + (goal[1] - ny) ** 2)
                    heapq.heappush(open_q, (new_g + h, nb))
                    came_from[nb] = current
        return []   # no path

    def line_clear(self, a_xy: tuple, b_xy: tuple, samples: int = 0) -> bool:
        """a → b 직선이 blocked cell 안 거치면 True. line-of-sight 평활화 용."""
        ax, ay = a_xy
        bx, by = b_xy
        dist = math.sqrt((bx - ax) ** 2 + (by - ay) ** 2)
        if dist < self.cell_size:
            return True
        n = samples if samples > 0 else max(2, int(dist / (self.cell_size * 0.5)))
        for i in range(n + 1):
            t = i / n
            x = ax + (bx - ax) * t
            y = ay + (by - ay) * t
            cx, cy = self._xy_to_cell(x, y)
            if not self._in_bounds(cx, cy) or self.grid[cx][cy]:
                return False
        return True

    def smooth_path(self, path: list) -> list:
        """Line-of-sight 평활화 — A* zigzag → 자연스러운 직선 segment 합치기."""
        if len(path) < 3:
            return path
        out = [path[0]]
        i = 0
        while i < len(path) - 1:
            j = len(path) - 1
            while j > i + 1:
                if self.line_clear(path[i], path[j]):
                    break
                j -= 1
            out.append(path[j])
            i = j
        return out

    def _nearest_unblocked(self, cell: tuple) -> Optional[tuple]:
        """Goal 셀이 막혀있으면 주변 unblocked 셀 search (BFS)."""
        from collections import deque
        q = deque([cell])
        seen = {cell}
        while q:
            c = q.popleft()
            if self._in_bounds(*c) and not self.grid[c[0]][c[1]]:
                return c
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    nb = (c[0] + dx, c[1] + dy)
                    if nb in seen:
                        continue
                    if abs(nb[0] - cell[0]) > 8 or abs(nb[1] - cell[1]) > 8:
                        continue   # 4m 반경 안에서만
                    seen.add(nb)
                    q.append(nb)
        return None


# ─────────────────────────────────────────────────────────────────────────
#  단위 테스트
# ─────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("grid_nav.py 단위 테스트")

    g = GridAStar(cell_size=0.5)
    # 단상 (0, 0) 반경 1.5m + 박스 (5, 2) 반경 0.6m
    g.mark_blocked(0.0, 0.0, 2.0)
    g.mark_blocked(5.0, 2.0, 1.0)

    # 1) 빈 path — robot (-5, 5) → goal (5, 5). 단상/박스 안 거치는 path 가능
    path = g.find_path((-5.0, 5.0), (5.0, 5.0))
    assert len(path) > 0, "path 찾아야 함"
    print(f"  1) (-5,5) → (5,5): {len(path)} 단계, 첫 wp={path[0]}, 마지막={path[-1]} ✓")

    # 2) 단상 가로지르는 path — robot (-5, 0) → goal (5, 0). 우회 필요
    path = g.find_path((-5.0, 0.0), (5.0, 0.0))
    assert len(path) > 0, "우회 path 찾아야 함"
    # 우회 — y 좌표가 0 에서 벗어나는 wp 가 있어야 함
    detoured = any(abs(wp[1]) > 1.5 for wp in path)
    assert detoured, "단상 우회 path 가 y!=0 으로 가야 함"
    print(f"  2) 단상 우회: {len(path)} 단계, 최대 y={max(abs(wp[1]) for wp in path):.1f}m ✓")

    # 3) is_blocked
    assert g.is_blocked(0.0, 0.0)
    assert not g.is_blocked(-5.0, -5.0)
    print(f"  3) is_blocked: 단상 중심 blocked, 빈 영역 free ✓")

    # 4) Goal blocked — 가까운 free cell 로 fallback
    path = g.find_path((-5.0, -5.0), (0.0, 0.0))   # goal = 단상 중심
    assert len(path) > 0
    last = path[-1]
    assert math.sqrt(last[0] ** 2 + last[1] ** 2) > 1.5, "단상 안 직접 X"
    print(f"  4) goal blocked → 가까운 free cell 로: last={last} ✓")

    print("✅ grid_nav.py 통과")
