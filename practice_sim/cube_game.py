"""큐브 수집 게임 로직.

map_basic.usdz의 /World/Group_cube/glow_cube_NN/. Map reference 시:
/World/MapBlue/Group_cube/glow_cube_NN/ 형식.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

try:
    from pxr import Usd, UsdGeom, UsdPhysics, Gf
    HAS_USD = True
except ImportError:
    HAS_USD = False


@dataclass
class Cube:
    id: int
    name: str
    prim_path: str
    pos_xy: tuple
    z: float

    def __repr__(self):
        return f"Cube(id={self.id}, name={self.name}, xy=({self.pos_xy[0]:.2f},{self.pos_xy[1]:.2f}), z={self.z:.2f})"


@dataclass
class Obstacle:
    """map 의 장애물. kind 별 동작:
      - danger   (car_*)        : 1m 회피. 충돌 -30 점.
      - climb    (stairs, ramp) : 직접 올라갈 수 있음. 충돌 감점 X.
      - platform (hexagon, container): 위/안에 큐브 가능 — 인접 climb 경유 (hexagon은 ramp 로,
                                       container 는 stairs 로). 충돌 감점 X.
      - block    (box_small, box_long): 우회 통로. 충돌 감점 X.
    """
    name: str
    pos_xy: tuple
    z: float
    radius: float
    kind: str = "block"  # "danger" / "climb" / "platform" / "block"

    def __repr__(self):
        return f"Obstacle({self.name}, xy=({self.pos_xy[0]:.2f},{self.pos_xy[1]:.2f}), r={self.radius:.2f}, kind={self.kind})"


def _classify_obstacle(name: str) -> tuple[str, float]:
    """이름 → (kind, radius). car_route_* 는 별도 (CarRoute) 처리, 여기선 제외."""
    if name.startswith("car_route"):
        return "_skip", 0.0  # CarRoute 로 별도 처리
    if name.startswith("car_"):
        return "danger", 1.0
    # 박스언덕 step plane (main.py 가 spawn 한 invisible collision plane) —
    # collision 만 담당, path planner 가 회피 시도 X. 이름 underscore prefix
    # 로 명시. 이중 안전망 — main.py 에서 box_long prefix 안 쓰지만 혹시 다른
    # collision plane 추가 시도 대비.
    if "_step_plane" in name or "_collision_plane" in name:
        return "_skip", 0.0
    if name.startswith("stairs") or name.startswith("ramp"):
        return "climb", 1.0
    if name.startswith("hexagon") or name.startswith("container"):
        return "platform", 1.5
    if name.startswith("inner_plane_wall"):
        # 단상 위 wall (container 내부 벽). z 가 단상 위라 지상 robot 영향 거의 없지만
        # 단상 위 robot 의 A* path 가 wall 우회하도록 block 으로 분류.
        return "block", 0.3
    if name.startswith("inner_plane"):
        # 단상 위 바닥 면 — obstacle 아님 (robot 이 그 위 보행). skip.
        return "_skip", 0.0
    if name.startswith("box_long"):
        return "block", 0.8
    if name.startswith("box_small"):
        return "block", 0.6
    return "block", 1.0


class CubeGame:
    """큐브 수집 게임. 모든 시간은 외부 elapsed 기준 (match start_time)."""
    
    def __init__(
        self,
        stage,
        cube_root_path: str,
        collect_radius: float = 0.70,
        time_limit: float = 180.0,
        stuck_threshold_m: float = 0.5,
        stuck_duration_s: float = 10.0,  # 10 초 — '정자세 + 아무 움직임 없음' 만 stuck
        _injected_cubes: Optional[list[Cube]] = None,
    ):
        self.stage = stage
        self.cube_root_path = cube_root_path
        self.collect_radius = collect_radius
        self.time_limit = time_limit
        self.stuck_threshold = stuck_threshold_m
        self.stuck_duration = stuck_duration_s
        
        if _injected_cubes is not None:
            self.cubes = _injected_cubes
            self.obstacles: list[Obstacle] = []
            self.car_route: list[tuple] = []
            self.car_position: Optional[tuple] = None
            self.car_prim_path: Optional[str] = None
            self.climb_entries: dict = {}
            self.maze_region: Optional[tuple] = None
        elif stage is not None and HAS_USD:
            self.cubes = self._extract_cubes_from_usd()
            self.obstacles = self._extract_obstacles_from_usd()
            self.car_route = self._extract_car_route_from_usd()
            self.car_prim_path = self._find_car_prim_path()
            self.car_position = self._read_car_position() if self.car_prim_path else None
            self.climb_entries = self._extract_climb_entries_from_usd()
            self.maze_region = self._extract_maze_region_from_usd()
            self._disable_cube_collisions()
        else:
            raise ValueError("stage 또는 _injected_cubes 필요")

        # 차량 이동 상태 — _step_car_motion 에서 사용
        self._car_last_t: Optional[float] = None
        self._car_route_idx: int = 0
        # 차량 초기 z (WORLD frame) + 초기 yaw 캐시 — set 시 world 좌표 사용하므로 world z.
        self._car_initial_z_world: float = 0.94
        self._car_current_yaw_deg: float = 90.0
        if self.car_prim_path and self.stage is not None and HAS_USD:
            prim = self.stage.GetPrimAtPath(self.car_prim_path)
            if prim and prim.IsValid():
                xform = UsdGeom.Xformable(prim)
                world_mat = xform.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
                world_pos = world_mat.ExtractTranslation()
                try:
                    self._car_initial_z_world = float(world_pos[2])
                except (TypeError, IndexError):
                    pass
                rot_attr = prim.GetAttribute("xformOp:rotateXYZ")
                if rot_attr:
                    cur_rot = rot_attr.Get()
                    if cur_rot is not None:
                        try:
                            self._car_current_yaw_deg = float(cur_rot[2])
                        except (TypeError, IndexError):
                            pass
            print(f"[cube_game] 차량 캐시 — path={self.car_prim_path}, world_z={self._car_initial_z_world:.2f}, yaw={self._car_current_yaw_deg:.1f}°")

        self.collected: set[int] = set()
        self.complete_time_value: Optional[float] = None
        
        # stuck 감지 — elapsed 기준 (wall clock 아님)
        self.stuck_anchor_pos: Optional[tuple] = None
        self.stuck_anchor_elapsed: float = 0.0
        self.last_stuck_elapsed: float = -100.0  # 처음에는 stuck 가능
    
    def _extract_cubes_from_usd(self) -> list[Cube]:
        root = self.stage.GetPrimAtPath(self.cube_root_path)
        if not root or not root.IsValid():
            # fallback: USD 편집/재저장 시 defaultPrim 메타가 빠져 prim 이 한 단계
            # 더 깊이 (예: /World/MapBlue/World/Group_cube) 들어간 경우 대응.
            map_root_path = self.cube_root_path.rsplit("/", 1)[0]  # /World/MapBlue
            target_name = self.cube_root_path.rsplit("/", 1)[1]    # Group_cube
            map_root = self.stage.GetPrimAtPath(map_root_path)
            found = None
            if map_root and map_root.IsValid():
                for prim in Usd.PrimRange(map_root):
                    if prim.GetName() == target_name:
                        found = prim
                        break
            if not found:
                raise RuntimeError(
                    f"cube root not found: {self.cube_root_path} "
                    f"(searched subtree of {map_root_path}, no '{target_name}' prim)"
                )
            print(f"[cube_game] cube root fallback: {self.cube_root_path} -> {found.GetPath()}")
            root = found
            self.cube_root_path = str(found.GetPath())

        candidates = [p for p in root.GetChildren() if p.GetName().startswith("glow_cube")]
        candidates.sort(key=lambda p: p.GetName())

        cubes = []
        for idx, prim in enumerate(candidates):
            # 1) bounding box center (mesh 의 시각 중심) 우선 — pivot 이 mesh 중심 아닌 경우 보정
            # 2) 실패 시 xform translate (pivot) fallback
            pos_x = pos_y = pos_z = None
            try:
                bbox = UsdGeom.Imageable(prim).ComputeWorldBound(
                    Usd.TimeCode.Default(), UsdGeom.Tokens.default_
                )
                range_ = bbox.ComputeAlignedRange()
                if not range_.IsEmpty():
                    center = range_.GetMidpoint()
                    pos_x, pos_y, pos_z = float(center[0]), float(center[1]), float(center[2])
            except Exception:
                pass
            if pos_x is None:
                xform = UsdGeom.Xformable(prim)
                world_mat = xform.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
                pos = world_mat.ExtractTranslation()
                pos_x, pos_y, pos_z = float(pos[0]), float(pos[1]), float(pos[2])

            cubes.append(Cube(
                id=idx,
                name=prim.GetName(),
                prim_path=str(prim.GetPath()),
                pos_xy=(pos_x, pos_y),
                z=pos_z,
            ))
        return cubes
    
    def update(self, robot_pos_xy, elapsed: float,
               robot_lin_speed: float = 0.0,
               robot_ang_speed: float = 0.0,
               robot_z: float | None = None,
               robot_tilted: bool = False) -> list[dict]:
        """매 step 호출. elapsed는 외부 시계 (match start_time 기준).
        robot_lin_speed, robot_ang_speed: 정자세 회전 / 미세 이동 시 stuck 오감지 방지.
        robot_z, robot_tilted: 유효 수집 검증 — 자빠진 robot 이 우연히 cube 영역에
                                닿아서 수집되는 운빨 방지.
        """
        events = []
        rx, ry = float(robot_pos_xy[0]), float(robot_pos_xy[1])

        # 차량 이동(car_route 순환)은 game_step 최상단에서 매 step 처리 — update 의
        # early-return(climb-stuck 등) 영향을 안 받게 하기 위함. 여기선 route 없는
        # 맵의 USD 자체 위치만 동기화.
        if self.car_prim_path and not self.car_route:
            new_pos = self._read_car_position()
            if new_pos is not None:
                self.car_position = new_pos

        for cube in self.cubes:
            if cube.id in self.collected:
                continue
            dx = rx - cube.pos_xy[0]
            dy = ry - cube.pos_xy[1]
            dist = math.sqrt(dx * dx + dy * dy)
            if dist < self.collect_radius:
                # ★ 유효 수집 검증 — 자세 기울임 검증 비활성 (사용자 요청).
                # "넘어져도 큐브 먹게해줘 노력이 가상하니까".
                # robot 가 자빠지면서 cube 영역 들어가도 수집 인정.
                # (z 높이 검증은 유지 — 단상 큐브를 지상에서 닿아 수집 방지)
                # if robot_tilted:
                #     if not hasattr(self, "_last_tilt_log_t"):
                #         self._last_tilt_log_t = {}
                #     last_t = self._last_tilt_log_t.get(cube.id, 0)
                #     if elapsed - last_t > 2.0:
                #         print(f"[cube_game] 자빠진 상태에서 cube_{cube.id} 영역 닿음 → 무효")
                #         self._last_tilt_log_t[cube.id] = elapsed
                #     continue
                _ = robot_tilted   # ignore (검증 비활성)
                # 2. robot z 가 cube 와 비슷한 높이대 인지 (수직 위치 검증)
                # cube z=0.5 (박스 위) → robot z >= 0 (서있는 정상 자세)
                # cube z=1.55 (단상 위) → robot z >= 1.0 (단상 위 서있음)
                # ★ 한 방향 가드: 큐브가 로봇보다 0.7m 넘게 *위*면 무효
                #   (단상/높은 큐브를 지상에서 줍기 방지 — 가드의 본 목적).
                #   큐브가 로봇 발치/아래면 정상 수집. 예전 abs() 대칭 가드는
                #   낮은 지상 큐브(z≈0.33, 골반1.05 → 0.72>0.7)를 잘못 막아
                #   "닿아도 안 먹고 그 위에 섬" 버그를 냈음 → fix.
                if robot_z is not None and (cube.z - robot_z) > 0.7:
                    continue
                self.collected.add(cube.id)
                self._hide_cube(cube.prim_path)
                events.append({
                    "type": "cube_collected",
                    "cube_id": cube.id,
                    "cube_name": cube.name,
                    "cube_pos": list(cube.pos_xy),
                    "cube_z": cube.z,
                    "score": len(self.collected),
                    "remaining": len(self.cubes) - len(self.collected),
                    "elapsed": elapsed,
                })
                if len(self.collected) == len(self.cubes):
                    self.complete_time_value = elapsed
                    events.append({"type": "game_complete", "elapsed": elapsed, "score": len(self.collected)})
        
        # stuck 감지 (elapsed 기준).
        # 회전 / 미세 속도 있으면 robot 이 적극 움직임 — anchor 갱신해서 stuck 해제.
        actively_moving = (robot_lin_speed > 0.15) or (robot_ang_speed > 0.25)
        if self.stuck_anchor_pos is None:
            self.stuck_anchor_pos = (rx, ry)
            self.stuck_anchor_elapsed = elapsed
        else:
            ax, ay = self.stuck_anchor_pos
            moved = math.sqrt((rx - ax) ** 2 + (ry - ay) ** 2)
            if moved > self.stuck_threshold or actively_moving:
                self.stuck_anchor_pos = (rx, ry)
                self.stuck_anchor_elapsed = elapsed
            else:
                stuck_for = elapsed - self.stuck_anchor_elapsed
                if stuck_for > self.stuck_duration and (elapsed - self.last_stuck_elapsed) > 10.0:
                    events.append({
                        "type": "stuck",
                        "duration": stuck_for,
                        "pos": [rx, ry],
                        "elapsed": elapsed,
                    })
                    self.last_stuck_elapsed = elapsed
                    self.stuck_anchor_pos = (rx, ry)
                    self.stuck_anchor_elapsed = elapsed
        
        return events
    
    def _hide_cube(self, prim_path: str):
        if not HAS_USD or self.stage is None:
            return
        prim = self.stage.GetPrimAtPath(prim_path)
        if prim and prim.IsValid():
            UsdGeom.Imageable(prim).MakeInvisible()

    def _extract_maze_region_from_usd(self):
        """Plane_maze 플레인의 XY 영역(bbox) 추출 → 박스미로 vs 평지 구분용.

        이 영역 안 ground 큐브 = 박스미로(미로 탐색 대상), 밖 = 평지. plane 없으면 None
        (기존 z 휴리스틱 폴백 — 옛 맵 안전). 좌표 하드코딩 X — 맵의 plane 크기 그대로 읽음.
        prim 이름은 'Plane_maze' (대소문자 무관, prefix). box_small 그룹에 둬도 'box_'
        prefix 가 아니라 obstacle 로는 안 잡힘 (블록 아님).
        """
        map_root_path = self.cube_root_path.rsplit("/", 1)[0]
        map_root = self.stage.GetPrimAtPath(map_root_path)
        if not map_root or not map_root.IsValid():
            return None
        for prim in Usd.PrimRange(map_root):
            if not prim.GetName().lower().startswith("plane_maze"):
                continue
            try:
                bbox = UsdGeom.Imageable(prim).ComputeWorldBound(
                    Usd.TimeCode.Default(), UsdGeom.Tokens.default_)
                rng = bbox.ComputeAlignedRange()
                if rng.IsEmpty():
                    continue
                mn, mx = rng.GetMin(), rng.GetMax()
                region = (float(mn[0]), float(mx[0]), float(mn[1]), float(mx[1]))
                print(f"[cube_game] 박스미로 영역(Plane_maze '{prim.GetName()}'): "
                      f"x[{region[0]:.1f},{region[1]:.1f}] y[{region[2]:.1f},{region[3]:.1f}]")
                return region
            except Exception as e:
                print(f"[cube_game] Plane_maze bbox 추출 실패: {e}")
                return None
        print("[cube_game] Plane_maze 없음 → 박스미로/평지는 z 휴리스틱으로 판정")
        return None

    def _extract_obstacles_from_usd(self) -> list[Obstacle]:
        """map 의 장애물 prim 추출 — dedup 후 unique obstacle 만.

        제외:
          - car_route_* (자동차 이동 경로 waypoint marker — 장애물 아님)
          - *_mesh (부모 prim 의 visual sub-prim — 중복)
          - 같은 base 이름 + 같은 위치 (0.5m 이내) — 중복
        """
        map_root_path = self.cube_root_path.rsplit("/", 1)[0]
        map_root = self.stage.GetPrimAtPath(map_root_path)
        if not map_root or not map_root.IsValid():
            return []

        OBSTACLE_PREFIXES = (
            "box_", "container", "car_", "stairs", "ramp", "hexagon",
            "inner_plane_wall",  # container 내부 wall (collision 있음, 단상 위)
        )
        EXCLUDE_PREFIXES = ("car_route",)  # 자동차 path waypoint — 장애물 아님

        obstacles: list[Obstacle] = []
        for prim in Usd.PrimRange(map_root):
            name = prim.GetName()
            if name.startswith("glow_cube"):
                continue
            if name.startswith(EXCLUDE_PREFIXES):
                continue
            if not name.startswith(OBSTACLE_PREFIXES):
                continue
            # _mesh 접미사 — visual sub-prim 중복
            if name.endswith("_mesh"):
                continue

            xform = UsdGeom.Xformable(prim)
            if not xform:
                continue
            world_mat = xform.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            pos = world_mat.ExtractTranslation()
            px, py, pz = float(pos[0]), float(pos[1]), float(pos[2])

            # 같은 위치 (0.5m 이내) + 같은 종류 중복 제거.
            # ★ 2026-05-29: split("_")[0] ("box") 는 box_small/box_long 를 같은 종류로
            #   취급 → 가까이 두면 하나 삭제. rsplit 으로 trailing index 만 제거
            #   ("box_small_01" → "box_small") 해서 종류 구분.
            base_prefix = name.rsplit("_", 1)[0]
            dup = any(
                ob.name.rsplit("_", 1)[0] == base_prefix
                and abs(ob.pos_xy[0] - px) < 0.5 and abs(ob.pos_xy[1] - py) < 0.5
                for ob in obstacles
            )
            if dup:
                continue

            kind, radius = _classify_obstacle(name)
            if kind == "_skip":
                continue
            obstacles.append(Obstacle(
                name=name, pos_xy=(px, py), z=pz, radius=radius, kind=kind,
            ))
        return obstacles

    def _extract_car_route_from_usd(self) -> list[tuple]:
        """car_route_1 ~ car_route_6 좌표 추출. 순서대로 순환 path."""
        map_root_path = self.cube_root_path.rsplit("/", 1)[0]
        map_root = self.stage.GetPrimAtPath(map_root_path)
        if not map_root or not map_root.IsValid():
            return []
        waypoints: dict[int, tuple] = {}
        for prim in Usd.PrimRange(map_root):
            name = prim.GetName()
            if not name.startswith("car_route_"):
                continue
            try:
                idx = int(name.rsplit("_", 1)[-1])
            except ValueError:
                continue
            xform = UsdGeom.Xformable(prim)
            if not xform:
                continue
            world_mat = xform.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            pos = world_mat.ExtractTranslation()
            waypoints[idx] = (float(pos[0]), float(pos[1]))
        return [waypoints[k] for k in sorted(waypoints.keys())]

    def _extract_climb_entries_from_usd(self) -> dict:
        """climb (ramp/stairs) 진입점 marker 추출.

        Marker 이름 convention (셋 다 지원):
          - `marker_<climb_name>` : 예) marker_ramp_01 → ramp_01 의 진입점
          - `<climb_name>_entry`
          - `<climb_name>_start`

        반환된 dict 는 LLM 프롬프트의 [CLIMB 경로] 섹션에 노출 — LLM 이 직접 marker
        좌표를 waypoint 로 지정해서 ramp/stairs 진입 단계 계획.
        Marker 없는 climb 은 LLM 이 그 climb 을 사용하지 못함 (직접 진입 시 균형 무너짐).
        """
        map_root_path = self.cube_root_path.rsplit("/", 1)[0]
        map_root = self.stage.GetPrimAtPath(map_root_path)
        if not map_root or not map_root.IsValid():
            return {}
        entries = {}
        for prim in Usd.PrimRange(map_root):
            name = prim.GetName()
            base = None
            if name.startswith("marker_"):
                base = name[len("marker_"):]   # marker_ramp_01 → ramp_01
            elif name.endswith("_entry"):
                base = name[:-len("_entry")]
            elif name.endswith("_start"):
                base = name[:-len("_start")]
            if base is None:
                continue
            xform = UsdGeom.Xformable(prim)
            if not xform:
                continue
            world_mat = xform.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            pos = world_mat.ExtractTranslation()
            entries[base] = (float(pos[0]), float(pos[1]))
            print(f"[cube_game]   climb entry: {base} ← {name} ({pos[0]:.2f},{pos[1]:.2f})")
        if entries:
            print(f"[cube_game] climb entries {len(entries)}개 인식")
        return entries

    def _find_car_prim_path(self) -> Optional[str]:
        """차량 prim path 찾기 (car_small 등). 매 step 위치 갱신용."""
        map_root_path = self.cube_root_path.rsplit("/", 1)[0]
        map_root = self.stage.GetPrimAtPath(map_root_path)
        if not map_root or not map_root.IsValid():
            return None
        for prim in Usd.PrimRange(map_root):
            name = prim.GetName()
            if name.startswith("car_") and not name.startswith("car_route") and not name.endswith("_mesh"):
                return str(prim.GetPath())
        return None

    def _read_car_position(self) -> Optional[tuple]:
        """차량 현재 world 위치 (x, y)."""
        if not self.car_prim_path or self.stage is None:
            return None
        prim = self.stage.GetPrimAtPath(self.car_prim_path)
        if not prim or not prim.IsValid():
            return None
        xform = UsdGeom.Xformable(prim)
        if not xform:
            return None
        world_mat = xform.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        pos = world_mat.ExtractTranslation()
        return (float(pos[0]), float(pos[1]))

    def car_footprint_gap_xy(self, rx: float, ry: float) -> Optional[float]:
        """robot (rx, ry) 에서 차량 실제 footprint (OBB) 까지 수평 거리.
        차량 내부/접촉이면 0.0. 차량 없으면 None.

        ★ 트럭은 긴 직육면체 — 원형 (중심거리) 모델은 측면/끝 접촉을 놓침
          (중심 1.87m 인데 실제 접촉). USD world bound (GfBBox3d) 의 OBB 로
          정확히 계산: robot 점을 차량 박스 local frame 으로 변환 후 AABB gap.
        실패 시 None → 호출부가 원형 fallback.
        """
        if not self.car_prim_path or self.stage is None or not HAS_USD:
            return None
        prim = self.stage.GetPrimAtPath(self.car_prim_path)
        if not (prim and prim.IsValid()):
            return None
        try:
            bbox = UsdGeom.Imageable(prim).ComputeWorldBound(
                Usd.TimeCode.Default(), UsdGeom.Tokens.default_)
            rng = bbox.GetBox()              # box-local GfRange3d
            mat = bbox.GetMatrix()           # box-local → world
            if rng.IsEmpty():
                return None
            mn, mx = rng.GetMin(), rng.GetMax()
            mid = rng.GetMidpoint()
            # robot world 점 — 차량 박스 중심 z 평면에서 검사 (수평 접촉)
            world_mid = mat.Transform(mid)
            robot_world = Gf.Vec3d(float(rx), float(ry), float(world_mid[2]))
            local = mat.GetInverse().Transform(robot_world)
            # local AABB 까지 XY gap (내부면 0)
            dx = max(mn[0] - local[0], 0.0, local[0] - mx[0])
            dy = max(mn[1] - local[1], 0.0, local[1] - mx[1])
            return float((dx * dx + dy * dy) ** 0.5)
        except Exception:
            return None

    def _step_car_motion(self, elapsed: float, speed: float = 1.5):
        """차량을 car_route 따라 순환 이동시킴 (1→2→…→N→1).

        USD 자체엔 차량 animation 없으므로 운영자 코드에서 매 step 갱신.
        elapsed 시간 기반 dt 계산해서 speed (m/s) 만큼 다음 waypoint 방향으로.
        """
        if not self.car_route or not self.car_prim_path or self.car_position is None:
            return
        # dt
        if self._car_last_t is None:
            self._car_last_t = elapsed
            return
        dt = elapsed - self._car_last_t
        self._car_last_t = elapsed
        if dt <= 0:
            return
        # ★ dt cap — pause 재개/렉 등으로 큰 dt 시 차량 순간이동 방지 (0.1s = 6cm@0.6)
        if dt > 0.1:
            dt = 0.1
        # 현재 target waypoint
        target = self.car_route[self._car_route_idx]
        cx, cy = self.car_position
        dx, dy = target[0] - cx, target[1] - cy
        dist = (dx * dx + dy * dy) ** 0.5
        REACH_THRESHOLD = 0.3
        if dist < REACH_THRESHOLD:
            # 다음 waypoint
            self._car_route_idx = (self._car_route_idx + 1) % len(self.car_route)
            return
        # 이동 — 회전 중 (yaw 차이 큼) 이면 속도 줄여서 코너링 부드럽게
        import math
        target_yaw_world = math.degrees(math.atan2(dy, dx))
        target_yaw_deg_pre = target_yaw_world + 90.0  # +90° offset (차량 forward = +Y)
        yaw_diff_now = abs(((target_yaw_deg_pre - self._car_current_yaw_deg + 180.0) % 360.0) - 180.0)
        # |diff| 가 60° 이상이면 cornering speed 0.4×, 30°~60° 0.7×, < 30° 풀속도
        if yaw_diff_now > 60.0:
            cornering_factor = 0.4
        elif yaw_diff_now > 30.0:
            cornering_factor = 0.7
        else:
            cornering_factor = 1.0
        step_d = speed * cornering_factor * dt
        if step_d >= dist:
            new_x, new_y = target
        else:
            new_x = cx + dx / dist * step_d
            new_y = cy + dy / dist * step_d
        # USD translate + rotate 갱신 — world 좌표 → local 변환 필수.
        # car_prim 의 parent (예: /World/MapRed/Group_cube) 가 world offset 가질 수 있음.
        # Red map = +50 X offset 이라 world 좌표 그대로 set 하면 차량이 +50 더 밀려 사라짐.
        prim = self.stage.GetPrimAtPath(self.car_prim_path)
        if prim and prim.IsValid():
            from pxr import Gf, UsdGeom
            # world → local 변환: parent prim 의 world transform 의 inverse 사용
            xform_cache = UsdGeom.XformCache()
            parent_prim = prim.GetParent()
            parent_world = xform_cache.GetLocalToWorldTransform(parent_prim) if parent_prim and parent_prim.IsValid() else None

            world_pos = Gf.Vec3d(float(new_x), float(new_y), float(self._car_initial_z_world))
            if parent_world is not None:
                new_local = parent_world.GetInverse().Transform(world_pos)
            else:
                new_local = world_pos

            trans_attr = prim.GetAttribute("xformOp:translate")
            if trans_attr:
                trans_attr.Set(new_local)

            # rotate — 진행 방향 atan2 (world frame). 위 cornering 판정에서 이미 계산.
            target_yaw_deg = target_yaw_deg_pre
            diff = ((target_yaw_deg - self._car_current_yaw_deg + 180.0) % 360.0) - 180.0
            MAX_TURN_RATE_DEG_S = 45.0   # 천천히 코너링 (90° 회전에 약 2초)
            max_step = MAX_TURN_RATE_DEG_S * dt
            if abs(diff) > max_step:
                diff = max_step if diff > 0 else -max_step
            self._car_current_yaw_deg += diff
            rot_attr = prim.GetAttribute("xformOp:rotateXYZ")
            if rot_attr:
                rot_attr.Set(Gf.Vec3f(0.0, 0.0, float(self._car_current_yaw_deg)))
        # car_position (world) 즉시 갱신
        self.car_position = (new_x, new_y)

    def _disable_cube_collisions(self):
        """모든 큐브의 collision 비활성. distance 기반 수집이라 물리 충돌 불필요."""
        count = 0
        for cube in self.cubes:
            prim = self.stage.GetPrimAtPath(cube.prim_path)
            if not (prim and prim.IsValid()):
                continue
            # 큐브 prim 자체 + 모든 children 의 CollisionAPI 끔
            for p in Usd.PrimRange(prim):
                if p.HasAPI(UsdPhysics.CollisionAPI):
                    try:
                        UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Set(False)
                        count += 1
                    except Exception:
                        pass
        print(f"[cube_game] {count}개 collision prim 비활성 (큐브 {len(self.cubes)}개)")
    
    def score(self) -> int: return len(self.collected)
    def is_complete(self) -> bool: return len(self.collected) == len(self.cubes)
    def complete_time(self) -> Optional[float]: return self.complete_time_value
    
    def state(self, elapsed: float = 0.0) -> dict:
        return {
            "collected_ids": sorted(self.collected),
            "remaining_targets": [
                {"id": c.id, "name": c.name, "pos": list(c.pos_xy), "z": c.z}
                for c in self.cubes if c.id not in self.collected
            ],
            "score": self.score(),
            "elapsed": elapsed,
            "car_position": list(self.car_position) if self.car_position else None,
            "car_route": [list(p) for p in self.car_route],
        }


if __name__ == "__main__":
    print("cube_game.py 단위 테스트")
    cubes = [
        Cube(id=0, name="glow_cube_01", prim_path="/p/01", pos_xy=(5.0, 0.0), z=0.117),
        Cube(id=1, name="glow_cube_02", prim_path="/p/02", pos_xy=(0.0, 5.0), z=0.636),
        Cube(id=2, name="glow_cube_03", prim_path="/p/03", pos_xy=(-5.0, 0.0), z=1.06),
    ]
    game = CubeGame(stage=None, cube_root_path="/test", _injected_cubes=cubes)
    assert len(game.cubes) == 3
    
    events = game.update((5.0, 0.0), elapsed=1.0)
    assert any(e["type"] == "cube_collected" for e in events)
    assert game.score() == 1
    
    events = game.update((-5.0, -0.8), elapsed=3.0)  # radius (0.7) 밖
    assert game.score() == 1
    
    events = game.update((-5.0, 0.0), elapsed=3.5)
    assert game.score() == 2
    
    # stuck 테스트 — elapsed 기준
    game2 = CubeGame(stage=None, cube_root_path="/test", _injected_cubes=cubes)
    game2.update((10, 10), elapsed=0.0)   # anchor (10, 10) at t=0
    events = game2.update((10.05, 10.05), elapsed=11.0)   # 작은 움직임, 11초 후 (stuck_duration 10초)
    has_stuck = any(e["type"] == "stuck" for e in events)
    assert has_stuck, "11초 정지면 stuck 이벤트 나야 함"
    # 회전 중엔 stuck 안 잡혀야 함
    game3 = CubeGame(stage=None, cube_root_path="/test", _injected_cubes=cubes)
    game3.update((10, 10), elapsed=0.0)
    events = game3.update((10.05, 10.05), elapsed=11.0, robot_ang_speed=0.5)
    assert not any(e["type"] == "stuck" for e in events), "회전 중엔 stuck X"
    
    print("✅ cube_game.py 통과")
