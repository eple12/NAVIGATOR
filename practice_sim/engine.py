"""본선 게임 메인 — Isaac Sim 서비스 모드.

⚠️ Isaac Sim 4.x / 5.x API 모두 호환 (try/except import).

수명주기 (새 구조 — operator 콘솔 제어):
    1. 부팅 (1회): Isaac Sim 초기화, BackendClient 양방향 연결
    2. IDLE: render 만 유지, backend 의 `start_match` 명령 대기
    3. MATCH: 명령 받으면 setup → run → teardown → IDLE 복귀
    4. ABORT/SHUTDOWN: `abort_match` 명령으로 현재 매치 즉시 종료

실행:
    /isaac-sim/python.sh isaac/main.py \\
        --h1-usd assets/h1.usd \\
        --backend-url ws://localhost:8080/ws/internal

CLI 인자는 기본/경로 정보만. 매치별 데이터(팀/맵/PT/시간) 는 backend 가 보내는
`start_match` 명령에서 받음.

backend → Isaac 명령:
    {"cmd": "start_match", "match_id": "...", "blue": {team_id, name, strategy, robot},
     "red": {...}, "map_id": "basic", "time_limit": 180, ...}
    {"cmd": "set_phase", "phase": "result"}
    {"cmd": "abort_match"}

Isaac → backend 메시지 (10Hz state):
    {"time_left": 147.3,
     "blue": {"cube_score": 500, "collision_penalty": 30, "fall_penalty": 0},
     "red":  {"cube_score": 300, ...},
     "events": [{"type": "cube_collected", "actor": "blue", "value": 100, "detail": {...}}]}
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Optional


def _parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--h1-usd", default="assets/h1.usd",
                   help="H1 (휴머노이드) 로봇 USD 경로")
    p.add_argument("--go2-usd", default="assets/go2/go2.usd",
                   help="Go2 (사족) 로봇 USD 경로")
    p.add_argument("--maps-dir", default="assets",
                   help="맵 USD 가 있는 디렉토리. map_id 'basic' → '<dir>/map_basic.usdz'")
    p.add_argument("--teams-dir", default="teams",
                   help="팀 PT 파일 루트. robot 종류별: '<dir>/team_01/pt/h1/policy.pt' "
                        "(휴머노이드) / 'pt/go2/policy.pt' (사족) / 'pt/policy.pt' (legacy)")
    p.add_argument("--collect-radius", type=float, default=0.70)
    p.add_argument("--map-separation", type=float, default=50.0)
    p.add_argument("--backend-url", default="ws://localhost:8080/ws/internal")
    p.add_argument("--headless", action="store_true")
    p.add_argument("--gemini-api-key", default="")
    p.add_argument("--camera-mode", choices=["overview", "chase"], default="overview",
                   help="overview: 맵 전체 top-down (테스트용 default), chase: robot 따라감 (실전)")
    p.add_argument("--spawn-preset", default="south_east",
                   choices=["south_east", "south_west", "south_center", "east_mid", "west_mid"],
                   help="robot spawn 위치/방향 프리셋 (SPAWN_PRESETS dict 참조)")
    return p.parse_args()

ARGS = _parse_args()

# Gemini API key 자동 로드 — CLI 인자 > 환경변수 > 로컬 파일 순.
# gemini_api_key.txt 는 .gitignore 에 등록되어 있음.
if not ARGS.gemini_api_key:
    import os as _os
    ARGS.gemini_api_key = _os.environ.get("GEMINI_API_KEY", "")
    if not ARGS.gemini_api_key:
        _key_path = Path(__file__).resolve().parent.parent / "gemini_api_key.txt"
        if _key_path.exists():
            try:
                ARGS.gemini_api_key = _key_path.read_text().strip()
            except Exception as _e:
                print(f"[boot] gemini_api_key.txt 읽기 실패: {_e}")
if ARGS.gemini_api_key:
    print(f"[boot] Gemini API key loaded ({len(ARGS.gemini_api_key)} chars)")
else:
    print("[boot] Gemini API key 없음 — LLM 비활성, fallback 사용")


# ─────────────────────────────────────────────────────────────────────────
# 점수 체계 — backend 와 동일 (단일 진실의 원천 동기화)
# ─────────────────────────────────────────────────────────────────────────
CUBE_POINTS = 100        # 큐브 1개당 +100
COLLISION_PENALTY = 30   # 충돌 1회당 -30
FALL_PENALTY = 50        # 넘어짐 1회당 -50

# ─────────────────────────────────────────────────────────────────────────
# 충돌 / 넘어짐 감지 임계값 — 휴머노이드 H1 기준
# ─────────────────────────────────────────────────────────────────────────
#  Fall (state machine):
#    standing → fallen   : pelvis_z < FALL_Z 가 FALL_CONFIRM_S 동안 유지
#    fallen   → standing : pelvis_z > RECOVER_Z 가 RECOVER_CONFIRM_S 동안 유지
#
# Robot 별 stand height:
#   H1 (humanoid):  ~1.05m stand, ~0.50m 아래 = fall
#   Go2 (quadruped): ~0.32m stand, ~0.15m 아래 = fall (다리 꺾여 누움)
FALL_Z = 0.50              # m, H1 default (humanoid)
RECOVER_Z = 0.85           # m, H1 default
FALL_Z_BY_ROBOT = {
    "humanoid":  0.50,
    "quadruped": 0.15,   # Go2 정상 stand 0.30 → fall 시 0.15 이하
}
RECOVER_Z_BY_ROBOT = {
    "humanoid":  0.85,
    "quadruped": 0.25,   # Go2 stand 회복 0.25m 이상
}
# Standing 범위 (line 764 의 안정 standing 체크) — robot 별
STANDING_Z_RANGE_BY_ROBOT = {
    "humanoid":  (0.9, 1.3),    # H1 stand height
    "quadruped": (0.20, 0.50),  # Go2 stand height
}
FALL_CONFIRM_S = 0.3       # 임계 아래 유지 시간 — 잠깐 움푹 패임/spurious 거름
RECOVER_CONFIRM_S = 2.0    # 임계 위 유지 시간 — 다시 fall 감지 시작
#  Collision (velocity jolt + debounce):
#    |Δv|/Δt 가 ACCEL_THRESHOLD 초과 → 1회 충돌
COLLISION_ACCEL = 8.0      # m/s² 절댓값 — 보수적, 정책 정상 가속은 ~2~3 m/s²
COLLISION_DEBOUNCE_S = 0.6 # 같은 충돌 중복 차단


# Isaac Sim 부팅 (다른 isaac import 전에)
try:
    from isaacsim import SimulationApp   # 5.x
except ImportError:
    from omni.isaac.kit import SimulationApp   # 4.x

sim_app = SimulationApp({
    "headless": ARGS.headless,
    "width": 1920,
    "height": 1080,
    "renderer": "RaytracedLighting",
    # RTX 2.0 (rt2) 만 활성. rt (1.0) + pt 끔. rendermode 는 RaytracedLighting.
    "extra_args": [
        "--/persistent/rtx/modes/rt/enabled=false",
        "--/persistent/rtx/modes/rt2/enabled=true",
        "--/persistent/rtx/modes/pt/enabled=false",
        "--/rtx/rendermode=RaytracedLighting",
    ],
})
# RTX 설정 적용 확인
try:
    import carb.settings as _carb_dbg
    _s = _carb_dbg.get_settings()
    print(f"[boot] /persistent/rtx/modes/rt/enabled  = {_s.get('/persistent/rtx/modes/rt/enabled')}")
    print(f"[boot] /persistent/rtx/modes/rt2/enabled = {_s.get('/persistent/rtx/modes/rt2/enabled')}")
    print(f"[boot] /persistent/rtx/modes/pt/enabled  = {_s.get('/persistent/rtx/modes/pt/enabled')}")
    print(f"[boot] /rtx/rendermode                   = {_s.get('/rtx/rendermode')}")
    # ⚠️ 저장된(persistent) 렌더 설정이 command-line --/rtx/rendermode 를 덮어써
    #    RealTimePathTracing 으로 뜨는 경우가 있음 (무거운 패스트레이싱 → 프레임 드랍/버벅임).
    #    부팅 후 carb 로 직접 재설정해 RaytracedLighting 을 강제한다.
    if _s.get('/rtx/rendermode') != "RaytracedLighting":
        _s.set('/rtx/rendermode', 'RaytracedLighting')
        _s.set('/persistent/rtx/modes/pt/enabled', False)
        _s.set('/persistent/rtx/modes/rt2/enabled', True)
        print(f"[boot] ⚙️ rendermode 강제 재설정 → {_s.get('/rtx/rendermode')} (PathTracing 회피)")
except Exception as _e:
    print(f"[boot] RTX settings 확인 실패 (무시): {_e}")


def _maximize_main_window():
    """Isaac Sim 메인 윈도우를 OS 단에서 최대화 (Windows 만).

    SimulationApp 의 width/height 는 초기 크기. 최대화는 OS API 호출 필요.
    OBS 캡처 / 운영자 화면 송출 시 일관된 레이아웃 보장.
    """
    try:
        import platform, ctypes
        if platform.system() != "Windows":
            return
        user32 = ctypes.windll.user32
        EnumWindowsProc = ctypes.WINFUNCTYPE(
            ctypes.c_bool, ctypes.c_int, ctypes.POINTER(ctypes.c_int)
        )
        candidates = ("Isaac Sim", "Omniverse Kit", "Kit ", "kit ")
        found_hwnd = [0]

        def callback(hwnd, _):
            if not user32.IsWindowVisible(hwnd):
                return True
            length = user32.GetWindowTextLengthW(hwnd) + 1
            buf = ctypes.create_unicode_buffer(length)
            user32.GetWindowTextW(hwnd, buf, length)
            title = buf.value
            if title and any(c in title for c in candidates):
                found_hwnd[0] = hwnd
                return False
            return True

        user32.EnumWindows(EnumWindowsProc(callback), 0)
        if found_hwnd[0]:
            user32.ShowWindow(found_hwnd[0], 3)   # SW_MAXIMIZE
            return True
        return False
    except Exception as e:
        print(f"[boot] 윈도우 최대화 시도 예외 (무시): {e}")
        return False


# ─── 부팅 후 표시 모드 분기 — 스트리밍(headless) vs 로컬 창(GUI) 구별 ───
if ARGS.headless:
    # 스트리밍 환경: 로컬 창 없음(정상). WebRTC 로 관전 — 창 찾기/최대화 시도 안 함.
    print("[boot] headless(스트리밍) 모드 — 로컬 창 없음. 브라우저 http://<IP>:5173/ 로 관전.")
else:
    import platform as _plat
    if _plat.system() == "Windows":
        # 로컬 GUI (Windows): 창 생성까지 몇 프레임 돌린 뒤 최대화 (재시도).
        _ok = False
        for _ in range(30):
            try:
                sim_app.update()
            except Exception:
                break
            if _maximize_main_window():
                print("[boot] Isaac Sim 로컬 창 최대화 완료 (GUI 모드)")
                _ok = True
                break
        if not _ok:
            print("[boot] Isaac Sim 창 자동 최대화 실패 — 작업표시줄에서 수동 최대화하세요.")
    else:
        # 비-Windows GUI (예: Linux + Moonlight): 창은 데스크톱 WM 이 관리.
        try:
            sim_app.update()
            sim_app.update()
        except Exception:
            pass
        print("[boot] GUI 모드 (비-Windows) — 데스크톱 창에서 확인.")


# Isaac Sim 모듈 (호환 imports)
import numpy as np
import torch
import omni

try:
    from isaacsim.core.api import World
except ImportError:
    from omni.isaac.core import World

try:
    from isaacsim.core.prims import SingleArticulation as Articulation
except ImportError:
    from omni.isaac.core.articulations import Articulation

try:
    from isaacsim.core.prims import SingleXFormPrim as XFormPrim
except ImportError:
    from omni.isaac.core.prims import XFormPrim

try:
    from isaacsim.core.utils.stage import add_reference_to_stage
except ImportError:
    from omni.isaac.core.utils.stage import add_reference_to_stage

try:
    from isaacsim.core.utils.types import ArticulationAction
except ImportError:
    from omni.isaac.core.utils.types import ArticulationAction


# 우리 모듈
sys.path.insert(0, str(Path(__file__).parent))
from observation import (
    build_default_joint_pos,
    compute_h1_observation,
    policy_output_to_joint_target,
    quat_to_yaw,
)
from cube_game import CubeGame
from waypoint_controller import waypoint_to_velocity_command
from path_planner import PathRouter
from game_agent import GameAgent
from height_scanner import HeightScanner
from backend_client import BackendClient
from particles import ParticleManager, team_color

# 모듈 전역 — Match 단위로 reset (시작 시 cleanup_all + Service 가 새 객체 안 만들기로).
_PARTICLE_MGR = ParticleManager()


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PHYSICS_DT = 1.0 / 200.0
RENDER_DT = 1.0 / 50.0
DECIMATION = 4

# Spawn Z = 1.05 — IsaacLab H1_CFG.init_state.pos 표준.
# default 자세 (knee 0.79, ankle -0.52 등) 에서 발바닥이 ground 에 닿는 높이.

# Spawn 프리셋 — (x, y, z, yaw_deg).
#   yaw_deg: 0° = +X 방향, 90° = +Y, 180° = -X, 270° = -Y (Z 축 회전).
#   chase 카메라는 spawn_yaw 방향 반대편 (robot 등 뒤) 으로 자동 회전.
SPAWN_PRESETS = {
    "south_east":   (10.0,  -11.82, 1.05, 130.0),   # SE 코너 → 단상 (NW) 바라봄
    "south_west":   (-10.0, -11.82, 1.05,  50.0),   # SW 코너 → 단상 (NE) 바라봄
    "south_center": (0.0,   -12.0,  1.05,  90.0),   # 남쪽 중앙 → 정북 바라봄
    "east_mid":     (12.0,    0.0,  1.05, 180.0),   # 동쪽 중앙 → 정서 바라봄
    "west_mid":     (-12.0,   0.0,  1.05,   0.0),   # 서쪽 중앙 → 정동 바라봄
}
SPAWN_PRESET_DEFAULT = "south_east"


def yaw_to_quat(yaw_deg: float) -> np.ndarray:
    """Yaw (Z 축 회전, deg) → quaternion [w, x, y, z]. USD/Isaac 컨벤션."""
    yaw_rad = math.radians(yaw_deg)
    return np.array([math.cos(yaw_rad / 2.0), 0.0, 0.0, math.sin(yaw_rad / 2.0)],
                    dtype=np.float32)


def get_spawn(preset_name: str) -> tuple[np.ndarray, np.ndarray, float]:
    """preset 이름 → (pos[3], quat[4], yaw_deg). 없는 이름이면 default 사용."""
    name = preset_name if preset_name in SPAWN_PRESETS else SPAWN_PRESET_DEFAULT
    if name != preset_name:
        print(f"[spawn] preset '{preset_name}' 없음 — '{name}' 사용")
    x, y, z, yaw_deg = SPAWN_PRESETS[name]
    return (np.array([x, y, z], dtype=np.float32), yaw_to_quat(yaw_deg), yaw_deg)

ROOT = Path(__file__).resolve().parent.parent


def resolve_map_path(map_id: Optional[str]) -> Path:
    """map_id → 맵 USD 파일 경로. 검색 우선순위:
       1) <maps_dir>/map_<id>_unpacked/map_<id>.usd  (편집용 unpacked 폴더)
       2) <maps_dir>/map_<id>.usd
       3) <maps_dir>/map_<id>.usda
       4) <maps_dir>/map_<id>.usdz  (기본 배포 형식)
    """
    mid = map_id or "basic"
    base = ROOT / ARGS.maps_dir
    candidates = [
        base / f"map_{mid}_unpacked" / f"map_{mid}.usd",
        base / f"map_{mid}.usd",
        base / f"map_{mid}.usda",
        base / f"map_{mid}.usdz",
    ]
    for p in candidates:
        if p.exists():
            return p
    # 다 없으면 fallback (에러 메시지에서 가장 흔한 .usdz 경로 표시)
    return base / f"map_{mid}.usdz"


def _deactivate_map_physics_scenes(stage, *map_roots) -> int:
    """맵 USD 가 자체적으로 들고 온 PhysicsScene prim 을 비활성화 → Isaac 물리씬 하나로 통일.

    맵(.usdz)에 PhysicsScene 이 들어있으면 Isaac 이 만드는 물리씬과 합쳐 2개 이상이 되어,
    PhysX 가 매 부팅 'Physics scenes stepping is not the same, ... per scene step is not
    yet supported' 빨간 [Error] 를 뱉음 (비치명적이나 혼란 유발). 맵쪽 씬을 끄면 Isaac 씬
    하나만 남아 경고가 사라지고, 물리도 학습과 동일한 Isaac 기준으로 통일됨.
    ⚠️ 데이터 주도 — 좌표/이름 하드코딩 없이 타입(PhysicsScene)으로 탐색하므로 어떤 맵이든
    (자체 씬이 있든 없든) 안전. Isaac 자체 씬(/physicsScene)은 맵 root 밖이라 영향 없음.
    """
    from pxr import Usd as _Usd
    targets = []
    for root in map_roots:
        prim = stage.GetPrimAtPath(root)
        if not prim or not prim.IsValid():
            continue
        for p in _Usd.PrimRange(prim):
            if p.GetTypeName() == "PhysicsScene":
                targets.append(p.GetPath())
    n = 0
    for path in targets:   # 수집 후 끔 (PrimRange 순회 중 변형 회피)
        sp = stage.GetPrimAtPath(path)
        if sp and sp.IsValid() and sp.IsActive():
            sp.SetActive(False)
            n += 1
            print(f"[setup] 맵 PhysicsScene 비활성화: {path} (Isaac 물리씬과 충돌 방지)")
    return n


def _normalize_robot_type(rt: Optional[str]) -> str:
    """robot_type 라벨 → 'humanoid' / 'quadruped' 영문 정규화.

    컨트롤 패널이 한글 라벨 ('사족보행', '휴머노이드') 보내는 경우 대응.
    매칭 안 되면 humanoid default.
    """
    if not rt:
        return "humanoid"
    s = str(rt).strip().lower()
    # 사족 — 한글 + 영문 변형 다 매칭
    if s in ("quadruped", "quadrupedal", "사족보행", "사족", "go2", "go-2", "고2"):
        return "quadruped"
    # 휴머노이드 — 명시적
    if s in ("humanoid", "휴머노이드", "h1", "이족", "이족보행"):
        return "humanoid"
    return "humanoid"  # default fallback


def resolve_team_pt(team_id: Optional[str], robot_type: str = "humanoid") -> Path:
    """team_id + robot_type → 사용할 .pt 파일 경로.

    ★ 2026-06-02: 파일명 고정(policy.pt) 폐기. **폴더당 .pt 1개** 가정하고 그
    파일을 *이름 무관하게* 사용 — 팀별로 'team01_h1.pt' 처럼 받아도 동작하고
    어떤 파일인지 헷갈리지 않음. 탐색 순서:
      humanoid : pt/h1/*.pt → pt/humanoid/*.pt → pt/*.pt (legacy)
      quadruped: pt/go2/*.pt → pt/quadruped/*.pt → pt/*.pt (legacy)
    한 폴더에 .pt 가 여러 개면 이름 정렬 첫 번째 (원칙: 폴더당 1개만 배치).
    """
    base = ROOT / ARGS.teams_dir / (team_id or "") / "pt"
    rt = _normalize_robot_type(robot_type)
    subdirs = ["go2", "quadruped"] if rt == "quadruped" else ["h1", "humanoid"]

    def _single_pt(d: Path) -> Optional[Path]:
        if not d.is_dir():
            return None
        pts = sorted(d.glob("*.pt"))
        if not pts:
            return None
        if len(pts) > 1:
            print(f"[setup] ⚠️ {d} 에 .pt {len(pts)}개 — 첫 번째 사용: {pts[0].name} "
                  f"(폴더당 1개만 두세요)")
        return pts[0]

    for sub in subdirs:
        f = _single_pt(base / sub)
        if f is not None:
            return f
    f = _single_pt(base)            # legacy: pt/ 직속 단일 .pt
    if f is not None:
        return f
    return base / "policy.pt"        # 없음 — 옛 기본 경로 (load 시 에러로 명확히)


class TeamRobot:
    """한 팀: 로봇 + 정책 + 게임 + LLM.

    Note: H1 USD 의 add_reference_to_stage 는 caller (Match.setup) 가 미리 수행.
    여기서는 이미 존재하는 prim 을 Articulation 으로 wrap 만 함.
    이렇게 분리해야 setup 중간에 world.reset() 으로 physics 재초기화 가능 (멀티 매치 대응).
    """

    def __init__(
        self,
        side: str,
        team_name: str,
        strategy: str,
        spawn_world_pos: np.ndarray,
        spawn_world_quat: np.ndarray,
        spawn_yaw_deg: float,
        robot_prim_path: str,
        cube_root_path: str,
        policy_pt_path: str,
        api_key: str,
        time_limit: float,
        collect_radius: float,
        map_image_bytes: Optional[list] = None,   # list[bytes] — LLM 멀티 이미지
        robot_type: str = "humanoid",             # "humanoid" 또는 "quadruped"
    ):
        self.side = side
        self.team_name = team_name
        # robot_type 은 init 초반에 저장 — articulation prim path / action dim 분기용
        self.robot_type = (robot_type or "humanoid").lower()
        if self.robot_type not in ("humanoid", "quadruped"):
            print(f"[{side}] ⚠️ unknown robot_type={robot_type!r} → humanoid default")
            self.robot_type = "humanoid"
        self.robot_prim_path = robot_prim_path
        self.spawn_pos = spawn_world_pos
        self.spawn_quat = spawn_world_quat
        self.spawn_yaw_deg = spawn_yaw_deg
        self.map_image_bytes = map_image_bytes

        # Articulation root prim path — robot 종류에 따라 다름:
        #   - H1 (humanoid): USD default prim 자체가 articulation root.
        #   - Go2 (quadruped): /Go2/base 가 articulation root (USD 안 hierarchy).
        if self.robot_type == "quadruped":
            articulation_path = f"{robot_prim_path}/base"
        else:
            articulation_path = robot_prim_path
        print(f"[{side}] Articulation wrap path: {articulation_path}")

        # prim 은 caller 가 add_reference_to_stage 로 이미 추가됨.
        # world.reset() 후 호출되므로 metadata 가 valid.
        self.robot = Articulation(
            prim_path=articulation_path,
            name=f"{self.robot_type}_{side}",
            position=spawn_world_pos,
            orientation=spawn_world_quat,
        )
        # 후속 코드들이 robot_prim_path 로 stage traversal 할 때 articulation root
        # 가 진짜 어디인지 알아야 정확. articulation_path 도 따로 저장.
        self.articulation_path = articulation_path

        # Solver iteration count — 침투(penetration) 방지를 위해 pos iter ↑.
        # 학습환경 H1_CFG 는 4/4 인데 deployment 에선 stair edge 침투 문제가 커서
        # pos iter 16 으로 ↑. constraint solver 가 충돌 깊이 더 세게 해소.
        # vel iter 는 4 유지 (학습 일관성). robot CCD 도 같이 켜서 빠른 발 stair
        # edge 통과 방지.
        try:
            import omni.usd
            from pxr import PhysxSchema, UsdPhysics, Usd
            _stage = omni.usd.get_context().get_stage()
            # ArticulationAPI 는 articulation root prim 에만 — robot_type 따라 다름.
            _art_prim = _stage.GetPrimAtPath(articulation_path)
            if _art_prim and _art_prim.IsValid():
                _physx_api = PhysxSchema.PhysxArticulationAPI(_art_prim)
                if not _physx_api:
                    _physx_api = PhysxSchema.PhysxArticulationAPI.Apply(_art_prim)
                _physx_api.GetSolverPositionIterationCountAttr().Set(16)
                _physx_api.GetSolverVelocityIterationCountAttr().Set(4)
                print(f"[{side}] solver iter set (pos=16, vel=4) — 침투 방지")

            # CCD enable — robot 전체 subtree (robot_prim_path 부터) 의 RigidBody.
            # articulation root 의 자식 prim 도 다 포함되어야 발/다리 RigidBody 잡힘.
            _root_prim = _stage.GetPrimAtPath(robot_prim_path)
            if _root_prim and _root_prim.IsValid():
                ccd_count = 0
                for desc in Usd.PrimRange(_root_prim):
                    if not desc.HasAPI(UsdPhysics.RigidBodyAPI):
                        continue
                    try:
                        rb_physx = PhysxSchema.PhysxRigidBodyAPI(desc)
                        if not rb_physx:
                            rb_physx = PhysxSchema.PhysxRigidBodyAPI.Apply(desc)
                        rb_physx.GetEnableCCDAttr().Set(True)
                        ccd_count += 1
                    except Exception:
                        pass
                if ccd_count:
                    print(f"[{side}] CCD enable — {ccd_count}개 RigidBody (빠른 발 stair 침투 방지)")
        except Exception as e:
            print(f"[{side}] ⚠️ solver/CCD set 실패: {e}")

        self.policy = torch.jit.load(policy_pt_path, map_location=DEVICE).eval()

        # Policy input_dim 으로 obs_mode 자동 결정.
        # 69  = IsaacLab H1FlatEnvCfg  (Stage 1~1.7, height_scan 없음)
        # 256 = IsaacLab H1RoughEnvCfg (Stage 2+,  height_scan 187 포함)
        in_dim = None
        out_dim = None
        try:
            for _n, _p in self.policy.named_parameters():
                if "weight" in _n and len(_p.shape) == 2:
                    if in_dim is None:
                        in_dim = int(_p.shape[1])
                    out_dim = int(_p.shape[0])
        except Exception as e:
            print(f"[{side}] policy 차원 분석 실패: {e}")

        # obs_mode — robot 종류별 dim 따라 분기:
        #   H1  Flat=69,  Rough=256 (joint 19 × 3 + 12 + 187)
        #   Go2 Flat=48,  Rough=235 (joint 12 × 3 + 12 + 187)
        if in_dim in (69, 48):
            self.obs_mode = "flat"
        elif in_dim in (256, 235):
            self.obs_mode = "rough"
        else:
            self.obs_mode = "unknown"

        # robot_type 검증 — policy output_dim 으로 자동 감지 vs 초기 명시 robot_type.
        if out_dim == 19:
            policy_robot = "humanoid"
        elif out_dim == 12:
            policy_robot = "quadruped"
        else:
            policy_robot = "unknown"

        print(f"[{side}] policy 로드: {policy_pt_path}")
        print(f"[{side}]   input_dim={in_dim}, output_dim={out_dim} → obs_mode={self.obs_mode}, "
              f"robot={self.robot_type} (policy={policy_robot})")
        if policy_robot == "unknown":
            print(f"[{side}]   ⚠️ output {out_dim} 이 H1(19)/Go2(12) 둘 다 아님 — 호환 X")
        elif policy_robot != self.robot_type:
            print(f"[{side}]   ⚠️ robot_type mismatch — control panel={self.robot_type}, "
                  f"policy={policy_robot}. 컨트롤 패널 설정 또는 policy.pt 위치 확인 필요.")
        if self.obs_mode == "unknown":
            print(f"[{side}]   ⚠️ input {in_dim} 이 69/256/48/235 어디에도 안 맞음 — policy_step 실패 예상")

        # action dim + action_scale — robot_type 따라 (학습 cfg 와 일치):
        #   H1:  action_dim=19, action_scale=0.5
        #   Go2: action_dim=12, action_scale=0.25 ← Go2 더 부드러운 학습
        self.action_dim = 12 if self.robot_type == "quadruped" else 19
        self.action_scale = 0.25 if self.robot_type == "quadruped" else 0.5

        # Fall 감지 threshold — robot 별 stand height 다름.
        # H1 stand=1.05m FALL_Z=0.5, Go2 stand=0.30m FALL_Z=0.15
        self.fall_z    = FALL_Z_BY_ROBOT.get(self.robot_type, FALL_Z)
        self.recover_z = RECOVER_Z_BY_ROBOT.get(self.robot_type, RECOVER_Z)
        self.standing_z_min, self.standing_z_max = STANDING_Z_RANGE_BY_ROBOT.get(
            self.robot_type, (0.9, 1.3)
        )

        # default joint pos — robot_type 따라 H1/Go2 패턴 선택
        self.default_joint_pos = build_default_joint_pos(
            list(self.robot.dof_names), robot_type=self.robot_type
        )

        # Height scan 은 rough 일 때만 활성.
        self.scanner = HeightScanner() if self.obs_mode == "rough" else None
        self.cube_root_path = cube_root_path
        self.cube_game: Optional[CubeGame] = None
        self.agent: Optional[GameAgent] = None
        self.api_key = api_key
        self.strategy = strategy

        self.velocity_cmd = np.zeros(3, dtype=np.float32)
        self.last_action_np = np.zeros(self.action_dim, dtype=np.float32)

        self.time_limit = time_limit
        self.collect_radius = collect_radius

        # 누적 카운트 (state report 시 × 점수단위 로 변환)
        self.collision_count = 0
        self.fall_count = 0
        self.current_phase: str = ""   # planning 전/early-return 시 enrich AttributeError 방지
        self._last_xyz = None          # 이벤트 위치 컨텍스트 (game_step 마다 갱신)
        # Fall state machine
        self.fall_state: str = "standing"
        self._fall_below_since: Optional[float] = None
        self._fall_above_since: Optional[float] = None
        # 운영 안전망 — fall/stuck 너무 오래 시 spawn reset
        self._fallen_since: Optional[float] = None     # fallen 진입 시점 (elapsed)
        # 접힘 (tilted + immobile) 감지 — climb 도중 멈춤 회복용
        self._folded_since: Optional[float] = None
        self._last_pos_for_folded: Optional[tuple] = None
        self._last_pos_for_folded_t: Optional[float] = None
        # Climb-stuck 감지 — ramp_up/down phase 동안 진행 정체 시 reset
        self.current_phase: str = ""
        self._climb_start_pos: Optional[tuple] = None
        self._climb_start_t: Optional[float] = None
        # 연속 STUCK 감지 — 물리 끼임 spawn reset 트리거
        self._stuck_count: int = 0
        self._last_stuck_t: Optional[float] = None
        # Collision (velocity jolt) state
        self._prev_lin_vel: Optional[np.ndarray] = None
        self._prev_lin_vel_t: Optional[float] = None
        self._last_collision_t: float = -100.0
        # ★ 차량 자동회피 제거 (2026-05-28) — _reactive_until_t 도 함께 제거.
        #   차량 회피는 학생 LLM 전략 책임 (waypoint 우회 / skip / 후진 등).
        # ★ 차량 충돌 시 2초 지연 reset — 충돌 → 시각적 피드백 (넘어짐) → reset.
        #   {"at": elapsed_target, "reason": str, "detail": dict} or None
        self._pending_car_reset: Optional[dict] = None
        # ★ Cube 수집 직후 안정화 — 박스 위 momentum 으로 가장자리 fall 방지.
        #   [0~0.3s] full freeze (vx=wz=0) — momentum 차단
        #   [0.3~0.6s] vx=0 유지, wz ±0.7 허용 — 다음 target 으로 회전
        self._post_collect_until_t: float = -100.0
        self._post_collect_freeze_until_t: float = -100.0
        # ★ 2026-06-02: post-climb freeze 제거. 어느 rz 임계(중턱 1.30/안착 1.45)든
        #   등반 모션 중 hard freeze(vx=wz=0) 가 "올라가려다 멈춤→추락" 유발.
        #   (사용자: "프리즈 빼라, 반대편 overshoot 추락은 감수.") climb momentum
        #   (vx 0.5) 유지로 올라타는 것 우선 — overshoot 는 box_traverse 저속캡만 담당.

    def setup_after_reset(self, stage):
        # IsaacLab init_state 미러링 — default joint pose 로 초기화.
        # USD default (joint=0) 로 두면 정책이 학습 때 본 적 없는 obs 받아 쓰러짐.
        # Go2 의 경우 USD default = 다리 펴진 자세 (thigh=0, calf=0) → spawn z=0.55
        # 에서 foot 이 ground 침투 → 첫 step 에 ang_vel spike → 뒤집힘.
        # → set_world_pose + set_joint_positions + set_velocity(0) 3종 세트로 강제.
        try:
            # 1. 정확한 spawn pose 강제 (world.reset() 으로 날아갔을 수 있음)
            self.robot.set_world_pose(self.spawn_pos, self.spawn_quat)
            # 2. default joint pose 적용 (sit pose for Go2)
            self.robot.set_joint_positions(self.default_joint_pos)
            self.robot.set_joint_velocities(np.zeros(self.action_dim, dtype=np.float32))
            # 3. base velocity 0 — 자유낙하 momentum 제거
            try:
                self.robot.set_linear_velocity(np.zeros(3, dtype=np.float32))
                self.robot.set_angular_velocity(np.zeros(3, dtype=np.float32))
            except Exception:
                pass
            print(f"[{self.side}] default pose + spawn 위치 강제 적용 완료 "
                  f"(pos={self.spawn_pos[:3]}, joint_dim={self.action_dim})")
        except Exception as e:
            print(f"[{self.side}] ⚠️ default pose 적용 실패: {e}")

        # PD gains + effort limits — IsaacLab ImplicitActuatorCfg 미러링.
        # H1 (humanoid) — H1_CFG 의 ImplicitActuator:
        #   Legs:  kp=150/200, kd=5,  effort=300
        #   Ankle: kp=20,      kd=4,  effort=100
        #   Arms:  kp=40,      kd=10, effort=300
        # Go2 (quadruped) — UnitreeGo2 의 ImplicitActuator (모든 joint 동일):
        #   hip/thigh/calf: kp=25, kd=0.5, effort=23.5
        # PD gain 0 이면 motor 동작 X → action 줘도 robot 안 움직임.
        try:
            dof_names = list(self.robot.dof_names)
            n = len(dof_names)
            self.kps = np.zeros(n, dtype=np.float32)
            self.kds = np.zeros(n, dtype=np.float32)
            self.effort_limits = np.zeros(n, dtype=np.float32)

            if self.robot_type == "quadruped":
                # Go2 — UnitreeGo2 ImplicitActuator base_legs (hip/thigh/calf 동일)
                for i, name in enumerate(dof_names):
                    if name.endswith(("_hip_joint", "_thigh_joint", "_calf_joint")):
                        self.kps[i], self.kds[i], self.effort_limits[i] = 25.0, 0.5, 23.5
                    else:
                        # default — 그래도 0 보단 동작 가능하게
                        self.kps[i], self.kds[i], self.effort_limits[i] = 25.0, 0.5, 23.5
                        print(f"[{self.side}] ⚠️ unknown Go2 joint for PD: {name}")
            else:
                # H1 — H1_CFG ImplicitActuator
                for i, name in enumerate(dof_names):
                    if name.endswith("_hip_yaw") or name.endswith("_hip_roll"):
                        self.kps[i], self.kds[i], self.effort_limits[i] = 150.0, 5.0, 300.0
                    elif name.endswith("_hip_pitch") or name.endswith("_knee") or name == "torso":
                        self.kps[i], self.kds[i], self.effort_limits[i] = 200.0, 5.0, 300.0
                    elif name.endswith("_ankle"):
                        self.kps[i], self.kds[i], self.effort_limits[i] = 20.0, 4.0, 100.0
                    elif "_shoulder" in name or name.endswith("_elbow"):
                        self.kps[i], self.kds[i], self.effort_limits[i] = 40.0, 10.0, 300.0
                    else:
                        self.kps[i], self.kds[i], self.effort_limits[i] = 100.0, 5.0, 100.0
                        print(f"[{self.side}] ⚠️ unknown H1 joint for PD: {name}")

            # IsaacLab ImplicitActuator 는 PhysX drive PD 사용 (implicit integration).
            # 외부에서 effort 계산 X — stiffness/damping 을 articulation drive 에 set 하고
            # apply_action(joint_positions=target) 으로 target 만 보내면 PhysX 가 PD 적용.
            ctrl = self.robot.get_articulation_controller()
            ctrl.set_gains(kps=self.kps, kds=self.kds)
            # effort_limit 도 drive 의 max force 로 set (있으면)
            try:
                ctrl.set_max_efforts(self.effort_limits)
            except Exception:
                pass  # API 없으면 무시 (drive 의 default maxForce 사용)
            print(f"[{self.side}] PD gains 준비 완료 ({self.robot_type}, "
                  f"kp_range=[{self.kps.min():.1f},{self.kps.max():.1f}], "
                  f"kd_range=[{self.kds.min():.2f},{self.kds.max():.2f}])")
        except Exception as e:
            print(f"[{self.side}] ⚠️ PD gains 적용 실패: {e}")

        self.cube_game = CubeGame(
            stage=stage,
            cube_root_path=self.cube_root_path,
            collect_radius=self.collect_radius,
            time_limit=self.time_limit,
        )
        print(f"[{self.side}] 큐브 {len(self.cube_game.cubes)}개 추출")
        for c in self.cube_game.cubes:
            # _cube_category 와 동일 임계값 (z<0.4=GROUND, z<0.7=ON-BOX-SMALL, else HIGH/PLATFORM)
            ground = "GROUND" if c.z < 0.4 else ("BOX-LOW" if c.z < 0.7 else "HIGH/PLATFORM")
            print(f"[{self.side}]   id={c.id:2d} pos=({c.pos_xy[0]:6.2f},{c.pos_xy[1]:6.2f}) z={c.z:.2f}  [{ground}]")
        print(f"[{self.side}] 장애물 {len(self.cube_game.obstacles)}개 추출")
        for ob in self.cube_game.obstacles:
            print(f"[{self.side}]   [{ob.kind:6s}] {ob.name}: pos=({ob.pos_xy[0]:6.2f},{ob.pos_xy[1]:6.2f}) r={ob.radius:.2f}")

        print(f"[{self.side}] 차량 경로 {len(self.cube_game.car_route)}점, 초기 위치={self.cube_game.car_position}")

        # PathRouter — A* 그리드 기반 ground 우회. 인스턴스당 1회 빌드 (캐시).
        # robot_type 전달 → box inflate radius 분기 (Go2 면 좁은 통로 활용 가능).
        self.path_router = PathRouter(
            climbs=[ob for ob in self.cube_game.obstacles if ob.kind == "climb"],
            platforms=[ob for ob in self.cube_game.obstacles if ob.kind == "platform"],
            blocks=[ob for ob in self.cube_game.obstacles if ob.kind == "block"],
            climb_entries=self.cube_game.climb_entries,
            robot_type=self.robot_type,
        )

        self.agent = GameAgent(
            team_name=self.team_name,
            strategy=self.strategy,
            cubes=self.cube_game.cubes,
            spawn_pos=(float(self.spawn_pos[0]), float(self.spawn_pos[1])),
            api_key=self.api_key,
            obstacles=self.cube_game.obstacles,
            car_route=self.cube_game.car_route,
            climb_entries=self.cube_game.climb_entries,   # LLM 경로 계획용 marker 정보
            maze_region=self.cube_game.maze_region,       # Plane_maze 영역 — 박스미로/평지 구분
            map_image_bytes=self.map_image_bytes,         # 초기 LLM 호출용 (멀티모달)
            robot_type=self.robot_type,
            obs_mode=self.obs_mode,
            side=self.side,   # 로그 prefix 블루팀/레드팀
        )

        init_plan = self.agent.initial_plan_sync()
        print(f"[{self.side}] LLM 초기: {init_plan.get('reasoning', 'N/A')[:80]}")

        # velocity_cmd 는 0 (stand) 으로 유지 — begin_play 대기 동안 walk 명령 X.
        # 메인 루프 진입 후 매 step 에서 _update_velocity_cmd_from_waypoint() 호출됨.
        self.velocity_cmd = np.zeros(3, dtype=np.float32)

    def policy_step(self):
        """정책 1 step. 50Hz. 실패해도 게임 진행 중단 X — 경고 1회 출력 후 skip."""
        try:
            base_pos, base_quat = self.robot.get_world_pose()
            base_pos = np.asarray(base_pos, dtype=np.float32)
            base_quat = np.asarray(base_quat, dtype=np.float32)

            base_lin_vel_w = np.asarray(self.robot.get_linear_velocity(), dtype=np.float32)
            base_ang_vel_w = np.asarray(self.robot.get_angular_velocity(), dtype=np.float32)
            joint_pos = np.asarray(self.robot.get_joint_positions(), dtype=np.float32)
            joint_vel = np.asarray(self.robot.get_joint_velocities(), dtype=np.float32)

            height_hits = self.scanner.scan(base_pos, base_quat) if self.scanner is not None else None

            obs = compute_h1_observation(
                base_lin_vel_w=base_lin_vel_w,
                base_ang_vel_w=base_ang_vel_w,
                base_quat_w=base_quat,
                base_pos_w=base_pos,
                joint_pos=joint_pos,
                joint_vel=joint_vel,
                default_joint_pos=self.default_joint_pos,
                velocity_command=self.velocity_cmd,
                last_action=self.last_action_np,
                height_scan_hits=height_hits,
                device=DEVICE,
            )

            with torch.no_grad():
                action = self.policy(obs.unsqueeze(0)).squeeze(0)
            action_np = action.detach().cpu().numpy().astype(np.float32)

            # 첫 성공 호출 1회 — obs 분해 dump (학습환경 분포와 비교용)
            if not getattr(self, '_policy_ok_logged', False):
                print(f"[{self.side}] ✓ policy_step 첫 성공: "
                      f"obs={tuple(obs.shape)}, action={tuple(action.shape)}, mode={self.obs_mode}")
                np.set_printoptions(precision=3, suppress=True)
                obs_np = obs.cpu().numpy()
                print(f"[{self.side}]   base_quat (w,x,y,z) = {base_quat}")
                print(f"[{self.side}]   base_lin_vel_w     = {base_lin_vel_w}")
                print(f"[{self.side}]   base_ang_vel_w     = {base_ang_vel_w}")
                print(f"[{self.side}]   obs[0:3]  base_lin_vel_b    = {obs_np[0:3]}")
                print(f"[{self.side}]   obs[3:6]  base_ang_vel_b    = {obs_np[3:6]}")
                print(f"[{self.side}]   obs[6:9]  projected_gravity = {obs_np[6:9]}   (expect ≈ [0,0,-1])")
                print(f"[{self.side}]   obs[9:12] velocity_cmd      = {obs_np[9:12]}")
                print(f"[{self.side}]   obs[12:31] joint_pos_rel    = {obs_np[12:31]}")
                print(f"[{self.side}]   obs[31:50] joint_vel        = {obs_np[31:50]}")
                print(f"[{self.side}]   obs[50:69] last_action      = {obs_np[50:69]}")
                print(f"[{self.side}]   action_np = {action_np}")
                self._policy_ok_logged = True

            # IsaacLab ImplicitActuator 미러링 — position target 만 보내고 PhysX drive 가 PD 적용.
            # action_scale 은 robot 별 학습 cfg 와 일치:
            #   H1 (humanoid):  0.5  (IsaacLab H1RoughEnvCfg JointPositionActionCfg)
            #   Go2 (quadruped): 0.25 (IsaacLab UnitreeGo2RoughEnvCfg)
            # 잘못된 scale → 학습 분포 밖 torque → 자세 무너짐.
            target = self.default_joint_pos + self.action_scale * action_np
            self.robot.apply_action(ArticulationAction(joint_positions=target.astype(np.float32)))
            self.last_action_np = action_np
        except Exception as e:
            # 정책 입력 차원 불일치 / joint order 불일치 등 — 게임은 계속 진행.
            # 같은 에러로 콘솔 도배되지 않게 1회만 출력.
            if not getattr(self, '_policy_warned', False):
                print(f"[{self.side}] ⚠️ policy_step 실패 (이후 동일 에러는 숨김): "
                      f"{type(e).__name__}: {str(e)[:200]}")
                try:
                    print(f"[{self.side}]   obs.shape={tuple(obs.shape)}, "
                          f"joint_pos.shape={joint_pos.shape}, "
                          f"mode={self.obs_mode}, "
                          f"dof_names({len(self.robot.dof_names)})={list(self.robot.dof_names)}")
                except Exception:
                    pass
                print(f"[{self.side}] → 로봇은 움직이지 않지만 게임 파이프라인은 계속됨.")
                self._policy_warned = True

    def game_step(self, elapsed: float) -> list[dict]:
        """게임 1 step. cube + fall + collision 감지. 정규화된 이벤트 리스트 반환."""
        base_pos, _ = self.robot.get_world_pose()
        base_pos = np.asarray(base_pos, dtype=np.float32)
        robot_xy = (float(base_pos[0]), float(base_pos[1]))
        robot_xyz = (float(base_pos[0]), float(base_pos[1]), float(base_pos[2]))
        self._last_xyz = robot_xyz   # 이벤트 enrich/위치 스냅샷용 (판정·분석·replay)

        # ★ 차량 이동 — 아래 early-return(climb-stuck 모니터링/folded/pending reset 등)에
        #   막히지 않도록 가장 먼저, 매 step 무조건 1회 갱신. (차량은 멈추지 않고 계속 주행.)
        if self.cube_game.car_prim_path and self.cube_game.car_route:
            self.cube_game._step_car_motion(elapsed, speed=0.8)

        # ★ 차량 충돌 pending reset (2초 지연) 처리 — 충돌 → knockback 으로 팅겨나감 → reset.
        #   대기 중: velocity_cmd=0 (정책이 걷지 않게) 단 knockback 임펄스는 물리적으로
        #   작용해 robot 이 튕겨/구름. 새 감지 / cube 수집 / fall 처리 skip.
        #   2초 경과 후 실제 _reset_to_spawn 실행.
        if self._pending_car_reset is not None:
            self.velocity_cmd[:] = 0.0
            if elapsed >= self._pending_car_reset["at"]:
                pending = self._pending_car_reset
                self._pending_car_reset = None
                self._reset_to_spawn(reason=pending["reason"],
                                      detail=pending["detail"],
                                      add_fall_penalty=False)
            return []

        # Fall-out guard — ground 아래로 떨어지면 spawn 위치로 reset + fall penalty 부여.
        # map_basic 의 floor edge / 큐브 collision 통과 등으로 robot 가 z<0 빠지는 케이스.
        # 무한 fall 방지 + 게임 진행 유지.
        if base_pos[2] < -0.5:
            ev = self._reset_to_spawn(reason="fall_out", detail={"z": float(base_pos[2])})
            return [ev] if ev else []

        # 운영 안전망 — fall_state=fallen 5초+ 시 spawn reset (학생 정책이 회복 학습 안 됨 대비)
        if self.fall_state == "fallen":
            if self._fallen_since is None:
                self._fallen_since = elapsed
            elif elapsed - self._fallen_since > 5.0:
                ev = self._reset_to_spawn(reason="fall_timeout",
                                           detail={"fallen_duration": elapsed - self._fallen_since})
                self._fallen_since = None
                return [ev] if ev else []
        else:
            self._fallen_since = None

        # 접힘 (folded) 감지 — climb 도중 자세 깨진 채 안 움직이면 reset.
        # 3가지 deformity 신호 (OR):
        #   (1) tilted: projected_gravity_xy² > 0.12 (몸 자체가 기울어짐 ≥ 20°)
        #   (2) contorted: 관절 default 에서 총 deviation > 8 rad (다리 꺾임 등)
        #   (3) collapsed: pelvis z < 0.65 (default standing ~1.05m → 무릎으로 주저앉음)
        # 정지 조건 (1초간 5cm 이내) 와 함께 timeout 분기:
        #   - contorted/collapsed → 1.0s (관절 꺾인 자세는 회복 불가, 즉시 reset)
        #   - tilted 만 → 3.0s (단순 기울임은 복구 시간 줌)
        try:
            base_quat = self.robot.get_world_pose()[1]
            # quat (w,x,y,z) → projected_gravity_z_body 의 xy 성분
            # standing 시 [0,0,-1], tilted 시 xy 성분 커짐
            qw, qx, qy, qz = float(base_quat[0]), float(base_quat[1]), float(base_quat[2]), float(base_quat[3])
            # body 기준 gravity (R^T * [0,0,-1])
            pg_x = -2.0 * (qx * qz - qw * qy)
            pg_y = -2.0 * (qy * qz + qw * qx)
            tilted = (pg_x * pg_x + pg_y * pg_y) > 0.12   # |xy| > 0.35 ≈ 20° 기울기 +
        except Exception:
            tilted = False

        # 관절 deformity — default joint pose 와 sum(|q - q_default|) > 5 rad 이면
        # 다리/팔이 비정상 위치 (계단 위 접힘 / 등으로 누워서 다리 위로 꺾인 케이스 등).
        # 임계 8→5 ↓: 정상 walking 도 2~3 rad 편차. 접힘은 5+ rad 면 명확.
        try:
            q = np.asarray(self.robot.get_joint_positions(), dtype=np.float32)
            joint_dev = float(np.sum(np.abs(q - self.default_joint_pos)))
            contorted = joint_dev > 5.0
        except Exception:
            joint_dev = 0.0
            contorted = False

        # 골반 주저앉음 — robot 별 standing 의 ~60% 이하면 collapsed
        #   H1 stand=1.05m → collapsed < 0.65m
        #   Go2 stand=0.30m → collapsed < 0.18m
        collapsed_z = 0.65 if self.robot_type == "humanoid" else 0.18
        collapsed = float(base_pos[2]) < collapsed_z

        # 이동 거리 체크 (1초 윈도우)
        if self._last_pos_for_folded is None or self._last_pos_for_folded_t is None:
            self._last_pos_for_folded = (robot_xyz[0], robot_xyz[1], robot_xyz[2])
            self._last_pos_for_folded_t = elapsed
            moved_recently = True
        elif elapsed - self._last_pos_for_folded_t > 1.0:
            dx = robot_xyz[0] - self._last_pos_for_folded[0]
            dy = robot_xyz[1] - self._last_pos_for_folded[1]
            dz = robot_xyz[2] - self._last_pos_for_folded[2]
            moved = (dx * dx + dy * dy + dz * dz) ** 0.5
            self._last_pos_for_folded = (robot_xyz[0], robot_xyz[1], robot_xyz[2])
            self._last_pos_for_folded_t = elapsed
            moved_recently = moved > 0.05
        else:
            moved_recently = True

        deformed = tilted or contorted or collapsed
        if deformed and not moved_recently and self.fall_state != "fallen":
            if self._folded_since is None:
                self._folded_since = elapsed
            else:
                # contorted/collapsed 는 회복 불가 → 1초만 기다림. tilted 단독은 3초.
                timeout = 1.0 if (contorted or collapsed) else 3.0
                if elapsed - self._folded_since > timeout:
                    reasons = []
                    if tilted: reasons.append("tilted")
                    if contorted: reasons.append(f"contorted(j={joint_dev:.1f})")
                    if collapsed: reasons.append(f"collapsed(z={float(base_pos[2]):.2f})")
                    print(f"[{self.side}] folded reset → {','.join(reasons)} "
                          f"({elapsed - self._folded_since:.1f}s)")
                    ev = self._reset_to_spawn(reason="folded_timeout",
                                              detail={"duration": elapsed - self._folded_since,
                                                      "pg_xy_sq": pg_x * pg_x + pg_y * pg_y,
                                                      "joint_dev": joint_dev,
                                                      "pelvis_z": float(base_pos[2]),
                                                      "tilted": tilted,
                                                      "contorted": contorted,
                                                      "collapsed": collapsed},
                                              add_fall_penalty=False)
                    self._folded_since = None
                    return [ev] if ev else []
        else:
            self._folded_since = None

        # Climb-stuck 감지 — ramp_up / ramp_down / to_cube_after_ascent phase 동안
        # 진행 정체면 reset. climb 단계는 본질적으로 진행하는 동작이라 정체 = 끼인 것.
        # ground phase (direct/to_marker) 는 천천히 회피하는 정상 패턴이라 영향 X.
        #
        # 단계별 임계:
        #  - to_top_descent (단상 위 → stairs top): robot 이 단상 가장자리 접근 시
        #    정책이 안전상 살짝 멈추는 게 정상 → 5s / 0.2m (관대)
        #  - 그 외 climb phase: 3s / 0.3m (엄격, 진짜 끼인 것)
        phase = self.current_phase or ""
        is_climb_phase = (phase.startswith("ramp_up") or phase.startswith("ramp_down")
                          or phase.startswith("to_cube_after_ascent")
                          or phase.startswith("to_top_descent")
                          or phase.startswith("box_traverse")
                          or phase.startswith("box_climb"))
        # 단상 위에서 stair/ramp 으로 진입하는 transition 은 더 관대.
        # 정책이 단상 가장자리 두려워해서 머뭇거리는 게 정상 동작.
        #  - to_top_descent: 단상 위 → top 으로 가는 중 (가장자리 접근)
        #  - ramp_down: top 지나서 marker 향해 내려가는 중 (계단 첫 step 진입)
        # robot z 단상 위 (>1.3) 면 ramp_down 도 transition 시작 — 완화.
        if phase.startswith("to_top_descent"):
            STUCK_WINDOW = 5.0
            STUCK_MOVED  = 0.20
        elif phase.startswith("ramp_down") and robot_xyz[2] > 1.3:
            # 단상 위에서 계단 첫 step 진입 — 정책이 머뭇거림 정상
            STUCK_WINDOW = 5.0
            STUCK_MOVED  = 0.20
        else:
            STUCK_WINDOW = 3.0
            STUCK_MOVED  = 0.30
        if is_climb_phase and self.fall_state != "fallen":
            if self._climb_start_pos is None or self._climb_start_t is None:
                self._climb_start_pos = (robot_xyz[0], robot_xyz[1], robot_xyz[2])
                self._climb_start_t = elapsed
            else:
                window = elapsed - self._climb_start_t
                if window >= STUCK_WINDOW:
                    dx = robot_xyz[0] - self._climb_start_pos[0]
                    dy = robot_xyz[1] - self._climb_start_pos[1]
                    dz = robot_xyz[2] - self._climb_start_pos[2]
                    moved = (dx * dx + dy * dy + dz * dz) ** 0.5
                    if moved < STUCK_MOVED:
                        # ★ 자세 체크 — robot 별 tilt 임계.
                        # H1 (stand 1.05m): 정상 자세 ~0°, 20°+ = 자빠짐 (0.12)
                        # Go2 (crouched gait): 정상 보행도 ~20° 기울임,
                        #                       30°+ = 진짜 자빠짐 (0.25)
                        # Go2 + ramp_down/to_top_descent: 경사로 보행 중 기울임 정상
                        #   → 0.40 으로 관대 (경사로 동작 시간 확보)
                        if self.robot_type == "quadruped":
                            if (phase.startswith("ramp_down")
                                    or phase.startswith("to_top_descent")):
                                tilt_threshold = 0.40   # 경사 단계 관대
                            else:
                                tilt_threshold = 0.25
                        else:
                            tilt_threshold = 0.12
                        try:
                            bq = self.robot.get_world_pose()[1]
                            qw, qx, qy, qz = float(bq[0]), float(bq[1]), float(bq[2]), float(bq[3])
                            pg_x = -2.0 * (qx * qz - qw * qy)
                            pg_y = -2.0 * (qy * qz + qw * qx)
                            tilted = (pg_x * pg_x + pg_y * pg_y) > tilt_threshold
                        except Exception:
                            tilted = False

                        # ★ tilted=False (서있음) 면 *진짜 stuck* 만 reset.
                        # 천천히 climbing 중인 robot 봐줌 (특히 Go2 crouched gait).
                        # 완화 임계: 6초 동안 10cm 도 못 움직였으면 진짜 stuck.
                        if not tilted:
                            EXTENDED_WINDOW = 6.0
                            EXTENDED_MOVED  = 0.10
                            if window < EXTENDED_WINDOW or moved >= EXTENDED_MOVED:
                                # 천천히 진행 중 — 계속 봐줌. _climb_start 안 갱신
                                # (window 계속 누적해서 결국 EXTENDED 임계 평가).
                                return []
                        # tilted=True 또는 tilted=False+EXTENDED 임계 충족 → reset
                        print(f"[{self.side}] climb-stuck reset → phase={phase} "
                              f"moved={moved:.2f}m in {window:.1f}s "
                              f"(tilted={tilted}, fall_penalty={tilted})")
                        ev = self._reset_to_spawn(reason="climb_stuck",
                                                  detail={"phase": phase,
                                                          "moved": moved,
                                                          "window": window,
                                                          "tilted": tilted},
                                                  add_fall_penalty=tilted)
                        self._climb_start_pos = None
                        self._climb_start_t = None
                        return [ev] if ev else []
                    # 진행 있음 → 윈도우 갱신
                    self._climb_start_pos = (robot_xyz[0], robot_xyz[1], robot_xyz[2])
                    self._climb_start_t = elapsed
        else:
            self._climb_start_pos = None
            self._climb_start_t = None

        # immobile_timeout 제거 — 천천히 움직이는 것도 정상 동작 (ramp 하강 등).
        # Reset 은 진짜 fall (fall_timeout) / folded_timeout / 차량 충돌/매달림 만.
        # User 요구: '넘어지면 리스폰 해야지, 안 넘어졌으면 그대로'.

        # 큐브 이벤트 + LLM 트리거.
        # robot 의 lin/ang velocity, z, tilt 도 같이 전달:
        #   - lin/ang speed: 회전 / 미세 이동 중엔 stuck 오감지 방지
        #   - z, tilted: 자빠진 robot 운빨 cube 수집 방지 (유효 수집 검증)
        try:
            _lin = np.asarray(self.robot.get_linear_velocity(), dtype=np.float32)
            _ang = np.asarray(self.robot.get_angular_velocity(), dtype=np.float32)
            _lin_speed = float(np.linalg.norm(_lin[:2]))   # xy 평면 속도만
            _ang_speed = float(abs(_ang[2]))               # yaw 회전 속도
        except Exception:
            _lin_speed, _ang_speed = 0.0, 0.0
        # robot 자세 (tilt) 계산 — projected_gravity 의 x/y 성분 = pitch/roll 정도
        try:
            _bq = self.robot.get_world_pose()[1]
            _qw, _qx, _qy, _qz = float(_bq[0]), float(_bq[1]), float(_bq[2]), float(_bq[3])
            _pg_x = -2.0 * (_qx * _qz - _qw * _qy)
            _pg_y = -2.0 * (_qy * _qz + _qw * _qx)
            _tilted = (_pg_x * _pg_x + _pg_y * _pg_y) > 0.12   # 20°+ 기울임
        except Exception:
            _tilted = False
        raw_events = self.cube_game.update(robot_xy, elapsed,
                                           robot_lin_speed=_lin_speed,
                                           robot_ang_speed=_ang_speed,
                                           robot_z=float(base_pos[2]),
                                           robot_tilted=_tilted)
        game_state = self.cube_game.state(elapsed)
        # ★ climb 중에는 LLM 재계획을 건너뜀 (target 이 어차피 lock, 슬로우 등반은 stuck 아님).
        #   STUCK·arrival·periodic 공통 적용 — LLM 호출이 메인 루프를 잠깐 멈춰
        #   차량·sim 이 멈췄다 재개되는 현상(박스언덕 버벅임 중 차량 정지) 방지.
        _ph_for_llm = self.current_phase or ""
        _in_climb = (
            _ph_for_llm.startswith("ramp_up") or _ph_for_llm.startswith("ramp_down")
            or _ph_for_llm.startswith("to_cube_after_ascent")
            or _ph_for_llm.startswith("to_top_descent")
            or _ph_for_llm.startswith("box_traverse") or _ph_for_llm.startswith("box_climb")
        )
        for ev in raw_events:
            if ev["type"] == "cube_collected":
                # 즉시 priority_order 의 다음 cube 로 waypoint 변경 (LLM 호출 X — rate-limit 회피)
                # LLM 재평가는 다음 정기 호출 (20초) 에 자연스럽게 일어남.
                self.agent.advance_to_next_priority(self.cube_game.collected)
                # ★ 수집 직후 안정화 — momentum 끊고 안전하게 다음 target 으로 전환.
                #   2단계: [0~0.5s] freeze (vx=wz=0), [0.5~0.8s] 회전만 허용.
                #   ★ 2026-05-31 (A): 박스언덕 위 climb lunge 관성 더 죽이려고
                #     freeze 0.3→0.5s, 전체 0.6→0.8s 로 연장.
                _now = time.time()
                self._post_collect_until_t = _now + 0.8
                self._post_collect_freeze_until_t = _now + 0.5
                # 🎆 파티클 폭발 효과 — cube 위치에서 팀 색으로 화려하게.
                try:
                    cube_pos = ev.get("cube_pos")
                    if cube_pos is not None and len(cube_pos) >= 2:
                        # z 없으면 robot 발 높이 추정 (cube z ~= 0.5)
                        pos3 = (float(cube_pos[0]), float(cube_pos[1]),
                                float(cube_pos[2]) if len(cube_pos) >= 3 else 0.6)
                        stage = omni.usd.get_context().get_stage()
                        _PARTICLE_MGR.spawn_burst(stage, pos3, team_color(self.side))
                except Exception as _e:
                    print(f"[particle] spawn 실패 (cube={ev.get('cube_name')}): {_e}")
            elif ev["type"] == "stuck":
                print(f"[{self.side}] STUCK 감지 — pos=({robot_xy[0]:.2f},{robot_xy[1]:.2f}), "
                      f"{ev.get('duration', 0):.1f}s 정지.")
                # climb 중엔 LLM replan 건너뜀 (target lock + 차량/sim 멈춤 방지). 자세검사·reset 은 아래서 그대로 수행.
                if not _in_climb:
                    self.agent.request_replan_async(robot_xyz, game_state, event=ev)
                # 자세 검사 — 기울어졌거나 climb 영역 (z 비정상) 이면 즉시 reset
                try:
                    bq = self.robot.get_world_pose()[1]
                    qw, qx, qy, qz = float(bq[0]), float(bq[1]), float(bq[2]), float(bq[3])
                    pg_x = -2.0 * (qx * qz - qw * qy)
                    pg_y = -2.0 * (qy * qz + qw * qx)
                    weird_posture = (pg_x * pg_x + pg_y * pg_y) > 0.12  # tilt 20°+
                except Exception:
                    weird_posture = False
                # 30초 이상 지난 다른 위치 stuck 이면 카운트 리셋
                if self._last_stuck_t is not None and elapsed - self._last_stuck_t > 30.0:
                    self._stuck_count = 0
                self._stuck_count += 1
                self._last_stuck_t = elapsed
                # 즉시 reset 조건:
                #   (a) STUCK + 자세 이상 (climb 중 끼임) → 첫 STUCK 부터 즉시
                #   (b) STUCK 연속 2회 (정상 자세지만 mesh 끼임)
                if weird_posture or self._stuck_count >= 2:
                    why = "자세 이상" if weird_posture else "연속 2회"
                    # ★ 자세 기반만 fall penalty — 정상 자세에서 mesh 끼임은 X.
                    # 자빠짐 = 몸이 기울거나 바닥에 닿은 상태. weird_posture True 만 -50.
                    print(f"[{self.side}] STUCK + {why} → spawn reset "
                          f"(fall_penalty={weird_posture})")
                    reset_ev = self._reset_to_spawn(reason="stuck_timeout",
                                                    detail={"count": self._stuck_count,
                                                            "weird_posture": weird_posture,
                                                            "pos": list(robot_xy)},
                                                    add_fall_penalty=weird_posture)
                    self._stuck_count = 0
                    if reset_ev:
                        return [reset_ev]
        # LLM 호출 timing 결정은 Layer 1 (agent) — main 은 단순 polling.
        # (_in_climb 은 위 이벤트 루프 앞에서 이미 계산 — climb 중 STUCK·arrival·periodic 모두 skip.)
        if not _in_climb:
            if self.agent.should_replan_on_arrival(robot_xy):
                wp = self.agent.current_waypoint
                print(f"[{self.side}] 🎯 waypoint reached ({wp[0]:.1f},{wp[1]:.1f}) → LLM 다음 단계 요청")
                self.agent.request_replan_async(robot_xyz, game_state,
                                                event={"type": "waypoint_reached", "wp": list(wp)})
            if self.agent.should_replan_periodic():
                self.agent.request_replan_async(robot_xyz, game_state, event=None)
        # poll_command 의 stale-target 검증용 — 매 step 최신 collected sync.
        # (advance_to_next_priority 는 수집 순간만 호출되므로 매 step update 필요)
        self.agent._last_collected_set = set(self.cube_game.collected)
        # ★ climb phase 중에는 LLM 의 target 변경 거부 (ramp 도중 abandon → 하산 방지)
        _ph = self.current_phase or ""
        self.agent.lock_target_change = (
            _ph.startswith("ramp_up") or _ph.startswith("ramp_down")
            or _ph.startswith("to_cube_after_ascent")
            or _ph.startswith("to_top_descent")
            or _ph.startswith("box_traverse") or _ph.startswith("box_climb")
        )
        self.agent.poll_command()
        self._update_velocity_cmd_from_waypoint()

        # Fall / collision 감지 (이번 step 의 pose + velocity)
        fall_ev = self._detect_fall(elapsed, float(base_pos[2]))
        lin_vel = np.asarray(self.robot.get_linear_velocity(), dtype=np.float32)
        # 차량 충돌 — 2가지 감지기 (둘 다 차량 충돌이므로 하나만 카운트):
        #   1) _detect_collision: 속도 jolt + 1.5m 근접 (세게 부딪힘)
        #   2) _detect_car_drag : 1.3m 직접 접촉 (천천히 닿음, jolt 없을 때)
        # jolt 가 이미 잡았으면 직접 접촉 감지 skip → collision_count 이중 증가 / -60 방지.
        coll_ev = self._detect_collision(elapsed, lin_vel, robot_xy)
        drag_ev = self._detect_car_drag(elapsed, robot_xy) if coll_ev is None else None
        car_ev = coll_ev or drag_ev
        if car_ev and self._pending_car_reset is None:
            self._pending_car_reset = {
                "at": elapsed + 2.0, "reason": "car_collision",
                "detail": car_ev.get("detail", car_ev),
            }
            # ★ 충돌 시 robot knockback — 차량 반대 방향으로 팅겨나감 (자연스러운 충돌).
            #   차량은 멈추지 않고 계속 주행. robot 만 임펄스 받아 튕기고 2초 후 reset.
            self._apply_car_knockback(robot_xy)
            print(f"[{self.side}] 💥 차량 충돌 → robot knockback + 2초 후 reset")

        # 백엔드 표준 이벤트 스키마로 정규화
        normalized: list[dict] = []
        for ev in raw_events:
            if ev["type"] == "cube_collected":
                normalized.append({
                    "type": "cube_collected", "actor": self.side, "value": CUBE_POINTS,
                    "target": ev.get("cube_name"),
                    "detail": {"cube_id": ev.get("cube_id"),
                               "cube_pos": ev.get("cube_pos"),
                               "remaining": ev.get("remaining")},
                })
            elif ev["type"] == "stuck":
                normalized.append({
                    "type": "info", "actor": self.side,
                    "detail": {"reason": "stuck", "duration": ev.get("duration"),
                               "pos": ev.get("pos")},
                })
            elif ev["type"] == "game_complete":
                normalized.append({
                    "type": "info", "actor": self.side,
                    "detail": {"reason": "game_complete", "elapsed": ev.get("elapsed")},
                })
        if fall_ev:  normalized.append(fall_ev)
        if car_ev:
            # ★ coll_ev(jolt) 와 drag_ev(직접 접촉) 모두 차량 충돌 → 통일된 "collision"
            #   이벤트로 emit. 예전엔 coll_ev 만 append → 직접 접촉(drag_ev)으로 잡힌
            #   충돌이 history/이벤트 스트림에서 빠져 복기 리포트가 "차량 충돌 0회" 로
            #   오집계 (collision_count·점수는 car_ev 로 처리돼 맞는데 이벤트만 누락).
            #   drag_ev 의 raw type 은 "direct_hit" 라 리포트 필터에도 안 걸렸음.
            normalized.append({
                "type": "collision", "actor": self.side, "value": COLLISION_PENALTY,
                "detail": car_ev.get("detail", car_ev),
            })
        return normalized

    def _enrich_events(self, evs: list[dict]) -> list[dict]:
        """★ 2026-06-02: 모든 이벤트에 공통 컨텍스트 부착 — 판정 시비/데이터
        분석/replay 대비. 어디서(pos) 무슨 동작(phase) 중 어떤 로봇이, 그 시점
        누적 카운트/점수가 얼마였는지 기록. 기존 detail 값은 보존(우선)."""
        xyz = getattr(self, "_last_xyz", None)
        ctx = {
            "robot": self.robot_type,
            "phase": self.current_phase,
            "fall_count": self.fall_count,
            "collision_count": self.collision_count,
            "cube_score": self.cube_score_points(),
        }
        if xyz is not None:
            ctx["pos"] = [round(xyz[0], 3), round(xyz[1], 3), round(xyz[2], 3)]
        for ev in evs:
            d = ev.setdefault("detail", {})
            for k, v in ctx.items():
                d.setdefault(k, v)
        return evs

    def position_snapshot(self, elapsed: float) -> dict:
        """주기적 로봇 위치/상태 스냅샷 (trajectory/replay/분석). type=robot_position."""
        xyz = getattr(self, "_last_xyz", (0.0, 0.0, 0.0))
        return {
            "type": "robot_position", "actor": self.side,
            "detail": {
                "pos": [round(xyz[0], 3), round(xyz[1], 3), round(xyz[2], 3)],
                "phase": self.current_phase,
                "robot": self.robot_type,
                "cube_score": self.cube_score_points(),
                "fall_count": self.fall_count,
                "collision_count": self.collision_count,
                "elapsed": round(elapsed, 2),
            },
        }

    def _detect_fall(self, elapsed: float, pelvis_z: float) -> Optional[dict]:
        """pelvis Z 기반 fall 감지 state machine.

        Robot 별 threshold (self.fall_z, self.recover_z) — H1 stand=1.05m vs
        Go2 stand=0.30m 차이 보정.

        standing 상태에서 z < self.fall_z 가 FALL_CONFIRM_S 유지되면 fall_count += 1
        fallen 상태에서 z > self.recover_z 가 RECOVER_CONFIRM_S 유지되면 standing 복귀
        """
        if self.fall_state == "standing":
            if pelvis_z < self.fall_z:
                if self._fall_below_since is None:
                    self._fall_below_since = elapsed
                elif elapsed - self._fall_below_since >= FALL_CONFIRM_S:
                    self.fall_state = "fallen"
                    self.fall_count += 1
                    self._fall_below_since = None
                    self._fall_above_since = None
                    return {
                        "type": "fall", "actor": self.side, "value": FALL_PENALTY,
                        "detail": {"pelvis_z": pelvis_z, "elapsed": elapsed,
                                   "count": self.fall_count},
                    }
            else:
                self._fall_below_since = None
        elif self.fall_state == "fallen":
            if pelvis_z > self.recover_z:
                if self._fall_above_since is None:
                    self._fall_above_since = elapsed
                elif elapsed - self._fall_above_since >= RECOVER_CONFIRM_S:
                    self.fall_state = "standing"
                    self._fall_above_since = None
                    self._fall_below_since = None
            else:
                self._fall_above_since = None
        return None

    def _apply_car_knockback(self, robot_xy: tuple) -> None:
        """차량 충돌 시 robot 을 차량 반대 방향으로 팅겨나가게 — base 속도 임펄스.

        차량 위치 → robot 방향 (밀려나는 방향) 으로 수평 속도 + 약간 위 + 회전.
        물리 엔진이 이 속도로 robot 을 튕김 → 자연스러운 충돌 (정책이 못 버팀).
        차량 위치 모르면 robot 뒤(-x) 기본 방향.
        """
        try:
            rx, ry = float(robot_xy[0]), float(robot_xy[1])
            car_pos = self.cube_game.car_position if self.cube_game else None
            if car_pos is not None:
                dx, dy = rx - car_pos[0], ry - car_pos[1]
                n = (dx * dx + dy * dy) ** 0.5
                ux, uy = (dx / n, dy / n) if n > 1e-3 else (-1.0, 0.0)
            else:
                ux, uy = -1.0, 0.0
            KB = 3.0   # 수평 knockback 속도 (m/s) — 2.5→3.0 살짝 더 팅기게
            self.robot.set_linear_velocity(
                np.array([ux * KB, uy * KB, 1.3], dtype=np.float32))   # +z 살짝 띄움
            # 회전 임펄스 — 튕기며 구르는 느낌 (충돌 접선 방향).
            self.robot.set_angular_velocity(
                np.array([uy * 3.0, -ux * 3.0, 1.4], dtype=np.float32))
        except Exception as e:
            print(f"[{self.side}] knockback 적용 실패 (무시): {e}")

    # ─────────────────────────────────────────────────────────────────
    def _detect_car_drag(self, elapsed: float, robot_xy: tuple) -> Optional[dict]:
        """차량 직접 충돌 감지 — robot 이 차량 실제 footprint (OBB) 에 접촉 시 reset.

        ★ 2026-05-31: 원형 (중심거리 HIT_RADIUS) → OBB footprint gap 으로 변경.
          트럭은 긴 직육면체라, 원형 1.3m 는 측면/끝 접촉 (중심거리 1.87m) 을 놓침.
          cube_game.car_footprint_gap_xy 가 차량 실제 박스까지의 수평 gap 반환
          (내부=0). gap < HIT_GAP (robot 반경 + 버퍼) 면 충돌.
          → 측면 접촉 정확히 잡고, 멀리 지나가면 (gap 큼) 오감지 X.
        OBB 계산 실패 (prim 없음 등) 시 원형 fallback (중심거리).
        """
        if self.cube_game is None:
            return None
        rx, ry = float(robot_xy[0]), float(robot_xy[1])

        # ★ OBB footprint gap (차량 실제 박스까지 수평 거리, 내부=0)
        gap = self.cube_game.car_footprint_gap_xy(rx, ry)
        if gap is not None:
            # 🔍 1m 이내 1초 주기 디버깅 로그
            if gap < 1.0:
                now = time.time()
                if (now - getattr(self, "_last_car_dbg_t", 0)) > 1.0:
                    print(f"[{self.side}] 🔍 차량 footprint gap={gap:.2f}m  robot=({rx:.1f},{ry:.1f})")
                    self._last_car_dbg_t = now
            # ★ robot 종류별 HIT_GAP (2026-05-31): footprint gap 은 robot 중심→차량
            #   표면 거리. 접촉 시 gap ≈ robot 의 차량 방향 half-extent.
            #   너무 크면 근접 통과 오감지 (false positive), 너무 작으면 접촉 놓침.
            #   실제 접촉 (gap≈half-extent) 에 가깝게: Go2(사족,몸통길음) 0.5,
            #   H1(이족,좁음) 0.4. 디버그 로그 (🔍 gap) 로 실측 후 미세조정.
            HIT_GAP = 0.32 if self.robot_type == "quadruped" else 0.25
            if gap < HIT_GAP:
                self.collision_count += 1
                print(f"[{self.side}] 💥 차량 직접 충돌 (footprint gap={gap:.2f}m < {HIT_GAP}m) → reset")
                return {"duration": 0.0, "car_dist": round(gap, 2),
                        "count": self.collision_count, "value": COLLISION_PENALTY,
                        "type": "direct_hit"}
            return None

        # ── Fallback: OBB 불가 (prim 없음/injected) → 원형 중심거리 ──
        car_pos = self.cube_game.car_position
        if car_pos is None:
            for ob in self.cube_game.obstacles:
                if ob.kind == "danger":
                    car_pos = ob.pos_xy
                    break
        if car_pos is None:
            if not getattr(self, "_warned_no_car", False):
                print(f"[{self.side}] ⚠️ 차량 위치 None — collision 판정 비활성 (USD 의 car_ prim 확인 필요)")
                self._warned_no_car = True
            return None
        d = ((car_pos[0] - rx) ** 2 + (car_pos[1] - ry) ** 2) ** 0.5
        HIT_RADIUS = 1.5   # fallback 원형 — OBB 못 쓸 때만 (다소 넉넉히)
        if d < HIT_RADIUS:
            self.collision_count += 1
            print(f"[{self.side}] 💥 차량 충돌 (fallback 원형 d={d:.2f}m) → reset")
            return {"duration": 0.0, "car_dist": round(d, 2),
                    "count": self.collision_count, "value": COLLISION_PENALTY,
                    "type": "direct_hit"}
        return None

    def _detect_collision(self, elapsed: float, lin_vel: np.ndarray, robot_xy: tuple) -> Optional[dict]:
        """선형 속도 spike + 차량 근접 시에만 충돌 감지. 다른 obstacle 부딪침은 감점 X.

        규칙: jolt 발생 시 robot 가 차량 (kind="danger") 의 회피반경 + 0.5m 이내에 있으면
        진짜 차량 충돌로 간주. 그 외 (박스/계단 부딪침) 는 감점 안 함.

        ★ 차량 자동회피 제거 (2026-05-28) — reactive_until_t gating 도 함께 제거.
          자동회피가 없으니 self-induced spike 도 없음 → gating 불필요.
        """
        if self._prev_lin_vel is None or self._prev_lin_vel_t is None:
            self._prev_lin_vel = lin_vel.copy()
            self._prev_lin_vel_t = elapsed
            return None
        dt = elapsed - self._prev_lin_vel_t
        if dt <= 1e-6:
            return None
        dv = float(np.linalg.norm(lin_vel - self._prev_lin_vel))
        accel = dv / dt
        self._prev_lin_vel = lin_vel.copy()
        self._prev_lin_vel_t = elapsed

        if accel <= COLLISION_ACCEL or (elapsed - self._last_collision_t) <= COLLISION_DEBOUNCE_S:
            return None

        # ★ 차량 근접 검사 — OBB footprint gap (정밀). 2026-05-31: 기존 중심거리
        #   1.5m 는 트럭 옆 비틀거림 (가속 스파이크) 을 오감지 → OBB gap 으로 통일.
        #   jolt + 실제 접촉 (gap < HIT_GAP) 일 때만 충돌.
        rx, ry = float(robot_xy[0]), float(robot_xy[1])
        car_nearby = False
        car_dist = None
        if self.cube_game is not None:
            gap = self.cube_game.car_footprint_gap_xy(rx, ry)
            if gap is not None:
                HIT_GAP = 0.32 if self.robot_type == "quadruped" else 0.25
                if gap < HIT_GAP:
                    car_nearby = True
                    car_dist = gap
            else:
                # OBB 불가 (injected/prim 없음) → 중심거리 fallback
                if self.cube_game.car_position is not None:
                    cx, cy = self.cube_game.car_position
                    d = ((cx - rx) ** 2 + (cy - ry) ** 2) ** 0.5
                    if d < 1.5:
                        car_nearby = True
                        car_dist = d

        if not car_nearby:
            return None  # 차량 아닌 obstacle 충돌 — 감점 안 함

        self._last_collision_t = elapsed
        self.collision_count += 1
        return {
            "type": "collision", "actor": self.side, "value": COLLISION_PENALTY,
            "detail": {"accel": round(accel, 2), "elapsed": elapsed,
                       "count": self.collision_count, "car_dist": round(car_dist or 0, 2)},
        }

    def _update_velocity_cmd_from_waypoint(self):
        """LLM 은 priority/target 만 결정. waypoint 는 middleware path_planner 가 자동 계산.

        흐름:
          1. LLM 이 self.agent.current_target_id 설정 (cube ID).
          2. path_planner.compute_waypoint(robot_xyz, target_cube, ...) → 다음 단계 wp.
          3. waypoint_to_velocity_command → velocity_cmd.
          4. reactive_safety (차량/박스 회피) — velocity 조정만.
        """
        if self.agent is None or self.cube_game is None:
            self.velocity_cmd = np.zeros(3, dtype=np.float32)
            return
        base_pos, base_quat = self.robot.get_world_pose()
        robot_xyz = (float(base_pos[0]), float(base_pos[1]), float(base_pos[2]))
        # Target cube 가 있어야 path 계산. 없으면 정지.
        target_cube = self.agent._cube_by_id(self.agent.current_target_id) if self.agent.current_target_id is not None else None
        if target_cube is None:
            self.velocity_cmd = np.zeros(3, dtype=np.float32)
            return
        waypoint, phase = self.path_router.next_waypoint(robot_xyz, target_cube)
        if waypoint is None:
            self.velocity_cmd = np.zeros(3, dtype=np.float32)
            return
        # climb-stuck 감지용 — _detect_fall 안에서 phase 확인.
        self.current_phase = phase
        # path_planner 결과를 agent 에도 sync — should_replan_on_arrival / log 일관성.
        self.agent.current_waypoint = tuple(waypoint)
        # 네비게이션 로그 (2초 throttle) — 자율주행 스타일.
        now = time.time()
        if (now - getattr(self, "_last_plan_log_t", 0)) > 2.0:
            nav = self.path_router.get_nav_status(robot_xyz)
            cte = self.path_router.cross_track_error(robot_xyz)   # 경로 이탈도
            rx, ry = nav["robot"]
            d_next = nav["dist_to_next"]
            d_total = nav["total_remaining_dist"]
            n_seg = nav["remaining_segments"]
            # 진행 표시 — 다음 3개 wp 까지
            path_str = ""
            if nav["remaining_path"]:
                pts = [f"({wp[0]:.1f},{wp[1]:.1f})" for wp in nav["remaining_path"][:3]]
                path_str = " → " + " → ".join(pts)
                if len(nav["remaining_path"]) > 3:
                    path_str += f" ...(+{len(nav['remaining_path'])-3})"
            cte_warn = " ⚠️OFF-PATH" if cte > 2.0 else ""
            print(f"[{self.side}] 🧭 NAV[{phase}] cube_{target_cube.id} | "
                  f"pos=({rx:.1f},{ry:.1f}) → ({waypoint[0]:.1f},{waypoint[1]:.1f}) "
                  f"d={d_next:.1f}m, cte={cte:.1f}m{cte_warn} | "
                  f"total={d_total:.1f}m, seg={n_seg}{path_str}")
            self._last_plan_log_t = now
        # velocity command — 순수 waypoint pursuit. ramp_up 도 별도 보조 없이
        # 학습된 정책이 μ=1.0 (학습환경 동일) 위에서 자력으로 올라가도록.
        # robot_type 전달 → Go2 는 MAX_VX=2.0 (H1=1.0) 으로 차별화.
        self.velocity_cmd = waypoint_to_velocity_command(
            robot_pos=np.asarray(base_pos),
            robot_quat=np.asarray(base_quat),
            waypoint=waypoint,
            robot_type=self.robot_type,
        )
        # ★ 2026-06-02: post-climb freeze 제거됨 (등반 중 멈춤→추락 유발, 사용자 요청).
        #   overshoot 반대편 추락은 box_traverse 저속캡(아래)에 맡기고 감수.
        # ★ 박스 step-up 안정화 — box_climb / box_traverse / 단상 descent.
        # box descent 의 to_top_descent / ramp_down 도 단상 가장자리 안전을
        # 위해 캡 적용. (단상 → 경사로 진입 시 가장자리에서 떨어지는 문제 fix)
        is_box_phase = (
            phase.startswith("box_climb") or phase.startswith("box_traverse")
            or phase.startswith("to_top_descent") or phase.startswith("ramp_down")
            or phase.startswith("box_descent")
            or phase.startswith("box_axis_align")
        )
        if self.robot_type == "humanoid" and is_box_phase:
            d_wp = math.sqrt(
                (float(waypoint[0]) - robot_xyz[0]) ** 2
                + (float(waypoint[1]) - robot_xyz[1]) ** 2
            )
            # ★ 2026-05-31: 하강(descent) 과 등반(climb) cap 분리.
            #   하강 (ramp_down/to_top_descent/box_descent) 은 step-up 트리거 불필요 —
            #   제어된 속도면 됨. 컨테이너 (높이 ~1m) 긴 하강이 0.25 cap 으로 너무 느림.
            #   → 하강 0.35~0.55 (climb 대비 ~2배). 학습 분포 안 (lin_vel_x 0~1.0).
            is_descent = (phase.startswith("ramp_down")
                          or phase.startswith("to_top_descent")
                          or phase.startswith("box_descent"))
            if is_descent:
                if d_wp < 0.5:
                    vx_cap = 0.35
                elif d_wp < 1.0:
                    vx_cap = 0.45
                else:
                    vx_cap = 0.55
            elif phase.startswith("box_climb_attempt"):
                # ★ 2026-06-01: 지상→박스 step-up — 일정 momentum 필요.
                #   기존엔 face 근접 시 0.15 로 감속 → 올라탈 추진력 부족 → face 에
                #   막혀 못 올라타고 정체/fall. 0.4 일정 유지로 박스 위로 driving.
                #   (box_traverse/axis_align 등 박스 *위* 이동은 아래 저속 유지.)
                # ★ 2026-06-01 (2): 미로 큐브 먼저 먹고 박스언덕 오면 마커까지
                #   동쪽→서쪽 후퇴 + 미로 detour 로 run-up momentum 이 흐트러져
                #   face(x≈9.9)에서 stall→fall. spawn 직접 접근(북향 run-up)은 성공.
                #   접근 무관하게 step-up 되도록 0.4→0.5 (학습 분포 안, lin_vel_x≤1.0).
                # ★ 2026-06-02: rz 2단계 step-up. "다리는 드는데 힘이 없어" = 단 앞
                #   gentle 접근(낮은 vx)에서 다리는 드나, 몸을 단 위로 끌어올리는 push
                #   가 부족. tension: 접근은 느려야(다리 들 시간) + 올라타는 중엔 force
                #   필요(몸 push up). 단일 vx 로 못 잡음 → rz 로 분리.
                #   - 접근/다리들기 (rz<1.15, 지상): 0.15 (천천히 = leg-lift 트리거)
                #   - 올라타는 중 (rz≥1.15, 단에 발 올리고 몸 상승): 0.5 (몸 push up)
                #   - rz>1.30: box_traverse 가 인수 (저속). overshoot 는 감수.
                #   gait bob 은 느린 접근(0.15)에선 작아 rz~1.05 유지 → 1.15 오트리거 X.
                _rz_climb = float(robot_xyz[2])
                vx_cap = 0.15 if _rz_climb < 1.15 else 0.5
            else:
                # 등반/traverse/axis_align — step-up 시도 위해 느리게 유지.
                #   2.0m 부터 0.35, 1.0m 부터 0.25, 0.5m 부터 0.20, 0.3m 이하 0.15.
                if d_wp < 0.3:
                    vx_cap = 0.15   # box_long 코앞 — step-up 트리거
                elif d_wp < 0.5:
                    vx_cap = 0.20
                elif d_wp < 1.0:
                    vx_cap = 0.25
                elif d_wp < 2.0:
                    vx_cap = 0.35
                else:
                    vx_cap = None
            if vx_cap is not None and self.velocity_cmd[0] > vx_cap:
                self.velocity_cmd[0] = vx_cap
        # ★ Cube 수집 직후 안정화 — 2단계 freeze + 회전.
        #   [0~0.3s] vx=0 + wz=0 (full freeze) — momentum 끊음, 박스 가장자리 fall 방지
        #   [0.3~0.6s] vx=0 + |wz|≤0.7 — 다음 target 방향으로 회전
        _now_pc = time.time()
        if _now_pc < self._post_collect_until_t:
            self.velocity_cmd[0] = 0.0
            if _now_pc < self._post_collect_freeze_until_t:
                # full freeze — 회전도 안 함 (momentum 차단 우선)
                self.velocity_cmd[2] = 0.0
            else:
                # 회전 단계 — 다음 target 향함
                if self.velocity_cmd[2] > 0.7:
                    self.velocity_cmd[2] = 0.7
                elif self.velocity_cmd[2] < -0.7:
                    self.velocity_cmd[2] = -0.7
        # (post-climb freeze 제거됨 2026-06-02 — 등반 중 멈춤→추락. init 주석 참고.)
        # Layer 2 reactive safety — 차량 정지 + 박스 근접 회피
        self._apply_reactive_safety(np.asarray(base_pos))

    def _reset_to_spawn(self, reason: str, detail: dict, add_fall_penalty: bool = True) -> Optional[dict]:
        """robot 를 spawn 위치 + default 자세 + 정지 상태로 복귀.

        호출 케이스: fall-out, fall_timeout, immobile_timeout, car_collision.
        add_fall_penalty=False 면 fall_count 증가 안 함 (car_collision 같은 별도 penalty 케이스).
        """
        try:
            self.robot.set_world_pose(self.spawn_pos, self.spawn_quat)
            self.robot.set_joint_positions(self.default_joint_pos)
            self.robot.set_joint_velocities(np.zeros(self.action_dim, dtype=np.float32))
            # Base linear/angular velocity 도 reset — 넘어진 momentum 잔존 방지
            try:
                self.robot.set_linear_velocity(np.zeros(3, dtype=np.float32))
                self.robot.set_angular_velocity(np.zeros(3, dtype=np.float32))
            except Exception:
                pass
            if add_fall_penalty:
                self.fall_count += 1
            self.fall_state = "standing"
            self._fall_below_since = None
            self._fall_above_since = None
            self._fallen_since = None
            self._folded_since = None
            self._climb_start_pos = None
            self._climb_start_t = None
            self.velocity_cmd = np.zeros(3, dtype=np.float32)
            # last_action 도 초기화 — 정책 obs 의 last_action 이 fall 직전 값 잔존 방지
            self.last_action_np = np.zeros(self.action_dim, dtype=np.float32)
            print(f"[{self.side}] ⚠️ {reason} → spawn reset, fall_count={self.fall_count}, detail={detail}")
            if not add_fall_penalty:
                return None
            ev_detail = {"reason": reason}
            ev_detail.update(detail)
            return {
                "type": "fall", "actor": self.side, "value": FALL_PENALTY,
                "detail": ev_detail,
            }
        except Exception as e:
            print(f"[{self.side}] ⚠️ {reason} reset 실패: {e}")
            return None

    def _apply_reactive_safety(self, base_pos):
        """Reactive Layer (50Hz) — 즉각 안전 규칙만. 경로 계획 X.

        규칙:
          1) 박스 0.5m 이내 (박힘) → 후진 + 회전 (탈출). 1m 이내 정면 → 정지 + 회전.

        ★ 차량 자동회피는 제거됨 (2026-05-28) — 학생 전략 영역으로 이관.
          LLM 이 차량 위치 보고 직접 우회 waypoint / skip / 후진 전략 결정.
          시스템은 충돌/drag 감지 후 점수 처리만 (벌점 -30 + reset).

        경로 계획 (마커/우회 waypoint 등) 은 Layer 1 (LLM) 책임.
        Reactive 는 LLM 의 waypoint 를 절대 override 하지 않음 — velocity 만 조정.
        """
        if self.cube_game is None:
            return
        rx, ry = float(base_pos[0]), float(base_pos[1])

        # ★ robot 가 박스 위 (pelvis z > 1.30m) — box detour 비활성.
        # 박스 위 cluster 영역 안 자유 이동 가능.  박스 옆에서 step-up 시도 시
        # 엔 detour 활성 — robot 가 박스 모서리에서 옆으로 회피하면서 step-up
        # 시도하는 패턴이 성공률 더 높음 (74d8420 revert: phase 기준 비활성 제거).
        if base_pos[2] > 1.30:
            return

        # 2) 박스 로컬 회피 — Layer 2 의 본분 (현장 obstacle 회피).
        #    LLM 의 current_waypoint 는 절대 수정 안 함 — velocity_cmd 만 조정.
        #    감지된 박스가 정면 cone (±70°) 내 → 박스 옆 tangent 점으로 우회 steer.
        #    Robot 별 거리값 (footprint 차이):
        #      H1 (humanoid):  trigger 1.5m, clearance +0.6m, stuck 0.6m
        #      Go2 (quadruped): trigger 1.0m, clearance +0.3m, stuck 0.4m
        #    Go2 작은 robot 이라 가까이 통과 가능 — H1 기준 detour 면 좁은 통로
        #    못 지나가고 detour 루프 빠짐.
        if self.robot_type == "quadruped":
            # Go2 — clearance 0.5 → 0.7 ↑ (박스 사이 좁은 통로 끼임 fix).
            # tangent point 박스 옆 1.05m 거리 (radius 0.6 + clearance 0.7 - 측면).
            # trigger 1.3 → 1.5 (더 일찍 detour 시도)
            DETOUR_TRIGGER_DIST = 1.5
            DETOUR_CLEARANCE_PAD = 0.7
            DETOUR_STUCK_DIST = 0.4
        else:
            DETOUR_TRIGGER_DIST = 1.5
            DETOUR_CLEARANCE_PAD = 0.6
            DETOUR_STUCK_DIST = 0.6
        try:
            _, base_quat = self.robot.get_world_pose()
            yaw = quat_to_yaw(np.asarray(base_quat, dtype=np.float32))
        except Exception:
            return
        fwd_x, fwd_y = math.cos(yaw), math.sin(yaw)

        closest_block = None
        closest_dist = float("inf")
        # inner_plane_wall 은 단상 위 벽 — robot 이 climb 후 옆을 지나가는 거지
        # 우회 대상 아님. reactive detour skip.
        # box_long 도 step-up 시도 phase (box_climb_attempt / to_marker[boxlong*])
        # 에서는 skip — 박스에 부딪치며 climb 시도 패턴 필요.
        DETOUR_SKIP_PREFIXES = ("inner_plane_wall",)
        _phase_now = self.current_phase or ""
        skip_boxlong = (_phase_now.startswith("box_climb_attempt")
                        or _phase_now.startswith("to_marker[boxlong")
                        or _phase_now.startswith("box_climb[boxlong")
                        or _phase_now.startswith("box_traverse")
                        or _phase_now.startswith("box_axis_align")
                        or _phase_now.startswith("box_descent"))
        for ob in self.cube_game.obstacles:
            if ob.kind != "block":
                continue
            if any(ob.name.startswith(p) for p in DETOUR_SKIP_PREFIXES):
                continue
            if skip_boxlong and ob.name.startswith("box_long"):
                continue
            bx_rel, by_rel = ob.pos_xy[0] - rx, ob.pos_xy[1] - ry
            dist = (bx_rel * bx_rel + by_rel * by_rel) ** 0.5
            if dist > DETOUR_TRIGGER_DIST or dist < 1e-6:
                continue
            dot = (bx_rel * fwd_x + by_rel * fwd_y) / dist
            if dot < 0.3:   # 정면 ±70° 이외 무시
                continue
            if dist < closest_dist:
                closest_dist = dist
                closest_block = ob

        if closest_block is None:
            return

        # Detour cooldown — 같은 박스 detour 3회+ 1.5초 내 발동 시 10초간 비활성.
        # 이미 한번 잡았으면 PT 가 알아서 navigate 하게 함. middleware 과개입 X.
        now = time.time()
        if not hasattr(self, "_detour_cooldown"):
            self._detour_cooldown = {}   # {block_name: cooldown_end_time}
        if not hasattr(self, "_detour_loop_total"):
            self._detour_loop_total = {}   # {block_name: total loop count (lifetime)}
        if closest_block.name in self._detour_cooldown:
            if now < self._detour_cooldown[closest_block.name]:
                return   # 이 박스 detour 비활성 — PT 가 알아서
            else:
                del self._detour_cooldown[closest_block.name]   # cooldown 만료
        last_detour = getattr(self, "_last_detour", None)
        if last_detour and last_detour["block"] == closest_block.name \
           and (now - last_detour["t"]) < 1.5:
            self._last_detour["count"] = last_detour["count"] + 1
            self._last_detour["t"] = now
            if self._last_detour["count"] >= 3:
                # 무한 루프 — A* replan + 점진 cooldown + repeat 박스 inflate ↑
                self._detour_loop_total[closest_block.name] = (
                    self._detour_loop_total.get(closest_block.name, 0) + 1
                )
                loop_n = self._detour_loop_total[closest_block.name]
                # 첫 loop 10s, 2회+ 는 60s (PT 가 진짜 멀리 돌게)
                cooldown_s = 10.0 if loop_n == 1 else 60.0
                self._detour_cooldown[closest_block.name] = now + cooldown_s
                # 2회+ 면 A* 에 박스 inflate 추가 — path 가 박스에서 더 멀어짐
                if loop_n >= 2 and self.path_router is not None:
                    # 누적 +0.5m 씩 — 반복할수록 더 멀리
                    self.path_router.expand_block_inflation(closest_block.name, 0.5)
                if self.path_router is not None:
                    self.path_router._cached_path = []
                    self.path_router._cached_goal_key = None
                print(f"[{self.side}] 🔄 box detour 루프 감지 ({closest_block.name}) → "
                      f"A* replan + {cooldown_s:.0f}초 cooldown (lifetime={loop_n})")
                self._last_detour = None
                return
        else:
            self._last_detour = {"block": closest_block.name, "t": now, "count": 1}

        # Detour — 박스 옆 tangent 점으로 우회
        bx_w, by_w = closest_block.pos_xy
        bx_rel = bx_w - rx
        by_rel = by_w - ry
        cross = fwd_x * by_rel - fwd_y * bx_rel
        clearance = closest_block.radius + DETOUR_CLEARANCE_PAD
        if cross > 0:
            side_x, side_y = fwd_y, -fwd_x   # 오른쪽 perpendicular
            side = "우"
        else:
            side_x, side_y = -fwd_y, fwd_x   # 왼쪽 perpendicular
            side = "좌"
        # tangent 점: 박스 옆에서 일정 거리 떨어진 곳 + 약간 forward
        tangent_x = bx_w + side_x * clearance + fwd_x * 0.5
        tangent_y = by_w + side_y * clearance + fwd_y * 0.5
        if closest_dist < DETOUR_STUCK_DIST:
            # 박혀있음 — 후진 + 강한 회전 (탈출 우선)
            self.velocity_cmd[0] = -0.3
            self.velocity_cmd[1] = 0.0
            self.velocity_cmd[2] = (-1.0 if cross > 0 else 1.0) * 1.0
            mode = f"후진+회전({side})"
        else:
            # 측면 우회 — tangent 점으로 steer (waypoint_to_velocity 사용)
            self.velocity_cmd = waypoint_to_velocity_command(
                robot_pos=np.asarray(base_pos),
                robot_quat=np.asarray(base_quat),
                waypoint=(tangent_x, tangent_y),
                robot_type=self.robot_type,
            )
            mode = f"우회 detour({side})"
        now = time.time()
        if (now - getattr(self, "_last_box_log_t", 0)) > 1.0:
            print(f"[{self.side}] 📦 BOX-{mode}: {closest_block.name} {closest_dist:.1f}m → tangent=({tangent_x:.1f},{tangent_y:.1f})")
            self._last_box_log_t = now

    def cube_score_points(self) -> int:
        return self.cube_game.score() * CUBE_POINTS if self.cube_game else 0

    def collision_points(self) -> int:
        return self.collision_count * COLLISION_PENALTY

    def fall_points(self) -> int:
        return self.fall_count * FALL_PENALTY


# ─────────────────────────────────────────────────────────────────────────
#  팀별 카메라 + 별도 viewport — 각 로봇 뒤에 카메라 1개, 별도 윈도우로 표시
# ─────────────────────────────────────────────────────────────────────────
_VIEWPORTS_CREATED = False

# 챠스 카메라 — 단순 고정 오프셋 방식
#   robot 의 회전 추적 안 함. 카메라는 항상 robot 의 spawn 좌표계 기준 +X 방향 뒤편 + 위.
#   robot 이 어디로 이동하든 카메라가 따라가지만 각도는 그대로 유지 (안정적인 broadcast 시점).
#   회전 따라가는 chase 가 필요하면 별도 옵션.
#
# 오프셋은 robot 위치 기준 world offset. 사용자가 어느 면이 "등" 인지 보고 부호 조정.
# Robot 종류별 chase camera offset — H1 키 1.8m vs Go2 키 0.4m 차이 보정.
CHASE_OFFSET_BY_ROBOT = {
    "humanoid": {
        "x": -5.5,    # robot 뒤 5.5m
        "y": 0.0,
        "z": 3.0,     # 위 3m
        "look_dz": 0.8,  # robot 위 0.8m (torso 높이)
    },
    "quadruped": {
        "x": -2.8,    # Go2 작아서 더 가까이 (-5.5 → -2.8)
        "y": 0.0,
        "z": 1.4,     # 위 1.4m (3.0 → 1.4)
        "look_dz": 0.15, # Go2 body 중심 (0.8 → 0.15)
    },
}
# legacy (default humanoid 값)
CHASE_OFFSET_X = CHASE_OFFSET_BY_ROBOT["humanoid"]["x"]
CHASE_OFFSET_Y = CHASE_OFFSET_BY_ROBOT["humanoid"]["y"]
CHASE_OFFSET_Z = CHASE_OFFSET_BY_ROBOT["humanoid"]["z"]
CHASE_LOOK_DZ  = CHASE_OFFSET_BY_ROBOT["humanoid"]["look_dz"]
CHASE_POS_SMOOTH = 0.30   # 위치 추적 속도 (0=정지, 1=즉시)

# ── Container zoom 모드 — 컨테이너 안에선 robot 거의 바로 위에서 클로즈업 ──
CONTAINER_ZOOM_RADIUS = 5.5  # container 중심 기준 zoom 발동 거리 (stair 영역 포함)
CONTAINER_ZOOM_BY_ROBOT = {
    "humanoid": {
        "x": -0.5,
        "y": 0.0,
        "z": 2.0,     # H1 위 2m
        "look_dz": 0.0,
    },
    "quadruped": {
        "x": -0.3,
        "y": 0.0,
        "z": 1.2,     # Go2 위 1.2m (2.0 → 1.2, 더 가까이)
        "look_dz": 0.0,
    },
}
CONTAINER_ZOOM_OFFSET = CONTAINER_ZOOM_BY_ROBOT["humanoid"]  # legacy fallback
CHASE_OFFSET_SMOOTH = 0.10   # 전환 속도 (0.4초 transition @ 25Hz update)

# 챠스 카메라 state (side 별) — 위치 + 현재 offset (smoothed)
_CHASE_STATE: dict = {}
# 매치별 container 위치 캐시 — side → (cx, cy). Match setup 에서 채움.
_CONTAINER_POS: dict = {}


def _quat_rotate(quat, vec):
    """quaternion (w, x, y, z) 으로 3D vector 회전."""
    w, x, y, z = quat
    vx, vy, vz = vec
    # v' = v + 2*q.xyz × (q.xyz × v + q.w × v)
    cx = y*vz - z*vy
    cy = z*vx - x*vz
    cz = x*vy - y*vx
    tx = cx + w*vx
    ty = cy + w*vy
    tz = cz + w*vz
    rx = y*tz - z*ty
    ry = z*tx - x*tz
    rz = x*ty - y*tx
    return (vx + 2.0*rx, vy + 2.0*ry, vz + 2.0*rz)


def _update_chase_cameras(stage, blue_robot, red_robot,
                          blue_yaw_deg=0.0, red_yaw_deg=0.0,
                          blue_robot_type="humanoid", red_robot_type="humanoid"):
    """단순 follow camera — robot 위치만 추적, robot 의 spawn_yaw 로 offset 회전.

    robot_type 따라 카메라 offset 분기 — Go2 (작음) 면 더 가까이, H1 (큼) 면 더 멀리.
    """
    try:
        from pxr import UsdGeom, Gf
    except Exception:
        return

    for side, robot, yaw_deg, rt in (
        ("blue", blue_robot, blue_yaw_deg, blue_robot_type),
        ("red",  red_robot,  red_yaw_deg,  red_robot_type),
    ):
        try:
            pos, _quat = robot.get_world_pose()
            rx, ry, rz = float(pos[0]), float(pos[1]), float(pos[2])

            # robot 종류별 offset 선택
            chase_off = CHASE_OFFSET_BY_ROBOT.get(rt, CHASE_OFFSET_BY_ROBOT["humanoid"])
            zoom_off  = CONTAINER_ZOOM_BY_ROBOT.get(rt, CONTAINER_ZOOM_BY_ROBOT["humanoid"])

            # 위치 smoothing (지터 흡수)
            st = _CHASE_STATE.setdefault(side, {})
            if "px" not in st:
                st["px"], st["py"], st["pz"] = rx, ry, rz
            else:
                b = CHASE_POS_SMOOTH
                st["px"] = st["px"] * (1 - b) + rx * b
                st["py"] = st["py"] * (1 - b) + ry * b
                st["pz"] = st["pz"] * (1 - b) + rz * b
            sx, sy, sz = st["px"], st["py"], st["pz"]

            # ── Container zoom 판정: robot 이 container 영역 안인지 ──
            ctr = _CONTAINER_POS.get(side)
            in_container = False
            if ctr is not None:
                cdx = rx - ctr[0]
                cdy = ry - ctr[1]
                in_container = (cdx * cdx + cdy * cdy) < (CONTAINER_ZOOM_RADIUS ** 2)

            # target offset 결정 — robot 종류별 + container 안/밖
            if in_container:
                tgt_offx, tgt_offy = zoom_off["x"], zoom_off["y"]
                tgt_offz = zoom_off["z"]
                tgt_look_dz = zoom_off["look_dz"]
            else:
                tgt_offx, tgt_offy = chase_off["x"], chase_off["y"]
                tgt_offz = chase_off["z"]
                tgt_look_dz = chase_off["look_dz"]

            # offset smoothing — 영역 들락날락 시 카메라 부드럽게 전환
            if "offx" not in st:
                st["offx"], st["offy"], st["offz"], st["look_dz"] = (
                    tgt_offx, tgt_offy, tgt_offz, tgt_look_dz
                )
            else:
                a = CHASE_OFFSET_SMOOTH
                st["offx"]    = st["offx"]    * (1 - a) + tgt_offx    * a
                st["offy"]    = st["offy"]    * (1 - a) + tgt_offy    * a
                st["offz"]    = st["offz"]    * (1 - a) + tgt_offz    * a
                st["look_dz"] = st["look_dz"] * (1 - a) + tgt_look_dz * a
            off_x, off_y, off_z, look_dz = st["offx"], st["offy"], st["offz"], st["look_dz"]

            # body frame offset → spawn yaw 만큼 Z 회전 → world frame offset
            yaw_rad = math.radians(yaw_deg)
            cos_y, sin_y = math.cos(yaw_rad), math.sin(yaw_rad)
            offx_world = off_x * cos_y - off_y * sin_y
            offy_world = off_x * sin_y + off_y * cos_y
            cam_x = sx + offx_world
            cam_y = sy + offy_world
            cam_z = sz + off_z
            # 시선 = robot torso 높이
            tgt_x, tgt_y, tgt_z = sx, sy, sz + look_dz

            eye = Gf.Vec3d(cam_x, cam_y, cam_z)
            target = Gf.Vec3d(tgt_x, tgt_y, tgt_z)
            forward = target - eye
            forward.Normalize()
            world_up = Gf.Vec3d(0, 0, 1)
            right = Gf.Cross(forward, world_up)
            right.Normalize()
            up = Gf.Cross(right, forward)
            up.Normalize()
            rot = Gf.Matrix3d(
                right[0],    right[1],    right[2],
                up[0],       up[1],       up[2],
                -forward[0], -forward[1], -forward[2],
            )
            mat = Gf.Matrix4d(rot, eye)

            cam_path = f"/World/Cam_{side}"
            cam = UsdGeom.Camera.Define(stage, cam_path)
            xformable = UsdGeom.Xformable(cam)
            ops = xformable.GetOrderedXformOps()
            if ops:
                ops[0].Set(mat)
            else:
                xformable.ClearXformOpOrder()
                xformable.AddTransformOp().Set(mat)
        except Exception:
            pass


def _setup_spawn_pads(stage, blue_spawn, red_spawn):
    """각 팀 spawn 위치에 색깔 발판 (cylinder disc) 생성.

    Blue 팀: 파란색, Red 팀: 빨간색. 시각용만 (collision 없음).
    얇은 disc — 지면 위 1cm, 반경 0.6m. team 분간 + 스폰 위치 한눈에 보이게.

    추가: 맵에 이미 박혀있는 "start" mesh (빨간 알루미늄 발판) 는 visibility
    off — 우리 disc 만 깔끔하게 보이게.

    매치마다 재생성 (이전 pad 가 남아있으면 덮어씀).
    """
    print(f"[spawn_pad] 호출 — blue=({blue_spawn[0]:.1f},{blue_spawn[1]:.1f}) "
          f"red=({red_spawn[0]:.1f},{red_spawn[1]:.1f})")
    try:
        from pxr import UsdGeom, UsdShade, Sdf, Gf
    except Exception as e:
        print(f"[spawn_pad] pxr import 실패 (skip): {e}")
        return

    PAD_RADIUS = 0.6
    PAD_HEIGHT = 0.06   # 6cm — 살짝 두껍게 (이전 4cm 는 너무 얇아서 안 보임)
    PAD_Z = 0.03        # 중심 z. disc 가 z=0 ~ z=0.06 — 지면 위 살짝

    # ── 1. 맵의 옛 "start" mesh visibility off ──────────────────
    hidden_count = 0
    for prim in stage.Traverse():
        if prim.GetName() != "start":
            continue
        path_str = str(prim.GetPath())
        if "/MapBlue" not in path_str and "/MapRed" not in path_str:
            continue
        if not prim.IsA(UsdGeom.Imageable):
            continue
        try:
            imageable = UsdGeom.Imageable(prim)
            imageable.MakeInvisible()
            hidden_count += 1
        except Exception:
            pass
    if hidden_count:
        print(f"[spawn_pad] 옛 start mesh {hidden_count}개 hide")

    # ── 2. 색 Material 2개 생성 (Blue/Red) ───────────────────
    # displayColor primvar 만으로는 RTX 렌더러에서 색 안 보임.
    # 정식 UsdShade Material + UsdPreviewSurface 박아야 viewport 에서 색 보임.
    def _make_color_material(stage, path: str, rgb: tuple) -> UsdShade.Material:
        # 기존 prim 정리 — 매치마다 새로
        existing = stage.GetPrimAtPath(path)
        if existing and existing.IsValid():
            stage.RemovePrim(path)
        mat = UsdShade.Material.Define(stage, path)
        shader = UsdShade.Shader.Define(stage, f"{path}/PreviewSurface")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
            Gf.Vec3f(*rgb)
        )
        # emissive 강하게 (0.6x) — RTX RealTimePathTracing 모드에서 diffuse 만으론
        # 그림자/그늘에 묻혀 안 보임. 자체 발광 강화해서 어디서든 빛나는 발판.
        # 채도 보존을 위해 1.0x (full emissive) 는 피하고 0.6x.
        shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(
            Gf.Vec3f(rgb[0] * 0.6, rgb[1] * 0.6, rgb[2] * 0.6)
        )
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.3)
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
        shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(1.0)
        shader.CreateInput("useSpecularWorkflow", Sdf.ValueTypeNames.Int).Set(0)
        shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        return mat

    # ── 3. disc 생성 + Material 바인딩 ─────────────────────
    # 진한 saturated 색 — emissive 줄였으니 diffuse 자체가 진해야 잘 보임.
    specs = [
        ("Blue", blue_spawn, (0.0, 0.25, 0.95)),   # 진한 파랑 (남색 톤)
        ("Red",  red_spawn,  (0.95, 0.05, 0.10)),  # 진한 빨강 (선홍 톤)
    ]
    for label, spawn_xy, color in specs:
        pad_root = f"/World/SpawnPads/{label}"
        existing = stage.GetPrimAtPath(pad_root)
        if existing and existing.IsValid():
            stage.RemovePrim(pad_root)
        # Xform + position
        xform = UsdGeom.Xform.Define(stage, pad_root)
        xform.AddTranslateOp().Set(
            Gf.Vec3d(float(spawn_xy[0]), float(spawn_xy[1]), PAD_Z)
        )
        # Cylinder
        cyl = UsdGeom.Cylinder.Define(stage, f"{pad_root}/disc")
        cyl.CreateHeightAttr(PAD_HEIGHT)
        cyl.CreateRadiusAttr(PAD_RADIUS)
        cyl.CreateAxisAttr("Z")
        # displayColor (solid mode 폴백)
        cyl.CreateDisplayColorAttr().Set([Gf.Vec3f(*color)])
        # ★ Material 박기 (RTX 렌더러용)
        mat = _make_color_material(stage, f"{pad_root}/Material", color)
        UsdShade.MaterialBindingAPI(cyl.GetPrim()).Bind(mat)
        print(f"[spawn_pad] {label} → ({spawn_xy[0]:.1f}, {spawn_xy[1]:.1f}) color={color}")


def _setup_or_update_cameras(stage, blue_spawn, red_spawn):
    """각 팀 로봇 뒤에 카메라 prim + viewport 윈도우 생성/갱신.

    카메라 prim 은 매치마다 재사용 (위치만 갱신). viewport 윈도우는 1회만 생성.
    Isaac Sim API import 실패 시 조용히 skip — 기본 viewport 1개만 사용.
    """
    global _VIEWPORTS_CREATED
    try:
        from pxr import UsdGeom, Gf
    except Exception as e:
        print(f"[viewport] pxr import 실패: {e}")
        return

    cameras = (
        ("blue", blue_spawn, "/World/Cam_blue"),
        ("red",  red_spawn,  "/World/Cam_red"),
    )

    for side, spawn, cam_path in cameras:
        if ARGS.camera_mode == "overview":
            # 맵 전체 top-down — spawn 위 18m, 약간 기울여서 전체 보이게.
            # spawn (10, -11.82, 1.05) 가 map 의 한쪽 끝. 맵 중앙 (~0, 0) 위에서 비스듬히.
            map_center_x = float(spawn[0]) - 10.0  # spawn 기준 map 중앙 추정
            map_center_y = float(spawn[1]) + 11.82
            cam_x = map_center_x
            cam_y = map_center_y - 18.0   # 살짝 남쪽에서
            cam_z = 22.0                   # 높이
            target = Gf.Vec3d(map_center_x, map_center_y, 0.0)
            eye = Gf.Vec3d(cam_x, cam_y, cam_z)
        else:
            # chase 모드 — robot 뒤 5m, 위 2.5m
            cam_x = float(spawn[0]) - 5.0
            cam_y = float(spawn[1])
            cam_z = float(spawn[2]) + 2.5
            target = Gf.Vec3d(float(spawn[0]), float(spawn[1]), float(spawn[2]) + 0.8)
            eye = Gf.Vec3d(cam_x, cam_y, cam_z)

        # look-at rotation 계산
        forward = target - eye
        forward.Normalize()
        world_up = Gf.Vec3d(0, 0, 1)
        right = Gf.Cross(forward, world_up)
        right.Normalize()
        up = Gf.Cross(right, forward)
        up.Normalize()
        # USD Camera 기본: 보는 방향 = -Z, up = +Y
        #   row i = local axis i 의 world 방향
        rot = Gf.Matrix3d(
            right[0],    right[1],    right[2],
            up[0],       up[1],       up[2],
            -forward[0], -forward[1], -forward[2],
        )
        mat = Gf.Matrix4d(rot, eye)

        cam = UsdGeom.Camera.Define(stage, cam_path)
        xformable = UsdGeom.Xformable(cam)
        xformable.ClearXformOpOrder()
        xformable.AddTransformOp().Set(mat)
        try: cam.GetFocalLengthAttr().Set(15.0)  # wider FOV
        except Exception: pass

    # Viewport 윈도우 1회 생성 (이후 매치엔 같은 윈도우 재사용)
    if _VIEWPORTS_CREATED:
        return
    try:
        from omni.kit.viewport.utility import create_viewport_window
    except Exception as e:
        print(f"[viewport] create_viewport_window 사용 불가: {e}")
        return

    # 기본 Viewport 윈도우 숨기기 — 3개 뜨는 것 방지
    try:
        import omni.ui as ui
        for candidate in ("Viewport", "Viewport 1", "Viewport Next"):
            w = ui.Workspace.get_window(candidate)
            if w is not None:
                w.visible = False
                print(f"[viewport] 기본 '{candidate}' 숨김")
    except Exception as e:
        print(f"[viewport] 기본 viewport 숨김 실패 (무시): {e}")

    # 화면 좌우 분할 — 1920x1080 기준 각 945x950 (큰 사이즈, 좌우 동일)
    viewport_layout = [
        ("blue", "/World/Cam_blue",  30, 30, 945, 950),
        ("red",  "/World/Cam_red",  975, 30, 945, 950),
    ]
    for side, cam_path, px, py, w, h in viewport_layout:
        try:
            vp = create_viewport_window(
                name=f"Cam {side.upper()}",
                width=w, height=h,
                position_x=px, position_y=py,
            )
            vp.viewport_api.camera_path = cam_path
            print(f"[viewport] {side} viewport @ ({px},{py}) {w}x{h} → {cam_path}")
        except Exception as e:
            print(f"[viewport] {side} viewport 생성 실패: {e}")

    # 뷰포트 메뉴바 — 테스트 중엔 보이게 (RTX 모드/카메라 전환 등에 필요)
    try:
        import carb.settings
        settings = carb.settings.get_settings()
        for key in (
            "/persistent/exts/omni.kit.viewport.menubar.core/visible",
            "/exts/omni.kit.viewport.menubar.core/visible",
            "/persistent/exts/omni.kit.viewport.menubar.render/visible",
            "/persistent/exts/omni.kit.viewport.menubar.camera/visible",
            "/persistent/exts/omni.kit.viewport.menubar.display/visible",
            "/persistent/exts/omni.kit.viewport.menubar.lighting/visible",
        ):
            try: settings.set_bool(key, True)
            except Exception: pass
        print("[viewport] 메뉴바 표시 모드 (테스트용)")
    except Exception as e:
        print(f"[viewport] 메뉴바 설정 실패 (무시): {e}")

    _VIEWPORTS_CREATED = True


def _apply_isaaclab_ground_material(stage):
    """IsaacLab H1FlatEnvCfg.TerrainImporterCfg.physics_material 미러링 —
    학습환경 ground spec (μ_static=1.0, μ_dynamic=1.0, restitution=0.0) 을
    stage 안의 모든 collision-enabled prim (robot 제외) 에 강제 binding.

    ★ 학습 ↔ deployment 마찰력 mismatch 가 정책 망가뜨림 ★
    학습 IsaacLab rough_env terrain physicsMaterial = μ=1.0 (static=dynamic),
    restitution=0, multiply.
    이전엔 우리가 stairs μ=3.0 으로 올려서 climb-stuck 줄였지만 → 발이 너무
    단단히 박혀서 상체 숙임 + 정상 직전 자빠짐 발생. 정책이 학습 환경 분포
    밖에서 동작.
    → 모든 표면 μ=1.0 로 통일. 학습한 그대로 작동.
    """
    try:
        from pxr import UsdPhysics, UsdShade, Sdf
    except Exception as e:
        print(f"[setup] ground material — pxr import 실패: {e}")
        return

    # ★ 학습 환경 μ=1.0 통일 — 모든 표면 (stair/ramp/box/inner_plane/floor)
    TARGET_MU = 1.0

    # Physics material prim 생성
    mat_path = "/World/IsaacLabGroundMaterial"
    mat_prim = stage.GetPrimAtPath(mat_path)
    if not mat_prim or not mat_prim.IsValid():
        mat_prim = stage.DefinePrim(mat_path, "Material")
    physics_mat = UsdPhysics.MaterialAPI.Apply(mat_prim)
    physics_mat.CreateStaticFrictionAttr().Set(TARGET_MU)
    physics_mat.CreateDynamicFrictionAttr().Set(TARGET_MU)
    physics_mat.CreateRestitutionAttr().Set(0.0)
    mat_shade = UsdShade.Material(mat_prim)

    # collision prim 찾아서 binding (robot 제외)
    count = 0
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if "/H1" in path:
            continue
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        try:
            binding = UsdShade.MaterialBindingAPI.Apply(prim)
            # strongerThanDescendants — USD 의 다른 material 보다 우선.
            binding.Bind(mat_shade, materialPurpose="physics",
                         bindingStrength=UsdShade.Tokens.strongerThanDescendants)
            count += 1
        except Exception:
            pass
    print(f"[setup] ground material 적용 — μ={TARGET_MU}, restitution=0.0, {count}개 collision prim")

    # ★ USD 자체 material 강제 갱신 — binding 으로 override 안 되는 경우 대비.
    # 모든 PhysicsMaterialAPI 박힌 prim 의 μ 를 학습환경 값으로 강제.
    forced = 0
    for prim in stage.Traverse():
        if not prim.HasAPI(UsdPhysics.MaterialAPI):
            continue
        try:
            m = UsdPhysics.MaterialAPI(prim)
            sf_attr = m.GetStaticFrictionAttr()
            sf = sf_attr.Get() if sf_attr.HasAuthoredValue() else None
            df_attr = m.GetDynamicFrictionAttr()
            df = df_attr.Get() if df_attr.HasAuthoredValue() else None
            # 학습 값 (1.0) 과 다르면 (위든 아래든) 강제
            if sf != TARGET_MU or df != TARGET_MU:
                m.CreateStaticFrictionAttr().Set(TARGET_MU)
                m.CreateDynamicFrictionAttr().Set(TARGET_MU)
                m.CreateRestitutionAttr().Set(0.0)
                forced += 1
        except Exception:
            pass
    if forced:
        print(f"[setup] USD 자체 material {forced}개 μ → {TARGET_MU} (학습환경 통일)")

    # ★ inner_plane/floor 류 mesh 이름 기반 강제 적용 —
    # 단상 위 바닥 plane 처럼 CollisionAPI 만 있고 자체 material 없을 때
    # 상위 group/world material 로 떨어지면서 μ 가 낮을 수 있음.
    try:
        from pxr import UsdGeom
    except Exception:
        UsdGeom = None
    if UsdGeom is not None:
        plane_keywords = ("plane", "floor", "ground", "inner")
        plane_count = 0
        for prim in stage.Traverse():
            if not prim.IsA(UsdGeom.Mesh):
                continue
            name_low = prim.GetName().lower()
            if not any(kw in name_low for kw in plane_keywords):
                continue
            path = str(prim.GetPath())
            if "/H1" in path or "/Go2" in path:
                continue
            try:
                if not prim.HasAPI(UsdPhysics.CollisionAPI):
                    UsdPhysics.CollisionAPI.Apply(prim)
                binding = UsdShade.MaterialBindingAPI.Apply(prim)
                binding.Bind(mat_shade, materialPurpose="physics",
                             bindingStrength=UsdShade.Tokens.strongerThanDescendants)
                pm = UsdPhysics.MaterialAPI.Apply(prim)
                pm.CreateStaticFrictionAttr().Set(TARGET_MU)
                pm.CreateDynamicFrictionAttr().Set(TARGET_MU)
                pm.CreateRestitutionAttr().Set(0.0)
                plane_count += 1
            except Exception:
                pass
        if plane_count:
            print(f"[setup] floor/plane mesh {plane_count}개 → μ={TARGET_MU}")

    # ★ 계단/경사 collider contact offset ↑ (침투 방지) —
    # PhysX 기본 contact_offset ≈ 0.02m. stair edge 처럼 thin face 와 빠른 swing
    # leg 가 만나면 침투 후에야 detect → 다리가 mesh 안으로 들어감.
    # 0.05m 로 ↑ 하면 침투 시작 전에 contact response 발생.
    try:
        from pxr import PhysxSchema
        climb_keywords = ("stair", "ramp", "boxlong", "container", "hexagon")
        # 평평한 top 면 (inner_plane 등) 은 contact_offset 0.05m 적용 시
        # 몸통이 닿는 순간 5cm 침투 zone → 강한 corrective impulse → 튕김.
        # stair edge 처럼 thin face 만 offset 키우고, 평면은 default 유지.
        skip_keywords = ("inner", "plane", "floor", "ground", "top")
        co_count = 0
        for prim in stage.Traverse():
            if not prim.HasAPI(UsdPhysics.CollisionAPI):
                continue
            name_low = prim.GetName().lower()
            if not any(kw in name_low for kw in climb_keywords):
                continue
            if any(sk in name_low for sk in skip_keywords):
                continue
            path = str(prim.GetPath())
            if "/H1" in path or "/Go2" in path:
                continue
            try:
                pcol = PhysxSchema.PhysxCollisionAPI(prim)
                if not pcol:
                    pcol = PhysxSchema.PhysxCollisionAPI.Apply(prim)
                pcol.CreateContactOffsetAttr().Set(0.05)
                pcol.CreateRestOffsetAttr().Set(0.001)
                co_count += 1
            except Exception:
                pass
        if co_count:
            print(f"[setup] climb collider contact_offset 0.05m {co_count}개 (평면 제외)")
    except Exception as e:
        print(f"[setup] contact_offset 설정 실패 (무시): {e}")

    # ★ Climb mesh collision approximation 명시 강제 —
    # 진짜 stair 자빠짐 원인: stairs_1m_textured_.usdz 의 mesh 가
    # MaterialBindingAPI 만 있고 CollisionAPI 없음. PhysX 가 default 잡으면
    # convexHull 일 가능성 큰데, 그러면 계단 → 매끈한 경사로 변형 → 발 미끄러짐.
    # surface 별 명시:
    #   - stair → none (=triangleMesh): 정확한 step 모양 살림 (static body 권장)
    #   - ramp/boxlong → convexHull: 매끈한 면 / 각 박스 (단순)
    try:
        from pxr import PhysxSchema, UsdGeom
        approx_specs = {
            "stair":    "none",            # triangleMesh — step edge 정확
            "ramp":     "convexHull",      # 매끈한 경사면
            # boxlong: mesh collision 자체를 비활성화 — approximation 무관하게
            # robot 함몰 문제 발생.  대신 박스 cluster 위에 두꺼운 invisible
            # plane (두께 0.45m) 깔아서 collision 전담.  approximation 변경 X.
            "boxlong":  "__DISABLE__",
            "box_long": "__DISABLE__",
        }
        approx_skip = ("inner", "plane", "floor", "ground", "top", "marker")
        approx_count = {"stair": 0, "ramp": 0, "boxlong": 0}
        debug_approx = {"stair": 0, "ramp": 0, "boxlong": 0}
        for prim in stage.Traverse():
            if not prim.IsA(UsdGeom.Mesh):
                continue
            path_low = str(prim.GetPath()).lower()
            if "/h1" in path_low or "/go2" in path_low:
                continue
            matched_kw = None
            for kw in approx_specs.keys():
                if kw in path_low:
                    matched_kw = kw
                    break
            if matched_kw is None:
                continue
            name_low = prim.GetName().lower()
            if any(sk in name_low for sk in approx_skip):
                continue
            approx = approx_specs[matched_kw]
            kind = "boxlong" if matched_kw in ("boxlong", "box_long") else matched_kw
            # boxlong mesh — collision 자체 비활성. plane 이 담당.
            if approx == "__DISABLE__":
                try:
                    if not prim.HasAPI(UsdPhysics.CollisionAPI):
                        UsdPhysics.CollisionAPI.Apply(prim)
                    col_api = UsdPhysics.CollisionAPI(prim)
                    col_api.CreateCollisionEnabledAttr().Set(False)
                    approx_count[kind] = approx_count.get(kind, 0) + 1
                    if debug_approx[kind] < 2:
                        print(f"[setup] collision disable → {prim.GetPath()} "
                              f"({kind}, plane 이 담당)")
                        debug_approx[kind] += 1
                except Exception:
                    pass
                continue
            try:
                # CollisionAPI: 없을 때만 Apply (이미 있으면 그대로 둠 → Isaac Sim
                # auto-collider 충돌 경고 방지)
                if not prim.HasAPI(UsdPhysics.CollisionAPI):
                    UsdPhysics.CollisionAPI.Apply(prim)
                # MeshCollisionAPI: 이미 있으면 객체만 가져와서 attribute 수정 →
                # 재-Apply 안 함 (Isaac Sim 의 "Asset already has physics" 다이얼로그
                # 안 뜨게).
                if prim.HasAPI(UsdPhysics.MeshCollisionAPI):
                    mca = UsdPhysics.MeshCollisionAPI(prim)
                else:
                    mca = UsdPhysics.MeshCollisionAPI.Apply(prim)
                # 현재 approximation 이 target 과 같으면 set 자체도 skip (idempotent)
                approx_attr = mca.GetApproximationAttr()
                cur = approx_attr.Get() if approx_attr.HasAuthoredValue() else None
                if cur != approx:
                    mca.CreateApproximationAttr().Set(approx)
                    # ★ PhysX collision shape 재-cook 강제 — collisionEnabled 토글.
                    # USD attribute 변경만으로 PhysX 가 stale cooked mesh 그대로
                    # 쓸 수 있어서 boundingCube 적용 안 됨.  collisionEnabled 를
                    # False → True 로 토글하면 PhysX 가 새 approximation 으로 재
                    # cook.  boxlong (sim 함몰 fix) 에 특히 중요.
                    try:
                        col_api = UsdPhysics.CollisionAPI(prim)
                        ce_attr = col_api.GetCollisionEnabledAttr()
                        if ce_attr:
                            prev = ce_attr.Get() if ce_attr.HasAuthoredValue() else True
                            ce_attr.Set(False)
                            ce_attr.Set(prev if prev is not None else True)
                    except Exception:
                        pass
                approx_count[kind] = approx_count.get(kind, 0) + 1
                if debug_approx[kind] < 2:
                    cur_str = f" (was {cur})" if cur and cur != approx else ""
                    print(f"[setup] collision approx → {prim.GetPath()} "
                          f"({kind}={approx}){cur_str}")
                    debug_approx[kind] += 1
            except Exception:
                pass
        total_a = sum(approx_count.values())
        if total_a:
            kind_str = ", ".join(f"{k}={v}" for k, v in approx_count.items() if v)
            print(f"[setup] climb mesh approximation 강제 — 총 {total_a}개 ({kind_str}) "
                  f"[stair=none(triangleMesh), ramp=convexHull, boxlong=boundingCube]")
        else:
            print(f"[setup] climb mesh 매칭 못함 — payload mesh prim 이름 확인 필요")
        # 진단: boxlong 매칭 0 이면 매칭 못한 박스 mesh prim 출력
        if approx_count.get("boxlong", 0) == 0:
            print(f"[setup] ⚠️ boxlong 매칭 0개 — 박스 mesh prim path 자동 탐색:")
            for prim in stage.Traverse():
                if not prim.IsA(UsdGeom.Mesh):
                    continue
                p = str(prim.GetPath()).lower()
                if "box" in p and "/h1" not in p and "/go2" not in p:
                    print(f"[setup]   후보: {prim.GetPath()}")
    except Exception as e:
        print(f"[setup] collision approximation 강제 실패 (무시): {e}")

    # ★ 박스언덕 위에 invisible collision plane spawn —
    # 박스 mesh 의 collision 신뢰도 문제 (xform scale 미적용 추정) 우회.
    # inner_plane 패턴: 8-vertex cube mesh + invisible + CollisionAPI.
    # 박스 cluster 의 윗면 정확한 z=0.50 에 단단한 plane 깔아서 robot step-up.
    try:
        from pxr import UsdGeom, UsdPhysics, Gf, Sdf
        for side_scope in ("MapBlue", "MapRed"):
            group_path = f"/World/{side_scope}/Group_boxlong"
            group_prim = stage.GetPrimAtPath(group_path)
            if not group_prim or not group_prim.IsValid():
                continue
            # ── 박스 visual scale_z 0.45 → 0.20 (25cm 낮춤, 발 박힘 시각 해소) ──
            # translate_z 0.28 (원본) 유지.  world z range [0.28, 0.48].
            modified_count = 0
            for child in group_prim.GetChildren():
                name = child.GetName().lower()
                if not name.startswith("box_long"):
                    continue
                try:
                    scale_attr = child.GetAttribute("xformOp:scale")
                    if scale_attr and scale_attr.IsValid():
                        cur = scale_attr.Get()
                        scale_attr.Set(Gf.Vec3f(float(cur[0]), float(cur[1]), 0.20))
                    modified_count += 1
                except Exception as e:
                    print(f"[setup] {child.GetName()} scale 수정 실패: {e}")
            print(f"[setup] {side_scope} box_long {modified_count}개 visual scale_z "
                  f"0.45 → 0.20 (top z=0.48m, 발 박힘 25cm 보정)")
            # 박스 children xform translate 수집 (mesh 가 아닌 부모 Xform)
            boxes_xy = []
            for child in group_prim.GetChildren():
                name = child.GetName().lower()
                if not name.startswith("box_long"):
                    continue
                try:
                    xform_api = UsdGeom.XformCommonAPI(child)
                    t, _, _, _, _ = xform_api.GetXformVectors(0)
                    boxes_xy.append((float(t[0]), float(t[1])))
                except Exception:
                    pass
            if not boxes_xy:
                continue
            # 박스 mesh size: extent x ≈ 1.4 (half 0.7), y ≈ 2.8 (half 1.4)
            BOX_HALF_X = 0.7
            BOX_HALF_Y = 1.4
            min_x = min(b[0] for b in boxes_xy) - BOX_HALF_X
            max_x = max(b[0] for b in boxes_xy) + BOX_HALF_X
            min_y = min(b[1] for b in boxes_xy) - BOX_HALF_Y
            max_y = max(b[1] for b in boxes_xy) + BOX_HALF_Y
            cx = (min_x + max_x) / 2.0
            cy = (min_y + max_y) / 2.0
            sx = max_x - min_x
            sy = max_y - min_y
            # 박스 mesh 가 비활성이라 plane 이 박스 전체 collision 담당.
            # 박스언덕 collision plane 높이 = 실제 climb 높이 (box_long 메시 0.45 는
            # 시각만, collision 은 이 plane 이 담당). 0.40(기본) → 0.38(사용자 요청,
            # 더 쉽게). H1 학습 0.45 보다 낮아 쉬운 쪽(OOD 아님). 0.30 너무 쉬움 →
            # 0.38 은 0.40 보다 살짝 쉬움. 난이도 조절은 이 값만 바꾸면 됨.
            BOX_TOP_Z = 0.38         # 바닥에서 윗면까지 0.38m
            PLANE_THICKNESS = 0.38   # 박스 (collision) 전체 두께
            pz = BOX_TOP_Z / 2.0     # center = 0.19 → z range [0, 0.38]
            # invisible cube collider — UsdGeom.Cube primitive (size 2 → scale 로 조절)
            # 이름: cube_game obstacle 추출 시 box_long prefix 매칭 안 되게 (block 으로
            # 잘못 분류돼 path_planner 가 회피 시도하는 문제 회피).
            plane_path = f"{group_path}/_step_plane_boxlong"
            existing = stage.GetPrimAtPath(plane_path)
            if existing and existing.IsValid():
                # 이미 있으면 건너뜀 (idempotent)
                continue
            cube = UsdGeom.Cube.Define(stage, plane_path)
            UsdGeom.XformCommonAPI(cube).SetTranslate(Gf.Vec3d(cx, cy, pz))
            UsdGeom.XformCommonAPI(cube).SetScale(
                Gf.Vec3f(sx / 2.0, sy / 2.0, PLANE_THICKNESS / 2.0)
            )
            # invisible — 시각적으론 안 보이고 collision 만 작동.
            # (검수 완료 — 위치/크기 박스 cluster 와 정확히 일치 확인됨)
            UsdGeom.Imageable(cube).MakeInvisible()
            prim = cube.GetPrim()
            UsdPhysics.CollisionAPI.Apply(prim)
            # ★ 학습 환경 material 바인딩 (μ=1.0) —
            # _apply_isaaclab_ground_material 의 traverse 가 plane spawn 전에
            # 이미 끝났으므로 여기서 명시적으로 적용.
            try:
                from pxr import UsdShade as _UsdShade
                mat_prim = stage.GetPrimAtPath("/World/IsaacLabGroundMaterial")
                if mat_prim and mat_prim.IsValid():
                    mat_shade = _UsdShade.Material(mat_prim)
                    binding = _UsdShade.MaterialBindingAPI.Apply(prim)
                    binding.Bind(mat_shade, materialPurpose="physics",
                                 bindingStrength=_UsdShade.Tokens.strongerThanDescendants)
            except Exception as e:
                print(f"[setup] plane material 바인딩 실패: {e}")
            print(f"[setup] 박스언덕 invisible plane → {plane_path} "
                  f"center=({cx:.1f},{cy:.1f},{pz:.2f}) size=({sx:.1f}×{sy:.1f}×{PLANE_THICKNESS:.2f}) "
                  f"μ=1.0")
    except Exception as e:
        print(f"[setup] 박스언덕 plane spawn 실패 (무시): {e}")

    # ★ Climb 표면 별도 μ override 제거 — 모든 표면 μ=1.0 학습환경 통일.
    # 이전 stairs μ=3.0 / ramp μ=2.0 은 slip 방지 목적이었으나, 학습 환경 μ=1.0
    # 과 mismatch → 발이 너무 단단히 박혀서 상체 숙임 + 정상 직전 자빠짐 발생.
    # 학습한 μ=1.0 그대로 → 정책이 학습한 grip 분포에서 작동.
    # (위 _apply_isaaclab_ground_material 가 이미 모든 collision prim 에 μ=1.0
    #  binding 박았으므로 여기는 추가 처리 없음.)


class Match:
    """단일 매치 — Service 가 매번 새로 생성. World 는 외부에서 주입."""

    def __init__(self, world, cmd: dict):
        self.world = world
        self.cmd = cmd
        self.match_id: str = cmd.get("match_id", "")
        # 경기 시간 고정 180s (3분) — cmd.time_limit 무시. 운영 일관성.
        self.time_limit: float = 180.0
        self.blue_info: dict = cmd.get("blue") or {}
        self.red_info: dict = cmd.get("red") or {}
        self.map_id: Optional[str] = cmd.get("map_id")

        self.blue: Optional[TeamRobot] = None
        self.red: Optional[TeamRobot] = None
        self.start_time: float = 0.0
        self.aborted: bool = False

    def setup(self):
        """맵 + 양 팀 로봇 spawn. 호출 전에 World 는 이미 존재해야 함.

        흐름 (멀티-매치 안정성 필수):
            1. stage 에 맵 + H1 prim 모두 추가
            2. world.reset() — physics view 가 새 prim 들을 인식하도록
            3. Articulation wrapper (TeamRobot) 생성 — 이 시점에 metadata 사용 가능
            4. scene 에 등록 + 최종 reset
            5. cube_game / LLM 초기화
        """
        map_path = resolve_map_path(self.map_id)

        # ─── robot USD 선택 — 팀별 robot 종류 따라 분기 ─────────────────
        # server/main.py 의 state.blue_info["robot"] / red_info["robot"] 가
        # "humanoid" / "quadruped" 둘 중 하나. control panel 에서 선택됨.
        def _resolve_robot(robot_type: str) -> tuple[str, str]:
            """robot_type → (USD 절대경로, articulation prim 이름).
            한글 라벨 ('사족보행', '휴머노이드') 도 정규화 후 매칭.
            """
            rt = _normalize_robot_type(robot_type)
            if rt == "quadruped":
                usd, name = ARGS.go2_usd, "Go2"
            else:
                usd, name = ARGS.h1_usd, "H1"
            full = str(ROOT / usd) if not Path(usd).is_absolute() else usd
            return full, name

        # 한글 라벨 정규화 — control panel 이 '사족보행'/'휴머노이드' 보내면 영문으로.
        blue_robot_type = _normalize_robot_type(self.blue_info.get("robot"))
        red_robot_type  = _normalize_robot_type(self.red_info.get("robot"))
        blue_robot_usd, blue_robot_name = _resolve_robot(blue_robot_type)
        red_robot_usd, red_robot_name = _resolve_robot(red_robot_type)
        raw_blue = self.blue_info.get("robot")
        raw_red = self.red_info.get("robot")
        print(f"[setup] Blue robot = {raw_blue!r} → normalized={blue_robot_type} → {blue_robot_usd}")
        print(f"[setup] Red robot  = {raw_red!r} → normalized={red_robot_type} → {red_robot_usd}")

        # LLM 멀티모달 이미지 — <id>_llm_N.png 또는 map_<id>_llm_N.png 둘 다 인식.
        # 없으면 HUD 용 <id>.png 1장 fallback. 모두 없으면 text-only.
        map_image_bytes: list = []
        maps_dir = ROOT / "web" / "static" / "maps"
        # 1) llm 전용 이미지 (여러 장) — 두 가지 naming pattern 시도
        for n in range(1, 6):  # _llm_1 ~ _llm_5
            for pat in (f"{self.map_id}_llm_{n}.png", f"map_{self.map_id}_llm_{n}.png"):
                cand = maps_dir / pat
                if cand.exists():
                    try:
                        b = cand.read_bytes()
                        map_image_bytes.append(b)
                        print(f"[setup] LLM 이미지 #{n} 로드: {cand.name} ({len(b)}B)")
                    except Exception as e:
                        print(f"[setup] LLM 이미지 로드 실패 ({cand.name}): {e}")
                    break
        # 2) LLM 전용 이미지 없으면 HUD 이미지 fallback
        if not map_image_bytes:
            for candidate in (
                maps_dir / f"{self.map_id}.png",
                maps_dir / "basic.png",   # legacy
            ):
                if candidate.exists():
                    try:
                        map_image_bytes = [candidate.read_bytes()]
                        print(f"[setup] LLM 이미지 fallback: {candidate.name} ({len(map_image_bytes[0])}B)")
                    except Exception as e:
                        print(f"[setup] 맵 이미지 로드 실패 ({candidate.name}): {e}")
                    break
        if not map_image_bytes:
            print(f"[setup] 맵 이미지 없음 (map_id={self.map_id}) — text-only LLM")
            map_image_bytes = None

        # ─── 1. stage refs (맵 + H1) ─────────────────────────────────────
        # 맵 파일은 git 추적 안 함 — 운영자가 별도 배포 (USB/공유드라이브). 없으면 안내.
        if not map_path.exists():
            print("=" * 70)
            print(f"[setup] ⚠️ 맵 파일 없음: {map_path}")
            print(f"[setup] 운영자에게 받아서 다음 위치에 두세요:")
            print(f"[setup]   → {map_path.parent}/")
            print(f"[setup] 맵 파일은 git 추적 X — git pull 로 안 받아짐.")
            print("=" * 70)
            raise FileNotFoundError(f"맵 파일 없음: {map_path}")
        print(f"[setup] 맵 로드: {map_path}")
        add_reference_to_stage(str(map_path), "/World/MapBlue")
        add_reference_to_stage(str(map_path), "/World/MapRed")

        # 맵 USD 가 자체 PhysicsScene 를 들고오면 Isaac 물리씬과 2개 → PhysX 빨간 [Error].
        # 맵쪽 씬 비활성화 (world.reset 전이라 단일 씬으로 물리 초기화됨). 데이터 주도.
        try:
            import omni.usd as _omni_usd_ps
            _deactivate_map_physics_scenes(
                _omni_usd_ps.get_context().get_stage(), "/World/MapBlue", "/World/MapRed")
        except Exception as _e_ps:
            print(f"[setup] 맵 PhysicsScene 정리 skip ({_e_ps})")

        red_xform = XFormPrim("/World/MapRed", name="MapRed_xform")
        red_xform.set_world_pose(position=np.array([ARGS.map_separation, 0.0, 0.0]))

        # ─── spawn 위치 결정 — 우선순위: 맵의 'start' 타일 > 맵 JSON > CLI preset ───
        # 데이터 주도: 맵 안 /World/MapBlue/start (리스폰 타일) prim 을 직접 읽음.
        # → 맵에서 타일만 옮기면 스폰도 자동으로 따라감 (JSON/preset 수정 불필요).
        preset_pos, spawn_quat, spawn_yaw_deg = get_spawn(ARGS.spawn_preset)

        spawn_xy_from_tile = None
        try:
            import omni.usd as _omni_usd
            from pxr import UsdGeom as _UsdGeom, Usd as _Usd
            _stage = _omni_usd.get_context().get_stage()
            _mapblue = _stage.GetPrimAtPath("/World/MapBlue")
            _start = None
            if _mapblue and _mapblue.IsValid():
                for _p in _Usd.PrimRange(_mapblue):   # defaultPrim 중첩(/MapBlue/World/start)도 대응
                    if _p.GetName() == "start":
                        _start = _p
                        break
            if _start is not None:
                _t = _UsdGeom.Xformable(_start).ComputeLocalToWorldTransform(
                    _Usd.TimeCode.Default()).ExtractTranslation()
                spawn_xy_from_tile = (float(_t[0]), float(_t[1]))
                print(f"[setup] spawn from 맵 'start' 타일 ({_start.GetPath()}): "
                      f"({spawn_xy_from_tile[0]:.2f}, {spawn_xy_from_tile[1]:.2f})")
            else:
                print("[setup] 맵에 'start' 타일 prim 없음 — JSON/preset 로 폴백")
        except Exception as e:
            print(f"[setup] 'start' 타일 읽기 실패 ({e}) — JSON/preset 로 폴백")

        spawn_from_json = None
        if spawn_xy_from_tile is None:
            try:
                map_json_path = ROOT / "web" / "static" / "maps" / f"{self.map_id}.json"
                if map_json_path.exists():
                    import json as _json
                    with open(map_json_path, encoding="utf-8") as _f:
                        _map_data = _json.load(_f)
                    sp = _map_data.get("spawn")
                    if isinstance(sp, list) and len(sp) >= 2:
                        spawn_from_json = sp
                        print(f"[setup] spawn from {self.map_id}.json: ({sp[0]:.2f}, {sp[1]:.2f})")
            except Exception as e:
                print(f"[setup] spawn JSON 로드 실패 ({e}) — preset 사용")

        if spawn_xy_from_tile is not None:
            spawn_pos = np.array([spawn_xy_from_tile[0], spawn_xy_from_tile[1],
                                  float(preset_pos[2])], dtype=np.float32)
            _spawn_src = "맵 start 타일"
        elif spawn_from_json is not None:
            spawn_pos = np.array([float(spawn_from_json[0]), float(spawn_from_json[1]),
                                  float(preset_pos[2])], dtype=np.float32)
            _spawn_src = f"{self.map_id}.json"
        else:
            spawn_pos = preset_pos
            _spawn_src = f"preset({ARGS.spawn_preset})"
        print(f"[setup] spawn 최종 [{_spawn_src}]: pos=({spawn_pos[0]:.1f},{spawn_pos[1]:.1f},{spawn_pos[2]:.1f}) yaw={spawn_yaw_deg:.0f}°")

        # robot 종류별 spawn z — 학습 init_state pos.z 와 동일.
        # H1: ~1.05m. Go2: ~0.40m. 근데 사용자 USD 의 foot mesh 가 base 기준
        # 살짝 낮으면 spawn z 0.40 에서 발 침투 → 충격 → 뒤집힘. Go2 는 0.55
        # 정도로 약간 여유 두고 떨어지면서 자세 회복 (학습 분포 안).
        ROBOT_SPAWN_Z = {"humanoid": 1.05, "quadruped": 0.55}
        blue_spawn = spawn_pos.copy()
        red_spawn = spawn_pos.copy()
        blue_spawn[2] = ROBOT_SPAWN_Z.get(blue_robot_type, 1.05)
        red_spawn[2]  = ROBOT_SPAWN_Z.get(red_robot_type, 1.05)
        red_spawn[0] += ARGS.map_separation
        print(f"[setup] Blue spawn z = {blue_spawn[2]:.2f} ({blue_robot_type})")
        print(f"[setup] Red  spawn z = {red_spawn[2]:.2f} ({red_robot_type})")

        blue_prim_path = f"/World/MapBlue/{blue_robot_name}"
        red_prim_path  = f"/World/MapRed/{red_robot_name}"
        print(f"[setup] Blue robot USD reference: {blue_robot_usd} → {blue_prim_path}")
        add_reference_to_stage(blue_robot_usd, blue_prim_path)
        print(f"[setup] Red robot USD reference:  {red_robot_usd} → {red_prim_path}")
        add_reference_to_stage(red_robot_usd, red_prim_path)

        # Ground physics material — first reset 전에 적용해야 PhysX scene 이
        # 처음부터 학습환경 material (μ=1.0, restitution=0) 으로 인식.
        # (적용을 reset 후로 미루면 이미 등록된 contact material 이 변경 안 됨.)
        import omni.usd as _omni_usd
        _apply_isaaclab_ground_material(_omni_usd.get_context().get_stage())

        # ─── 2. physics 재초기화 (핵심 — 멀티 매치 대응) ────────────────
        # 새 prim 들이 physics view 에 등록되도록 reset.
        # 이걸 안 하면 2번째 매치에서 Articulation._metadata == None 발생.
        print("[setup] world.reset() — physics view 초기화")
        self.world.reset()

        # ─── 3. Articulation wrapping (TeamRobot 생성) ──────────────────
        blue_pt = str(resolve_team_pt(self.blue_info.get("team_id"), blue_robot_type))
        red_pt  = str(resolve_team_pt(self.red_info.get("team_id"), red_robot_type))

        print(f"[setup] Blue 로봇 wrap (robot={blue_robot_type}, pt={blue_pt})")
        self.blue = TeamRobot(
            side="blue",
            team_name=self.blue_info.get("name", "Blue"),
            strategy=self.blue_info.get("strategy", ""),
            spawn_world_pos=blue_spawn,
            spawn_world_quat=spawn_quat,
            spawn_yaw_deg=spawn_yaw_deg,
            robot_prim_path=blue_prim_path,
            cube_root_path="/World/MapBlue/Group_cube",
            policy_pt_path=blue_pt,
            api_key=ARGS.gemini_api_key,
            time_limit=self.time_limit,
            collect_radius=ARGS.collect_radius,
            map_image_bytes=map_image_bytes,
            robot_type=blue_robot_type,
        )

        # ★ tensor view 재구성 — Blue 의 PhysX solver iter / CCD 설정 변경이
        # global articulation_view 를 invalidate 할 수 있음 (특히 Go2 처럼
        # collision 구조 복잡한 robot). Red wrap 전에 reset 으로 view 재초기화.
        print("[setup] Blue wrap 후 world.reset() — tensor view 재구성")
        self.world.reset()

        print(f"[setup] Red 로봇 wrap (robot={red_robot_type}, pt={red_pt})")
        self.red = TeamRobot(
            side="red",
            team_name=self.red_info.get("name", "Red"),
            strategy=self.red_info.get("strategy", ""),
            spawn_world_pos=red_spawn,
            spawn_world_quat=spawn_quat,
            spawn_yaw_deg=spawn_yaw_deg,
            robot_prim_path=red_prim_path,
            cube_root_path="/World/MapRed/Group_cube",
            policy_pt_path=red_pt,
            api_key=ARGS.gemini_api_key,
            time_limit=self.time_limit,
            collect_radius=ARGS.collect_radius,
            map_image_bytes=map_image_bytes,
            robot_type=red_robot_type,
        )

        # ─── 4. scene 등록 + 최종 reset ─────────────────────────────────
        self.world.scene.add(self.blue.robot)
        self.world.scene.add(self.red.robot)
        self.world.reset()

        # ─── 5. cube_game / LLM / verify / cameras ───────────────────────
        stage = omni.usd.get_context().get_stage()
        self.blue.setup_after_reset(stage)
        self.red.setup_after_reset(stage)

        self._verify_joint_order()

        # 각 팀 로봇 뒤에 카메라 + 별도 viewport 윈도우
        _setup_or_update_cameras(stage, self.blue.spawn_pos, self.red.spawn_pos)

        # Spawn 발판 (시각용 disc) — Blue 파랑, Red 빨강
        _setup_spawn_pads(stage, self.blue.spawn_pos, self.red.spawn_pos)

        # 🎥 카메라 zoom 모드용 — container 위치 캐시 (chase 카메라가 사용)
        _CONTAINER_POS.clear()
        for side, robot in (("blue", self.blue), ("red", self.red)):
            try:
                for ob in robot.cube_game.obstacles:
                    if ob.kind == "platform" and ob.name.startswith("container"):
                        _CONTAINER_POS[side] = (float(ob.pos_xy[0]), float(ob.pos_xy[1]))
                        print(f"[camera] {side} container @ ({ob.pos_xy[0]:.1f}, {ob.pos_xy[1]:.1f}) "
                              f"— zoom radius {CONTAINER_ZOOM_RADIUS}m")
                        break
            except Exception:
                pass
        # 다음 매치 위해 chase state 의 offset smoothing 도 reset
        for side in ("blue", "red"):
            st = _CHASE_STATE.get(side, {})
            for k in ("offx", "offy", "offz", "look_dz", "px", "py", "pz"):
                st.pop(k, None)

        # USD → JSON 동기화 (HUD 가 항상 실제 cube/obstacle 위치 표시)
        # USD 가 source of truth, JSON 은 자동 갱신.
        self._sync_map_json_from_usd()

    def _sync_map_json_from_usd(self):
        """USD 에서 추출한 cube/obstacle 위치를 <map_id>.runtime.json 에 출력.

        .runtime.json 은 .gitignore 처리 — git pull 시 conflict 안 남.
        HUD /api/maps 가 .json 위에 .runtime.json 을 merge 해서 표시.
        zones/briefing 등 static config 는 .json 에 유지 (git 추적).
        """
        if not self.map_id:
            return
        try:
            import json as _json
            runtime_path = ROOT / "web" / "static" / "maps" / f"{self.map_id}.runtime.json"
            cg = self.blue.cube_game
            data = {
                "cubes": [
                    {"id": c.id, "pos": [round(c.pos_xy[0], 2), round(c.pos_xy[1], 2)],
                     "z": round(c.z, 2)}
                    for c in cg.cubes
                ],
                "obstacles": [
                    {"name": ob.name,
                     "pos": [round(ob.pos_xy[0], 2), round(ob.pos_xy[1], 2)],
                     "radius": round(ob.radius, 2), "kind": ob.kind}
                    for ob in cg.obstacles
                ],
                "climb_entries": {
                    name: [round(xy[0], 2), round(xy[1], 2)]
                    for name, xy in cg.climb_entries.items()
                },
            }
            with open(runtime_path, "w", encoding="utf-8") as f:
                _json.dump(data, f, indent=2, ensure_ascii=False)
            print(f"[map_sync] {runtime_path.name} ← USD cubes={len(cg.cubes)} "
                  f"obstacles={len(cg.obstacles)} climb_entries={len(cg.climb_entries)}")
        except Exception as e:
            print(f"[map_sync] JSON 동기화 실패 (무시): {e}")

    def _verify_joint_order(self):
        # IsaacLab 학습 환경도 같은 USD articulation 을 그대로 wrap 하므로 dof_names
        # 순서가 학습 시 obs/action 순서와 동일. 별도 reorder 불필요. 개수만 확인.
        # ★ robot 종류별 기대 관절 수: 휴머노이드(H1)=19, 사족(Go2)=12.
        #   (이전엔 19 하드코딩 → Go2(12)를 오탐했음.)
        EXPECTED = {"humanoid": 19, "quadruped": 12}
        LABEL = {"humanoid": "H1(휴머노이드)", "quadruped": "Go2(사족)"}
        for side in ("blue", "red"):
            rw = getattr(self, side, None)
            if rw is None or getattr(rw, "robot", None) is None:
                continue
            try:
                dof_names = list(rw.robot.dof_names)
            except AttributeError:
                try:
                    dof_names = list(rw.robot.get_dof_names())
                except AttributeError:
                    print(f"[verify][{side}] dof_names 조회 실패")
                    continue
            n = len(dof_names)
            exp = EXPECTED.get(rw.robot_type)
            label = LABEL.get(rw.robot_type, rw.robot_type)
            if exp is None:
                print(f"[verify][{side}] ⚠️ unknown robot_type={rw.robot_type!r} (joints={n})")
            elif n == exp:
                print(f"[verify][{side}] ✓ {label} joints {n}개 ({dof_names[:3]}...{dof_names[-1]})")
            else:
                print(f"[verify][{side}] ⚠️ joints {n} ≠ {exp} ({label} 기대값) — 정책/로봇 불일치, 확인 필요.")

    def run(self, ws: BackendClient):
        """매치 메인 루프. 10Hz state broadcast, cmd poll.

        흐름:
            1. setup_complete 이벤트 송신 → backend 가 HUD 와 동기 진입 시작
            2. begin_play 명령 대기 (대기 중에도 world step + policy 로 로봇 자세 유지)
            3. begin_play 수신 → 게임 카운트다운 시작 → 메인 루프 진입
        """
        # 1. setup_complete 송신
        if ws:
            ws.send({"events": [{"type": "setup_complete", "actor": "system",
                                 "detail": {"match_id": self.match_id}}]})
        print(f"[match {self.match_id}] setup 완료, begin_play 명령 대기...")

        # 2. begin_play 대기 — robot 정책 돌리며 stable 유지
        step_count = 0
        wait_start = time.time()
        WAIT_TIMEOUT_S = 30.0   # backend 가 30초 안에 begin_play 안 보내면 자체 시작 (안전망)
        while sim_app.is_running():
            cmd = ws.poll_command() if ws else None
            if cmd:
                name = cmd.get("cmd")
                if name == "begin_play":
                    print(f"[match {self.match_id}] begin_play 수신 — 게임 시작")
                    break
                elif name == "abort_match":
                    print(f"[match {self.match_id}] begin_play 전에 abort 수신")
                    self.aborted = True
                    return
                elif name == "start_match":
                    # begin_play 대기 중 새 start_match — 큐에 되돌리고 abort
                    print(f"[match {self.match_id}] 대기 중 새 start_match — abort 후 재시작")
                    try:
                        ws.cmd_queue.put_nowait(cmd)
                    except Exception:
                        pass
                    self.aborted = True
                    return
                elif name == "set_phase":
                    target = cmd.get("phase")
                    if target and target != "playing":
                        print(f"[match {self.match_id}] 대기 중 set_phase={target} — abort")
                        self.aborted = True
                        return
            if time.time() - wait_start > WAIT_TIMEOUT_S:
                print(f"[match] begin_play 타임아웃 ({WAIT_TIMEOUT_S}s) — 자체 시작")
                break
            # 50Hz policy_step 에서 apply_action 으로 target 보냄. PhysX drive PD 가 매 sim step 적용.
            if step_count % DECIMATION == 0:
                try:
                    self.blue.policy_step()
                    self.red.policy_step()
                except Exception:
                    pass
            # 1 physics substep (1/200s) — 학습환경 sim.step() 과 동일.
            self.world.step(render=False)
            # render 는 50Hz (DECIMATION 마다) — viewport 부드러움 충분.
            if step_count % DECIMATION == 0:
                try:
                    self.world.render()
                except Exception:
                    pass
            step_count += 1

        # 3. 게임 카운트다운 시작
        self.start_time = time.time()
        print(f"\n[match {self.match_id}] PLAYING 시작 (time_limit={self.time_limit}s)")

        step_count = 0
        last_broadcast_t = 0.0
        last_pos_log_t = -100.0    # 주기적 위치 스냅샷 타이머 (1Hz)
        pending_events: list[dict] = []

        try:
            while sim_app.is_running():
                # backend 명령 처리
                cmd = ws.poll_command() if ws else None
                if cmd:
                    name = cmd.get("cmd")
                    if name == "abort_match":
                        print(f"[match {self.match_id}] abort 명령 수신")
                        self.aborted = True
                        break
                    elif name == "start_match":
                        # 진행 중인데 새 start_match — 현재 abort 후 Service 가 새 매치 시작.
                        # cmd 를 큐에 다시 put 해서 다음 idle_loop 에서 잡히게 함.
                        print(f"[match {self.match_id}] 새 start_match 수신 — 현재 abort 후 재시작")
                        try:
                            ws.cmd_queue.put_nowait(cmd)
                        except Exception:
                            pass
                        self.aborted = True
                        break
                    elif name == "set_phase":
                        # 운영자가 playing 외 phase 로 전환 — abort 와 동일하게 처리
                        target = cmd.get("phase")
                        if target and target != "playing":
                            print(f"[match {self.match_id}] set_phase={target} — abort 처리")
                            self.aborted = True
                            break
                    elif name == "pause":
                        # 매치 종료 buildup 동안 robot 동작 정지 (검은 화면 방지)
                        # velocity_cmd = 0 으로 강제, 메인 루프 빠져나옴
                        print(f"[match {self.match_id}] pause 명령 수신 — robot 정지")
                        try:
                            self.blue.velocity_cmd = np.zeros(3, dtype=np.float32)
                            self.red.velocity_cmd = np.zeros(3, dtype=np.float32)
                        except Exception:
                            pass
                        # 메인 루프 종료 (이후 set_phase=result 로 정식 종료)
                        break

                elapsed = time.time() - self.start_time
                if elapsed > self.time_limit:
                    print(f"[match {self.match_id}] 시간 종료")
                    break
                if self.blue.cube_game.is_complete() and self.red.cube_game.is_complete():
                    print(f"[match {self.match_id}] 양 팀 완료")
                    break

                if step_count % DECIMATION == 0:
                    self.blue.policy_step()
                    self.red.policy_step()

                # 1 physics substep — PhysX drive PD 가 매 sim step 자동 적용.
                self.world.step(render=False)
                if step_count % DECIMATION == 0:
                    try:
                        self.world.render()
                    except Exception:
                        pass
                step_count += 1

                # game_step 이벤트에 공통 컨텍스트(pos/phase/카운트) 부착 후 수집
                pending_events.extend(self.blue._enrich_events(self.blue.game_step(elapsed)))
                pending_events.extend(self.red._enrich_events(self.red.game_step(elapsed)))
                # ★ 주기적 위치 스냅샷 (1Hz) — trajectory/replay/판정 분석용
                if elapsed - last_pos_log_t >= 1.0:
                    last_pos_log_t = elapsed
                    pending_events.append(self.blue.position_snapshot(elapsed))
                    pending_events.append(self.red.position_snapshot(elapsed))

                # 🎆 파티클 frame advance (active burst 들 ballistic motion)
                _PARTICLE_MGR.update()

                # 챠스 카메라 update — chase 모드에서만 robot 추적. overview 면 고정.
                if ARGS.camera_mode == "chase" and step_count % 3 == 0:
                    _update_chase_cameras(
                        omni.usd.get_context().get_stage(),
                        self.blue.robot, self.red.robot,
                        blue_yaw_deg=self.blue.spawn_yaw_deg,
                        red_yaw_deg=self.red.spawn_yaw_deg,
                        blue_robot_type=self.blue.robot_type,
                        red_robot_type=self.red.robot_type,
                    )

                # 10Hz state broadcast — pending events 함께 비움
                now = time.time()
                if now - last_broadcast_t > 0.1:
                    ws.send(self._build_state(elapsed, pending_events)) if ws else None
                    pending_events = []
                    last_broadcast_t = now
        finally:
            # 어떤 종료 경로든 final state 전송 (abort 포함)
            elapsed = time.time() - self.start_time
            final = self._build_state(elapsed, pending_events)
            final["events"].append({
                "type": "info",
                "actor": "system",
                "detail": {"reason": "match_aborted" if self.aborted else "match_ended",
                           "elapsed": elapsed},
            })
            if ws:
                ws.send(final)
            print(f"[match {self.match_id}] 종료. "
                  f"Blue cube={self.blue.cube_score_points()} / Red cube={self.red.cube_score_points()}")

    def _build_state(self, elapsed: float, events: list[dict]) -> dict:
        return {
            "time_left": max(0.0, self.time_limit - elapsed),
            "blue": {
                "cube_score": self.blue.cube_score_points(),
                "collision_penalty": self.blue.collision_points(),
                "fall_penalty": self.blue.fall_points(),
            },
            "red": {
                "cube_score": self.red.cube_score_points(),
                "collision_penalty": self.red.collision_points(),
                "fall_penalty": self.red.fall_points(),
            },
            "events": list(events),
        }

    def teardown(self):
        """매치 종료 후 정리 — 다음 매치 위해.

        순서가 중요:
            1. world.stop()       — physics 정지 (view 잠금 해제)
            2. world.scene.clear()— scene registry 비움 (articulation views 포함)
            3. stage.RemovePrim() — stage 에서 맵/로봇 prim 제거
        """
        # 0. 챠스 카메라 smoothing state 리셋
        _CHASE_STATE.clear()

        # 1. 시뮬 정지
        try:
            self.world.stop()
        except Exception as e:
            print(f"[teardown] world.stop 실패 (무시): {e}")

        # 2. scene 전체 비우기 — articulation view 도 함께 해제됨
        try:
            self.world.scene.clear()
        except Exception as e:
            print(f"[teardown] scene.clear 실패 (무시): {e}")

        # 3. stage prim 제거
        try:
            stage = omni.usd.get_context().get_stage()
            # 🎆 파티클 cleanup — active burst 모두 제거
            try:
                _PARTICLE_MGR.cleanup_all()
            except Exception:
                pass
            # MapBlue/MapRed + SpawnPads + Particles root 정리
            for path in ["/World/MapBlue", "/World/MapRed", "/World/SpawnPads", "/World/Particles"]:
                try:
                    prim = stage.GetPrimAtPath(path)
                    if prim and prim.IsValid():
                        stage.RemovePrim(path)
                except Exception as e:
                    print(f"[teardown] {path} 제거 실패 (무시): {e}")
        except Exception as e:
            print(f"[teardown] stage 접근 실패 (무시): {e}")

        self.blue = None
        self.red = None


class Service:
    """Isaac Sim 서비스 — 부팅 후 backend 명령 대기, 매치 실행 반복."""

    def __init__(self):
        self.world: Optional[World] = None
        self.ws: Optional[BackendClient] = None

    def boot(self):
        self.world = World(
            physics_dt=PHYSICS_DT,
            rendering_dt=RENDER_DT,
            stage_units_in_meters=1.0,
        )
        self.world.reset()  # 빈 stage 로 시작
        if ARGS.backend_url:
            self.ws = BackendClient(ARGS.backend_url)
            self.ws.start()
            print(f"[boot] BackendClient 시작 → {ARGS.backend_url}")
        print("[boot] Isaac Sim 서비스 준비 완료. start_match 명령 대기...")

    def idle_loop(self):
        """IDLE — render 만 유지하면서 backend 의 start_match 명령 대기.

        반환: 받은 start_match 명령 dict. shutdown 이면 None.
        """
        while sim_app.is_running():
            cmd = self.ws.poll_command() if self.ws else None
            if cmd:
                name = cmd.get("cmd")
                if name == "start_match":
                    print(f"[idle] start_match 수신: blue={cmd.get('blue',{}).get('team_id')} "
                          f"red={cmd.get('red',{}).get('team_id')} map={cmd.get('map_id')}")
                    return cmd
                elif name == "abort_match":
                    print("[idle] abort_match 수신 — 진행 중인 매치 없음, 무시")
                else:
                    # set_phase 등 기타 명령은 idle 에서 무시
                    pass
            self.world.step(render=True)
        return None

    def run_one_match(self, cmd: dict):
        # 이전 매치가 paused 상태로 남아있으면 teardown 후 새 setup
        if hasattr(self, "_paused_match") and self._paused_match is not None:
            print(f"[match] 이전 매치 teardown (paused 상태에서)")
            try:
                self._paused_match.teardown()
            except Exception as e:
                print(f"[match] 이전 teardown 예외 (무시): {e}")
            self._paused_match = None

        match = Match(self.world, cmd)
        try:
            match.setup()
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"[match] setup 실패: {e}")
            if self.ws:
                self.ws.send({
                    "events": [{"type": "error", "actor": "system",
                                "detail": {"reason": "setup_failed", "msg": str(e)}}],
                })
            return
        try:
            match.run(self.ws)
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"[match] run 예외: {e}")
        # teardown 즉시 X — paused 상태로 유지 (다음 start_match 까지).
        # 검은 화면 방지: world 가 남아있어 viewport 가 마지막 상태 그대로 보여줌.
        # robot velocity 만 0 으로 강제 (정지) — frozen scene 유지.
        try:
            if match.blue is not None:
                match.blue.velocity_cmd = np.zeros(3, dtype=np.float32)
            if match.red is not None:
                match.red.velocity_cmd = np.zeros(3, dtype=np.float32)
        except Exception:
            pass
        # buildup 3초 동안 frozen scene 유지 — HUD 가 result 페이지로 전환할 시간 확보.
        # render 만 step → 화면 그대로 보이지만 robot 정지.
        print(f"[match] 종료 → buildup 3초 frozen scene 유지...")
        import time as _time
        _t_end = _time.time() + 3.0
        while _time.time() < _t_end and sim_app.is_running():
            self.world.step(render=True)
        # buildup 끝 — teardown (viewport 비움)
        try:
            match.teardown()
            print(f"[match] teardown 완료 → idle (viewport 비움, Isaac 유지)")
        except Exception as e:
            print(f"[match] teardown 실패 (무시): {e}")
        self._paused_match = None

    def serve(self):
        """메인 서비스 루프 — idle ↔ match 반복."""
        while sim_app.is_running():
            cmd = self.idle_loop()
            if cmd is None:
                break  # sim_app 종료
            self.run_one_match(cmd)
        # 종료 — 남은 paused 매치 정리
        if hasattr(self, "_paused_match") and self._paused_match is not None:
            try:
                self._paused_match.teardown()
            except Exception:
                pass

    def shutdown(self):
        if self.ws:
            self.ws.stop()


def main():
    service = Service()
    try:
        service.boot()
        service.serve()
    except KeyboardInterrupt:
        print("\n[main] 사용자 중단")
    except Exception:
        import traceback
        traceback.print_exc()
    finally:
        service.shutdown()
        sim_app.close()


if __name__ == "__main__":
    main()
