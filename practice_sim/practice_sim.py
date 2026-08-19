"""연습 시뮬 — 본선과 같은 시스템에서 내 로봇 1대로 전략·주행 연습.

본선 엔진(engine.py = 본선 main.py 사본)을 그대로 import 해서, 백엔드/HUD/
사운드/상대팀 없이 로봇 1대만 돌린다. LLM 전략 → 경로 → 제어 → 정책의
4층 구조는 본선과 100% 동일.

사용 (한 줄):
    isaaclab.sh -p practice_sim.py --pt my_policy.pt
옵션:
    --pt PATH          내 정책 (play.py 가 export 한 policy.pt — JIT)
    --strategy X       전략문 텍스트 또는 파일 경로 (기본: strategy.txt)
    --robot TYPE       humanoid | quadruped (생략 시 pt 출력차원으로 자동판별)
    --map PATH         연습맵 .usdz (기본: assets/map_practice.usdz)
    --time-limit SEC   연습 시간 (기본 180 = 본선과 동일, 0 = 무제한)
    --gui              헤드리스 대신 로컬 창 (모니터 있는 PC 용)
    --no-car           차량 비활성 (베스트에포트)

화면 보기 (헤드리스 기본):
    브라우저에서 http://<서버IP>:5173/ → "UI for any streaming app" 선택
"""

from __future__ import annotations

import argparse
import base64
import os
import sys
from pathlib import Path

PRACTICE_DIR = Path(__file__).resolve().parent

# ─────────────────────────────────────────────────────────────
# 0. practice 전용 인자 파싱 (engine import 전 — argv 를 깨끗하게)
# ─────────────────────────────────────────────────────────────
def _parse_practice_args():
    p = argparse.ArgumentParser(description="본선 동일 시스템 1로봇 연습 시뮬")
    p.add_argument("--pt", default=None,
                   help="내 정책 policy.pt (생략 시 strategy.txt 의 '정책:' → my_policy.pt 순)")
    p.add_argument("--strategy", default=str(PRACTICE_DIR / "strategy.txt"),
                   help="전략 파일 경로 (또는 전략문 텍스트 자체)")
    p.add_argument("--robot", choices=["humanoid", "quadruped"], default=None,
                   help="로봇 종류 (생략 시 strategy.txt 의 '로봇:' → pt 자동판별 순)")
    p.add_argument("--map", default=str(PRACTICE_DIR / "assets" / "map_practice.usdz"),
                   help="연습맵 .usdz")
    p.add_argument("--h1-usd", default=str(PRACTICE_DIR / "assets" / "h1" / "h1.usd"))
    p.add_argument("--go2-usd", default=str(PRACTICE_DIR / "assets" / "go2" / "go2.usd"))
    # 기본 90 — 본선은 게임PC 랙(RT×~0.5)으로 "벽시계 180초" 동안 실제 ~90 sim-초만 로봇이
    #   활동함. practice 는 sim-time 제한이라 90 으로 줄여야 본선 로봇 활동량과 같아짐.
    #   (--speed 0.5 와 합치면 관전 시간 = 90/0.5 = 180 벽시계초 = 본선 방송 3분과 동일.)
    p.add_argument("--time-limit", type=float, default=90.0,
                   help="연습 게임 시간(sim 초). 기본 90 = 본선 랙 체감(~90초)에 맞춤. 0 = 무제한")
    p.add_argument("--gui", action="store_true", help="헤드리스 대신 로컬 창")
    # 기본 0.5 — 본선 게임PC(2로봇+GUI+OBS 부하)가 ~RT×0.5 로 돌아 그 체감에 맞춤.
    #   진짜 실시간으로 보려면 --speed 1.0. (물리·점수·행동은 배율 무관 — 재생 속도만.)
    p.add_argument("--speed", type=float, default=0.5,
                   help="재생 배율 (기본 0.5=대회 체감 맞춤 / 1.0=실시간 / 2.0=빨리). 물리·점수·행동엔 영향 X")
    p.add_argument("--no-car", action="store_true", help="차량 비활성 (베스트에포트)")
    p.add_argument("--gemini-key", default="", help="(운영자용) Gemini 키 직접 지정")
    return p.parse_args()


PARGS = _parse_practice_args()

# ─────────────────────────────────────────────────────────────
# 1. LLM 키 로드 — ① --gemini-key ② 환경변수 ③ practice_key.bin
#    practice_key.bin: 운영진이 배포하는 난독화 키 (열어봐도 평문 아님).
#    키가 없으면 LLM 없이 규칙 기반으로 동작 (연습은 가능).
# ─────────────────────────────────────────────────────────────
_KEY_SALT = b"NCRC2026-practice-v1"   # scripts/make_practice_key.py 와 동일해야 함


def _load_practice_key() -> str:
    if PARGS.gemini_key:
        return PARGS.gemini_key
    env = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if env:
        return env
    kf = PRACTICE_DIR / "practice_key.bin"
    if kf.exists():
        try:
            blob = base64.b64decode(kf.read_bytes())
            key = bytes(b ^ _KEY_SALT[i % len(_KEY_SALT)] for i, b in enumerate(blob))
            return key.decode("utf-8").strip()
        except Exception as e:
            print(f"[practice] practice_key.bin 해독 실패({e}) — LLM 없이 진행")
    return ""


API_KEY = _load_practice_key()

# ─────────────────────────────────────────────────────────────
# 전략 파일 = 작전 카드: "로봇:" / "정책:" 설정줄 + 전략문 본문.
#   로봇: 사족          ← 사족/휴머노이드 (quadruped/humanoid/go2/h1 도 OK)
#   정책: my_go2_v2.pt  ← 폴더에 넣어둔 pt 파일 이름 (여러 개 중 선택)
#   (나머지 줄 전부 = 전략문. '#' 으로 시작하는 줄/주석은 무시)
# 우선순위: CLI 옵션 > 전략 파일 설정 > 자동(기본값/pt 자동판별)
# ─────────────────────────────────────────────────────────────
def _norm_robot(s: str):
    s = (s or "").strip().lower()
    if any(k in s for k in ("quad", "사족", "go2", "4족")):
        return "quadruped"
    if any(k in s for k in ("human", "휴머", "이족", "h1", "2족")):
        return "humanoid"
    return None


def _split_config_strategy(text: str):
    """전략 파일 → (설정 dict, 전략문). '키: 값' 줄과 # 주석을 걷어낸다."""
    config, body = {}, []
    keys = {"로봇": "robot", "robot": "robot",
            "정책": "pt", "pt": "pt", "policy": "pt", "피티": "pt"}
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith("───"):
            continue
        matched = False
        for k, dest in keys.items():
            for sep in (":", "="):
                if stripped.lower().startswith(k.lower() + sep) or stripped.startswith(k + sep):
                    val = stripped.split(sep, 1)[1].split("#")[0].strip()
                    if val:
                        config[dest] = val
                    matched = True
                    break
            if matched:
                break
        if not matched:
            body.append(stripped)
    return config, "\n".join(body).strip()


_strategy_arg = PARGS.strategy
if Path(_strategy_arg).exists():
    _raw = Path(_strategy_arg).read_text(encoding="utf-8")
    FILE_CONFIG, STRATEGY = _split_config_strategy(_raw)
    print(f"[practice] 작전 카드 로드: {_strategy_arg}")
    if FILE_CONFIG:
        print(f"[practice]   설정: {FILE_CONFIG}")
else:
    FILE_CONFIG, STRATEGY = {}, _strategy_arg.strip()
    print(f"[practice] 전략문 (인라인, {len(STRATEGY)}자)")
if not STRATEGY:
    STRATEGY = "가까운 큐브부터 순서대로 모은다."
    print("[practice] 전략문 비어있음 → 기본 전략 사용")

# ─────────────────────────────────────────────────────────────
# 2. 본선 엔진 import — 이 시점에 Isaac Sim 부팅됨
#    engine._parse_args() 가 argv 를 읽으므로, engine 이 아는 플래그만 남긴다.
# ─────────────────────────────────────────────────────────────
sys.argv = [sys.argv[0]] + ([] if PARGS.gui else ["--headless"])
sys.path.insert(0, str(PRACTICE_DIR))

print("[practice] Isaac Sim 부팅 중... (1~2분)")
import engine  # noqa: E402  ← SimulationApp 생성 + TeamRobot 등 전체 로드

# engine 전역 설정 주입 (argparse 플래그 철자 무관하게 직접 세팅)
engine.ARGS.gemini_api_key = API_KEY
engine.ARGS.h1_usd = str(Path(PARGS.h1_usd).resolve())
engine.ARGS.go2_usd = str(Path(PARGS.go2_usd).resolve())

import time  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import omni.usd  # noqa: E402
from isaacsim.core.utils.stage import add_reference_to_stage  # noqa: E402

# 헤드리스면 WebRTC livestream — 학생이 :5173 web-viewer 로 관전
if not PARGS.gui:
    try:
        from isaacsim.core.utils.extensions import enable_extension
        engine.sim_app.set_setting("/app/window/drawMouse", True)
        # 스트림 화질: 브라우저 창 크기에 맞춰 렌더 해상도 조절 (고정 1080p 업스케일 블러 방지)
        engine.sim_app.set_setting("/app/livestream/allowResize", True)
        enable_extension("omni.kit.livestream.webrtc")
        print("[practice] WebRTC livestream ON → http://<서버IP>:5173/ 에서 관전")
    except Exception as e:
        print(f"[practice] livestream 활성 실패(무시): {e}")

# 큐브 수집 파티클 OFF — 연습은 이벤트 로그/복기 중심이라 시각효과 불필요
try:
    engine._PARTICLE_MGR.spawn_burst = lambda *a, **k: None
except Exception:
    pass


# ─────────────────────────────────────────────────────────────
# 3. 정책 파일 분석 — JIT(policy.pt)와 체크포인트(model_best.pt) 둘 다 지원
#    체크포인트면 actor 가중치로 MLP 재구성 → JIT 변환해서 사용 (학생 실수 1순위
#    "model_best.pt 를 넣음" 을 에러 대신 자동 처리. eval 파이프라인과 동일 로직)
# ─────────────────────────────────────────────────────────────
def _policy_dims_any(pt_path: str):
    """(in_dim, out_dim, 'jit'|'checkpoint'|None) — 형식 무관 차원 추출."""
    try:
        m = torch.jit.load(pt_path, map_location="cpu").eval()
        ind = outd = None
        for n, p in m.named_parameters():
            if "weight" in n and len(p.shape) == 2:
                if ind is None:
                    ind = int(p.shape[1])
                outd = int(p.shape[0])
        if outd is not None:
            return ind, outd, "jit"
    except Exception:
        pass
    try:
        import re as _re
        ck = torch.load(pt_path, map_location="cpu", weights_only=False)
        if isinstance(ck, dict):
            sd = None
            for key in ("actor_state_dict", "model_state_dict"):
                if isinstance(ck.get(key), dict):
                    sd = ck[key]
                    break
            if sd is None:
                sd = ck
            lyr = []
            for k, v in sd.items():
                if (k.endswith(".weight") and "critic" not in k.lower()
                        and hasattr(v, "ndim") and v.ndim == 2):
                    nums = _re.findall(r"\d+", k)
                    lyr.append((int(nums[-1]) if nums else 0, k))
            if lyr:
                lyr.sort()
                ind = int(sd[lyr[0][1]].shape[1])
                outd = int(sd[lyr[-1][1]].shape[0])
                return ind, outd, "checkpoint"
    except Exception:
        pass
    return None, None, None


def _ensure_jit_policy(pt_path: str) -> str:
    """JIT 면 그대로, 체크포인트면 actor MLP 재구성 → JIT 변환본 경로 반환."""
    ind, outd, fmt = _policy_dims_any(pt_path)
    if fmt == "jit":
        return pt_path
    if fmt != "checkpoint":
        print("=" * 64)
        print(f"[practice] ⚠️ 정책 파일을 읽을 수 없습니다: {pt_path}")
        print("[practice] play.py 의 exported/policy.pt 또는 학습 model_best.pt 를 넣어주세요.")
        print("=" * 64)
        raise SystemExit(2)

    print(f"[practice] 체크포인트(model_best.pt 형식) 감지 → JIT 자동 변환 "
          f"(입력 {ind} / 출력 {outd})")
    import re as _re
    import torch.nn as nn
    ck = torch.load(pt_path, map_location="cpu", weights_only=False)
    sd = None
    for key in ("actor_state_dict", "model_state_dict"):
        if isinstance(ck.get(key), dict):
            sd = ck[key]
            break
    if sd is None:
        sd = ck
    lyr = []
    for k, v in sd.items():
        if (k.endswith(".weight") and "critic" not in k.lower()
                and hasattr(v, "ndim") and v.ndim == 2):
            nums = _re.findall(r"\d+", k)
            lyr.append((int(nums[-1]) if nums else 0, k, k[: -len("weight")] + "bias"))
    lyr.sort()
    mods = []
    for i, (_idx, wk, bk) in enumerate(lyr):
        w = sd[wk]
        lin = nn.Linear(int(w.shape[1]), int(w.shape[0]))
        lin.weight.data.copy_(w)
        if bk in sd:
            lin.bias.data.copy_(sd[bk])
        mods.append(lin)
        if i < len(lyr) - 1:
            mods.append(nn.ELU())
    net = nn.Sequential(*mods).eval()
    cache = PRACTICE_DIR / ".jit_cache"
    cache.mkdir(exist_ok=True)
    out = cache / (Path(pt_path).stem + ".jit.pt")
    torch.jit.script(net).save(str(out))
    print(f"[practice] 변환 완료 → {out.name} (다음부턴 캐시 사용)")
    return str(out)


def _detect_robot_type(pt_path: str) -> str:
    _ind, outd, _fmt = _policy_dims_any(pt_path)
    if outd == 12:
        return "quadruped"
    if outd == 19:
        return "humanoid"
    print(f"[practice] ⚠️ pt 출력차원 {outd} 비표준/판독불가 → humanoid 가정")
    return "humanoid"


# 정책 파일: CLI --pt > 전략 파일 '정책:' > 기본 my_policy.pt
_pt_raw = PARGS.pt or FILE_CONFIG.get("pt") or "my_policy.pt"
_pt = Path(_pt_raw)
if not _pt.is_absolute():
    _pt = PRACTICE_DIR / _pt          # 상대경로는 practice_sim 폴더 기준
PT_PATH = str(_pt.resolve())
if not Path(PT_PATH).exists():
    print("=" * 64)
    print(f"[practice] ⚠️ 정책 파일 없음: {PT_PATH}")
    print("[practice] pt 파일을 practice_sim 폴더에 넣고, strategy.txt 의")
    print("[practice] '정책: <파일명>' 줄에 이름을 적어주세요. (play.py 의 policy.pt)")
    print("=" * 64)
    raise SystemExit(2)

# 로봇 종류: CLI --robot > 전략 파일 '로봇:' > pt 출력차원 자동판별
ROBOT_TYPE = PARGS.robot or _norm_robot(FILE_CONFIG.get("robot")) or _detect_robot_type(PT_PATH)
print(f"[practice] 로봇: {ROBOT_TYPE} / 정책: {PT_PATH}")

# 로봇 표기 ↔ pt 차원 교차검증 — pt 가 진실. 불일치면 자동 교정 (잘못된 몸에
# 잘못된 정책을 꽂으면 정책 실패 → 무한 낙하라, 경고-후-진행은 의미 없음)
_ind, _outd, _fmt = _policy_dims_any(PT_PATH)
_pt_robot = {12: "quadruped", 19: "humanoid"}.get(_outd)
if _pt_robot and _pt_robot != ROBOT_TYPE:
    print(f"[practice] ⚠️ 카드/옵션은 '{ROBOT_TYPE}' 인데 pt 는 {_pt_robot} 정책(출력 {_outd})"
          f" → {_pt_robot} 로 자동 교정해서 진행합니다. (strategy.txt 의 '로봇:' 줄 확인)")
    ROBOT_TYPE = _pt_robot

# JIT 보장 — 체크포인트(model_best.pt)면 여기서 자동 변환
PT_EFFECTIVE = _ensure_jit_policy(PT_PATH)

MAP_PATH = Path(PARGS.map).resolve()
if not MAP_PATH.exists():
    print("=" * 64)
    print(f"[practice] ⚠️ 연습맵 없음: {MAP_PATH}")
    print("[practice] 운영진에게 받은 map_practice.usdz 를 assets/ 에 두세요.")
    print("=" * 64)
    raise SystemExit(2)


# ─────────────────────────────────────────────────────────────
# 4. 월드 + 맵 + 로봇 1대 셋업 (본선 Match.setup 의 단일 버전)
# ─────────────────────────────────────────────────────────────
def setup_single(world):
    print(f"[practice] 맵 로드: {MAP_PATH}")
    # ⚠️ 경로는 본선과 동일하게 /World/MapBlue — engine 의 박스언덕 collision plane
    # 생성 루프가 MapBlue/MapRed 하드코딩이라 /World/Map 이면 plane 이 안 깔려
    # 박스언덕이 뻥 뚫림 (스모크에서 실제 발생).
    add_reference_to_stage(str(MAP_PATH), "/World/MapBlue")

    # 맵 USD 가 자체 PhysicsScene 를 들고오면 Isaac 물리씬과 2개 → PhysX 빨간 [Error].
    # 맵쪽 씬 비활성화 (engine 공유 헬퍼, 타입 탐색 — 어떤 연습맵이든 안전).
    try:
        engine._deactivate_map_physics_scenes(
            omni.usd.get_context().get_stage(), "/World/MapBlue")
    except Exception as _e_ps:
        print(f"[practice] 맵 PhysicsScene 정리 skip ({_e_ps})")

    # spawn — 우선순위: 맵의 'start' 타일(리스폰 타일) > preset. (+ robot 별 z)
    spawn_pos, spawn_quat, spawn_yaw_deg = engine.get_spawn(engine.ARGS.spawn_preset)
    spawn_pos = np.array(spawn_pos, dtype=np.float32)
    # 맵 안 /World/MapBlue/start prim 위치를 직접 읽어 XY 덮어쓰기 (데이터 주도).
    # → 맵에서 'start' 타일만 옮기면 스폰도 자동 추종 (preset/JSON 수정 불필요).
    try:
        from pxr import UsdGeom as _UsdGeom, Usd as _Usd
        _stage0 = omni.usd.get_context().get_stage()
        _mb = _stage0.GetPrimAtPath("/World/MapBlue")
        _start = None
        if _mb and _mb.IsValid():
            for _p in _Usd.PrimRange(_mb):   # defaultPrim 중첩(/MapBlue/World/start)도 대응
                if _p.GetName() == "start":
                    _start = _p
                    break
        if _start is not None:
            _t = _UsdGeom.Xformable(_start).ComputeLocalToWorldTransform(
                _Usd.TimeCode.Default()).ExtractTranslation()
            spawn_pos[0], spawn_pos[1] = float(_t[0]), float(_t[1])
            print(f"[practice] spawn: 맵 'start' 타일 ({_start.GetPath()}) "
                  f"→ ({float(_t[0]):.2f}, {float(_t[1]):.2f})")
        else:
            print(f"[practice] spawn: 맵에 'start' prim 없음 → preset "
                  f"({engine.ARGS.spawn_preset}) ({float(spawn_pos[0]):.2f}, {float(spawn_pos[1]):.2f})")
    except Exception as _e:
        print(f"[practice] spawn: 'start' 타일 읽기 실패 ({_e}) → preset")
    ROBOT_SPAWN_Z = {"humanoid": 1.05, "quadruped": 0.55}
    spawn_pos[2] = ROBOT_SPAWN_Z[ROBOT_TYPE]

    robot_usd = engine.ARGS.go2_usd if ROBOT_TYPE == "quadruped" else engine.ARGS.h1_usd
    robot_name = "Go2" if ROBOT_TYPE == "quadruped" else "H1"
    robot_prim_path = f"/World/MapBlue/{robot_name}"
    if not Path(robot_usd).exists():
        print(f"[practice] ⚠️ 로봇 USD 없음: {robot_usd} (assets/ 구성 확인)")
        raise SystemExit(2)
    # H1 은 메시 본체가 payloads/geometries.usd 에 분리돼 있음 — 없으면 시각/콜리전
    # 둘 다 빠진 깡통이 돼 "안 보이고 바닥 뚫고 무한 낙하" (스모크에서 실제 발생).
    if ROBOT_TYPE == "humanoid":
        geo = Path(robot_usd).parent / "payloads" / "geometries.usd"
        if not geo.exists():
            print(f"[practice] ❌ H1 에셋 불완전 — {geo} 없음.")
            print("[practice]    이 파일(메시 본체)이 없으면 로봇이 화면에 안 보이고 바닥을 뚫고")
            print("[practice]    계속 떨어집니다. 운영진에게 geometries.usd 를 받아 위 경로에 넣어주세요.")
            raise SystemExit(2)
    print(f"[practice] 로봇 USD: {robot_usd} → {robot_prim_path}")
    add_reference_to_stage(robot_usd, robot_prim_path)

    # 지면/등반 콜리전 셋업 — 본선과 동일 함수 (μ=1.0, 계단/램프 근사, 박스언덕 플레인)
    stage = omni.usd.get_context().get_stage()
    engine._apply_isaaclab_ground_material(stage)

    print("[practice] world.reset() — physics 초기화")
    world.reset()

    robot = engine.TeamRobot(
        side=robot_name,   # 연습은 단일 로봇 — 로그 라벨을 팀(블루/레드)이 아닌 H1/Go2 로
        team_name="연습",
        strategy=STRATEGY,
        spawn_world_pos=spawn_pos,
        spawn_world_quat=spawn_quat,
        spawn_yaw_deg=spawn_yaw_deg,
        robot_prim_path=robot_prim_path,
        cube_root_path="/World/MapBlue/Group_cube",
        policy_pt_path=PT_EFFECTIVE,
        api_key=API_KEY,
        time_limit=(PARGS.time_limit if PARGS.time_limit > 0 else 9e9),
        collect_radius=engine.ARGS.collect_radius,
        map_image_bytes=None,          # 연습은 text-only LLM
        robot_type=ROBOT_TYPE,
    )
    world.scene.add(robot.robot)
    world.reset()

    stage = omni.usd.get_context().get_stage()
    robot.setup_after_reset(stage)

    if PARGS.no_car:
        try:
            robot.cube_game.car_route = []
            print("[practice] 차량 비활성 (--no-car)")
        except Exception as e:
            print(f"[practice] 차량 비활성 실패(무시): {e}")

    if not API_KEY:
        print("[practice] ⚠️ LLM 키 없음 — 규칙 기반(키워드) 전략으로 동작합니다.")
    return robot


# ─────────────────────────────────────────────────────────────
# 5. 이벤트 → 사람이 읽는 콘솔 출력
# ─────────────────────────────────────────────────────────────
_EVENT_LABEL = {
    "cube_collected": "🟦 큐브 수집!  +100",
    "fall":           "💥 낙상  −50",
    "collision":      "🚗 충돌  −30",
    "car_collision":  "🚗 차량 충돌  −30",
}


def _print_events(events, elapsed):
    for ev in events:
        t = ev.get("type", "")
        if t in ("position_snapshot",):
            continue
        label = _EVENT_LABEL.get(t)
        detail = ev.get("detail", {}) or {}
        if label:
            print(f"[{elapsed:6.1f}s] {label}  {detail.get('reason', '')}")
        elif t == "reset":
            print(f"[{elapsed:6.1f}s] 🔄 리스폰 ({detail.get('reason', '?')})")
        elif t:
            print(f"[{elapsed:6.1f}s] · {t} {str(detail)[:60]}")


def _score_line(robot):
    cube = robot.cube_score_points()
    fall = robot.fall_points()
    col = robot.collision_points()
    return f"점수 {cube - fall - col:+d}  (큐브 {cube:+d} / 낙상 -{fall} / 충돌 -{col})"


def _phase_korean(phase):
    """planner phase 문자열 → 사람이 읽는 설명."""
    p = str(phase or "")
    for key, label in (
        ("box_climb_attempt", "박스언덕 등반 시도 중"),
        ("box_traverse", "박스언덕 위 이동 중"),
        ("box_axis_align", "박스언덕 위 정렬 중"),
        ("box_descent", "박스언덕 하산 중"),
        ("box_climb", "박스언덕 등반 중"),
        ("ramp_up", "경사로 오르는 중"),
        ("ramp_down", "경사로 내려오는 중"),
        ("stairs", "계단 구간"),
        ("to_top", "단상 오르는 중"),
        ("to_marker", "등반 입구로 이동 중"),
        ("descent", "하강 중"),
        ("direct", "큐브로 이동 중"),
    ):
        if key in p:
            return label
    return p or "이동 중"


def _fmt_pos(ev):
    pos = ev.get("pos") or (ev.get("detail") or {}).get("pos")
    if pos is not None and len(pos) >= 2:
        return f"({pos[0]:.1f},{pos[1]:.1f})"
    return "(?,?)"


_FALL_REASON = {
    "fall_out": "맵 밖/바닥 아래로 추락",
    "fallen": "몸이 넘어짐",
    "fall_timeout": "넘어진 채 회복 못함",
    "stuck_timeout": "정체 끝 리스폰",
}


def _print_debrief(robot, history, total_t, max_tilt):
    """연습 종료 후 복기 리포트 — 어디서·뭘 하다가 잃었는지 한눈에."""
    bar = "─" * 16
    print(f"\n{bar} 복기 리포트 {bar}")

    gets = [(t, ev) for t, ev in history if ev.get("type") == "cube_collected"]
    falls = [(t, ev) for t, ev in history if ev.get("type") == "fall"]
    cols = [(t, ev) for t, ev in history
            if ev.get("type") in ("collision", "car_collision")]
    stucks = [(t, ev) for t, ev in history
              if ev.get("type") == "info"
              and (ev.get("detail") or {}).get("reason") == "stuck"]

    # ── 수집 타임라인 + 페이스 ──
    n_all = len(robot.cube_game.cubes)
    print(f"🟦 수집 {len(gets)}/{n_all}")
    for t, ev in gets:
        det = ev.get("detail") or {}
        cid = det.get("cube_id", det.get("id", ""))
        cid = f"cube_{cid}" if isinstance(cid, int) else (str(cid) or "cube")
        print(f"   {t:6.1f}s  {cid}  {_fmt_pos(ev)}")
    if gets:
        msgs = [f"첫 큐브 {gets[0][0]:.1f}s"]
        if len(gets) >= 2:
            avg = (gets[-1][0] - gets[0][0]) / (len(gets) - 1)
            msgs.append(f"평균 간격 {avg:.1f}s")
        tail_gap = total_t - gets[-1][0]
        if tail_gap > 20 and len(gets) < n_all:
            msgs.append(f"⚠️ 마지막 수집 후 {tail_gap:.0f}s 공백 ← 시간을 잃은 구간")
        print("   └ " + " · ".join(msgs))
    else:
        print("   └ 수집 0개 — 로봇이 걷는지부터 확인 (상태줄 cmd 는 나가는데 pos 가 안 변하면 정책 문제)")

    # ── 낙상: 언제·어디서·뭘 하다가 ──
    if falls:
        print(f"💥 낙상 {len(falls)}회")
        for t, ev in falls:
            det = ev.get("detail") or {}
            why = _FALL_REASON.get(str(det.get("reason", "")),
                                   str(det.get("reason", "넘어짐")))
            extra = " · 자세 무너짐" if det.get("weird_posture") else ""
            print(f"   {t:6.1f}s  {_fmt_pos(ev)}  {_phase_korean(ev.get('phase'))} — {why}{extra}")
        spots = {}
        for t, ev in falls:
            p = ev.get("pos") or (0, 0)
            k = (round(float(p[0])), round(float(p[1])))
            spots[k] = spots.get(k, 0) + 1
        rep = [k for k, v in spots.items() if v >= 2]
        if rep:
            where = " · ".join(f"({a},{b}) 부근" for a, b in rep)
            print(f"   └ {where} 반복 낙상 — 그쪽 큐브는 후순위/포기 전략도 방법!")
    else:
        print("💥 낙상 0회 — 안정적!")

    # ── 차량 충돌 ──
    if cols:
        print(f"🚗 차량 충돌 {len(cols)}회")
        for t, ev in cols:
            print(f"   {t:6.1f}s  {_fmt_pos(ev)}  {_phase_korean(ev.get('phase'))} — 차량 동선과 겹침")
        print("   └ 전략문에 '차량 근처 큐브는 뒤로/포기' 같은 우선순위를 줘보세요.")
    else:
        print("🚗 차량 충돌 0회")

    # ── 정체 ──
    if stucks:
        print(f"🐢 정체 {len(stucks)}회 (10초+ 제자리)")
        for t, ev in stucks:
            print(f"   {t:6.1f}s  {_fmt_pos(ev)}  {_phase_korean(ev.get('phase'))}")
        print("   └ 같은 곳에서 자주 막히면 그 경로/큐브를 전략문에서 빼는 게 이득일 수 있어요.")

    # ── 자세 (낙상 없을 때만 — 낙상은 위에서 이미 설명) ──
    if not falls and max_tilt[0] > 0:
        deg, at = max_tilt
        if deg < 15:
            print(f"🧍 자세: 안정적 (최대 기울기 {deg:.0f}°)")
        else:
            print(f"🧍 자세: 최대 기울기 {deg:.0f}° ({at:.1f}s) — 넘어지진 않았지만 아슬아슬했어요")

    # ── 남은 큐브 ──
    coll = robot.cube_game.collected
    remaining = [c for c in robot.cube_game.cubes
                 if c.id not in coll and getattr(c, "name", None) not in coll]
    if remaining:
        print(f"📋 남은 큐브 {len(remaining)}개")
        parts = []
        ag = getattr(robot, "agent", None)
        for c in remaining:
            # 지형 표기 — 게임의 큐브 분류기(_cube_category, nearest-platform 기반 data-driven)를
            #   그대로 사용해 단상(hexagon)/컨테이너(container)/박스언덕(box_long)을 구분.
            #   (z 임계 하드코딩 X — 맵 위치가 바뀌어도 견고, LLM 이 보는 분류와 일치.)
            cat = ""
            try:
                if ag is not None:
                    cat = ag._cube_category(c) or ""
            except Exception:
                cat = ""
            if "HEXAGON" in cat:
                tag = " [단상 위]"
            elif "CONTAINER" in cat:
                tag = " [컨테이너 위]"
            elif "BOX-LONG" in cat or "BOX-HIGH" in cat:
                tag = " [박스언덕 위]"
            elif "미로" in cat:
                tag = " [박스미로 안]"
            elif cat:
                tag = ""   # GROUND / 단독박스(평지 취급) / BORDER → 표기 없음
            else:
                # 폴백 (agent 없을 때만 — 매치 후엔 보통 존재). 대략 높이로.
                tag = " [높은 곳]" if c.z >= 1.1 else (" [박스언덕 위]" if c.z > 0.7 else "")
            parts.append(f"cube_{c.id} ({c.pos_xy[0]:.1f},{c.pos_xy[1]:.1f}){tag}")
        for i in range(0, len(parts), 3):
            print("   " + " · ".join(parts[i:i + 3]))

    print(f"{bar}{'─' * 14}{bar}")
    print("💡 데이터를 분석해 가장 큰 손실 원인을 찾아보세요:")
    print("   · 넘어짐·자세 불안     → 강화학습 보상함수를 수정해 재학습 (내 정책 업그레이드)")
    print("   · 동선·우선순위·시간 공백 → 전략문 개선 (LLM 의 큐브 선택이 바뀝니다)")
    print("   한 번에 하나씩 바꿔야 효과 비교가 쉬워요!")


# ─────────────────────────────────────────────────────────────
# 6. 메인
# ─────────────────────────────────────────────────────────────
def main():
    world = engine.World(
        physics_dt=engine.PHYSICS_DT,
        rendering_dt=engine.RENDER_DT,
        stage_units_in_meters=1.0,
    )
    world.reset()

    robot = setup_single(world)

    # 카메라 — 맵 전체가 보이는 조망 시점 (기본 카메라가 원점에 박혀있는 것 방지)
    try:
        from isaacsim.core.utils.viewports import set_camera_view
        set_camera_view(eye=[0.0, -32.0, 28.0], target=[0.0, 2.0, 0.0])
        print("[practice] 카메라: 맵 전체 조망 시점")
    except Exception as e:
        print(f"[practice] 카메라 설정 실패(무시): {e}")

    # 워밍업 — 정책으로 자세 안정 (본선의 begin_play 대기와 동일 역할)
    print("[practice] 자세 안정화 (3초)...")
    for step in range(int(3.0 / engine.PHYSICS_DT)):
        if step % engine.DECIMATION == 0:
            robot.policy_step()
        world.step(render=False)
        if step % engine.DECIMATION == 0:
            try:
                world.render()
            except Exception:
                pass

    limit = PARGS.time_limit if PARGS.time_limit > 0 else float("inf")
    print("\n" + "=" * 64)
    print(f"[practice] ▶ 연습 시작!  시간 {('무제한' if limit == float('inf') else f'{limit:.0f}초')}"
          f"  /  종료: Ctrl+C")
    print(f"[practice]   재생 배율: {PARGS.speed:g}x"
          + ("  (대회 체감 — 실시간은 --speed 1.0)" if abs(PARGS.speed - 1.0) > 1e-9 else "  (실시간)")
          + f"  → 상태줄 RT×{PARGS.speed:.2f} 는 의도된 값")
    print(f"[practice]   전략문: {STRATEGY[:80]}{'...' if len(STRATEGY) > 80 else ''}")
    print("=" * 64 + "\n")

    start = time.time()
    step_count = 0
    sim_time = 0.0       # 시뮬 누적 시간 = 게임 시계 (아래 페이싱으로 벽시계와 동기)
    # 물리엔진의 실제 시뮬 시계 — step 당 dt 가정이 어긋나도 이 값이 진실
    try:
        sim_t0 = float(world.current_time)
    except Exception:
        sim_t0 = None
    last_status_t = 0.0
    history = []         # (t, event) — 종료 후 복기 리포트용
    last_fall_t = -10.0
    max_tilt = [0.0, 0.0]  # [최대 기울기 deg, 발생 시각] — 자세 진단
    try:
        while engine.sim_app.is_running():
            elapsed = sim_time
            if elapsed > limit:
                print(f"\n[practice] ⏱ 시간 종료 ({limit:.0f}s)")
                break
            if robot.cube_game.is_complete():
                print(f"\n[practice] 🎉 모든 큐브 수집 완료! ({elapsed:.1f}s)")
                break

            if step_count % engine.DECIMATION == 0:
                robot.policy_step()
            _do_render = (step_count % engine.DECIMATION == 0)
            if PARGS.gui:
                # GUI(로컬 창): world.step(render=True) 한 번으로 물리 1 step + 렌더 +
                #   마우스/뷰포트 입력 처리. ⚠️ sim_app.update() 는 Kit 가 물리를 또 step
                #   해 '이중 스텝'(Physics scenes stepping 에러)→로봇 즉시 붕괴/낙상되므로
                #   루프에서 절대 호출 금지. world.step 만 단일 step 보장.
                world.step(render=_do_render)
            else:
                world.step(render=False)   # headless: 물리만
                if _do_render:
                    try:
                        world.render()      # 스트리밍 렌더 (입력 불필요)
                    except Exception:
                        pass
            step_count += 1
            sim_time += engine.PHYSICS_DT
            if sim_t0 is not None:
                try:  # 권위값으로 보정 (PHYSICS_DT 누적은 fallback)
                    sim_time = float(world.current_time) - sim_t0
                except Exception:
                    pass

            # 게임 로직(수집·차량·이벤트)은 본선(main.py)과 동일하게 50Hz(DECIMATION)로.
            # — 이전엔 매 physics step(200Hz)이라 본선보다 4배 자주 돌았음(시간기반 로직이라
            #   속도 자체는 같지만, 본선과 호출 빈도를 맞춰 동작 일치 + 중복 호출 제거).
            if _do_render:
                events = robot._enrich_events(robot.game_step(elapsed))
                _print_events(events, elapsed)
                for ev in events:
                    if ev.get("type") != "position_snapshot":
                        history.append((elapsed, ev))
                    if ev.get("type") == "fall":
                        last_fall_t = elapsed

            # 자세 샘플 (0.5s 마다, 낙상 직후 2s 는 제외 — 리스폰 튐 방지)
            if step_count % 100 == 0 and elapsed - last_fall_t > 2.0:
                try:
                    q = robot.robot.get_world_pose()[1]
                    qx, qy = float(q[1]), float(q[2])
                    tilt = float(np.degrees(np.arccos(
                        np.clip(1.0 - 2.0 * (qx * qx + qy * qy), -1.0, 1.0))))
                    if tilt > max_tilt[0]:
                        max_tilt[0], max_tilt[1] = tilt, elapsed
                except Exception:
                    pass

            # ── 실시간 페이싱 — 본선(게임 PC)은 렌더 부하로 자연히 ~실시간이지만,
            # 빠른 GPU 헤드리스는 물리가 벽시계를 앞질러 로봇이 '빨리감기'로 보이고
            # 벽시계 기반 게임 로직(STUCK 10s, freeze 0.8s)도 본선과 어긋남.
            # → sim 시간을 벽시계에 잠가 본선과 동일 체감/조건 유지.
            ahead = sim_time / PARGS.speed - (time.time() - start)   # --speed 배율 반영 (0.5=슬로모)
            if ahead > 0.001:
                time.sleep(min(ahead, 0.1))
            elif ahead < -0.5:
                # LLM 호출 등 블로킹으로 크게 뒤처지면 — 폭주 따라잡기 대신 기준 재설정
                start = time.time() - sim_time / PARGS.speed

            if elapsed - last_status_t >= 5.0:
                last_status_t = elapsed
                xyz = robot._last_xyz or (0, 0, 0)
                vc = robot.velocity_cmd
                rt = sim_time / max(time.time() - start, 1e-6)  # 1.00 = 실시간
                print(f"[{elapsed:6.1f}s] 📊 {_score_line(robot)}  "
                      f"수집 {len(robot.cube_game.collected)}/{len(robot.cube_game.cubes)}  "
                      f"pos=({xyz[0]:.1f},{xyz[1]:.1f})  cmd=[{vc[0]:.2f},{vc[2]:.2f}]  "
                      f"RT×{rt:.2f}  phase={robot.current_phase or '-'}")
    except KeyboardInterrupt:
        print("\n[practice] 중단 (Ctrl+C)")

    elapsed = sim_time
    print("\n" + "=" * 64)
    print(f"[practice] 최종 {_score_line(robot)}")
    print(f"[practice] 수집 {len(robot.cube_game.collected)}/{len(robot.cube_game.cubes)}개"
          f" / 낙상 {robot.fall_count}회 / 충돌 {robot.collision_count}회")
    print("=" * 64)
    try:
        _print_debrief(robot, history, elapsed, max_tilt)
    except Exception as e:
        print(f"[practice] 복기 리포트 생성 실패(무시): {e}")

    try:
        engine.sim_app.close()
    except Exception:
        pass


if __name__ == "__main__":
    main()
