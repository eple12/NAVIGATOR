"""IsaacLab 의 공식 RSL-RL play.py 에 위임 + Humanoid task 등록.

══════════════════════════════════════════════════════════════════════
결과물 폴더: training/humanoid/exported/  (한 곳에 모두)
  ★ model_best.pt  : 예선 채점용 (train.py 가 만듦)
  ★ env.yaml       : 학습 환경 dump
  ★ policy.pt      : 본선 매치용 (play.py 가 export)
══════════════════════════════════════════════════════════════════════

구현 메모:
  IsaacLab play.py 는 sim_app.close() + os._exit() 로 process 강제 종료.
  같은 process 에서 runpy 로 실행하면 finally 블록 실행 안 됨 →
  _export_policy_to_exported() 가 작동 X.

  해결: subprocess 분리 (train.py 와 동일 패턴). 자식 process 가 죽어도
  메인 wrapper 는 살아서 export 후처리 가능.

자동 처리:
  실행 전:  exported/model_best.pt → logs/<latest>/ sync (IsaacLab 호환)
  실행 중:  IsaacLab 가 logs/<run>/exported/policy.pt 생성 (JIT export)
  실행 후:  logs/<run>/exported/policy.pt → exported/policy.pt 복사

사용:
  isaaclab.bat -p play.py --task Humanoid-Op-v0 --num_envs 4
  isaaclab.bat -p play.py --task Humanoid-v0    --num_envs 4   (학생용)
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import h1_task  # noqa: F401 — gym.register (가벼움: gymnasium + 문자열 등록만)

PROJECT_DIR   = Path(__file__).resolve().parent
EXPORT_DIR    = PROJECT_DIR / "exported"
LOGS_ROOT     = PROJECT_DIR / "logs" / "rsl_rl" / "humanoid"


def _find_isaaclab_play() -> str:
    """IsaacLab rsl_rl play.py 경로 — OS/설치위치 무관 자동 탐지 (train.py 와 동일 규칙)."""
    rel = Path("scripts") / "reinforcement_learning" / "rsl_rl" / "play.py"
    cands = []
    env = os.environ.get("ISAACLAB_PATH")
    if env:
        cands.append(Path(env) / rel)
    cands += [Path("/workspace/IsaacLab") / rel,
              Path.home() / "IsaacLab" / rel,
              Path(r"C:\IsaacLab") / rel]
    for up in Path(__file__).resolve().parents:
        cands.append(up / "IsaacLab" / rel)
    for c in cands:
        if c.is_file():
            return str(c)
    raise FileNotFoundError(
        "IsaacLab play.py 를 못 찾음. 환경변수: export ISAACLAB_PATH=/workspace/IsaacLab")


CHILD_FLAG = "--_run_isaaclab_child"


def _isaac_python_launcher() -> str | None:
    """Isaac Sim python.sh/python.bat — env 셋업 런처 (자식 segfault 방지). 없으면 None."""
    name = "python.bat" if os.name == "nt" else "python.sh"
    cands = []
    try:
        cands.append(Path(sys.executable).resolve().parents[3] / name)
    except Exception:
        pass
    try:
        ilab = Path(_find_isaaclab_play()).resolve().parents[3]
        cands.append(ilab / "_isaac_sim" / name)
    except Exception:
        pass
    for c in cands:
        if c.is_file():
            return str(c)
    return None


def _runpy_isaaclab_play() -> None:
    """h1_task 등록 후 IsaacLab play.py 를 in-process runpy (자식에서 호출)."""
    import runpy
    isaaclab_play = _find_isaaclab_play()
    sys.path.insert(0, str(PROJECT_DIR))
    sys.path.insert(0, os.path.dirname(isaaclab_play))
    args = [a for a in sys.argv[1:] if a != CHILD_FLAG]
    sys.argv = [isaaclab_play, *args]
    runpy.run_path(isaaclab_play, run_name="__main__")


def _ensure_logs_has_model() -> None:
    """exported/model_best.pt 를 logs/<latest>/ 에 자동 sync — IsaacLab play.py 호환."""
    best_pt = EXPORT_DIR / "model_best.pt"
    if not best_pt.exists():
        legacy = PROJECT_DIR / "model_best.pt"
        if legacy.exists():
            best_pt = legacy
            print(f"[play] legacy 위치 사용: {legacy}")
        else:
            print(f"[play] [WARN] model_best.pt 없음 — 예선 학습 먼저 필요")
            print(f"       기대 위치: {EXPORT_DIR}/model_best.pt")
            return

    LOGS_ROOT.mkdir(parents=True, exist_ok=True)

    runs = [p for p in LOGS_ROOT.iterdir() if p.is_dir()]
    if runs:
        latest = max(runs, key=lambda p: p.stat().st_mtime)
    else:
        latest = LOGS_ROOT / "model_best"
        latest.mkdir(parents=True, exist_ok=True)
        print(f"[play] logs/<run>/ 없음 — 가짜 run 폴더 생성: {latest.name}")

    if list(latest.glob("model_*.pt")):
        return  # 이미 model 있음 (학습 직후)

    iter_num = 0
    meta_path = EXPORT_DIR / "meta.json"
    if not meta_path.exists():
        meta_path = PROJECT_DIR / "meta.json"
    if meta_path.exists():
        try:
            import json
            iter_num = int(json.loads(meta_path.read_text(encoding="utf-8")).get("best_iter", 0))
        except Exception:
            pass

    dest = latest / f"model_{iter_num}.pt"
    shutil.copy(best_pt, dest)
    print(f"[play] auto-sync: {best_pt.name} → logs/<run>/{dest.name} (IsaacLab 호환)")


def _export_policy_to_exported() -> None:
    """play.py 실행 후 — logs 안의 policy.pt/onnx 를 exported/ 로 복사 (본선용).

    logs 안 *어디든* policy.pt/onnx 찾아서 가장 최근 거 복사 (run 폴더명/위치 무관).
    IsaacLab 가 어느 run 폴더에 export 하든 무조건 잡힘.
    latest + timestamp 백업 둘 다 생성 (실수 덮어쓰기 방지).
    """
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)

    from datetime import datetime
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    # ★ 2026-06-02: policy.pt/onnx 를 logs/ + exported/(중첩 exported/exported 포함)
    #   양쪽에서 찾음. IsaacLab 이 체크포인트 옆 exported/ 로 내보내면 logs 밑이
    #   아닐 수 있어 기존엔(logs 만 검색) 복사 누락됐음. dest 파일 자신은 제외.
    search_roots = [r for r in (LOGS_ROOT, EXPORT_DIR) if r.exists()]
    if not search_roots:
        print(f"[play] [WARN] 검색할 폴더 없음: {LOGS_ROOT}, {EXPORT_DIR}")
        return

    found_any = False
    for filename in ("policy.pt", "policy.onnx"):
        dest = EXPORT_DIR / filename
        # logs/ + exported/ 안 *어디든* 해당 파일 찾기 (dest 자신 제외)
        candidates = []
        for root in search_roots:
            candidates += [c for c in root.rglob(filename)
                           if c.resolve() != dest.resolve()]
        if not candidates:
            print(f"[play] [WARN] {filename} 못 찾음 (logs/ + exported/ 검색)")
            continue
        # 가장 최근 mtime 선택
        cand = max(candidates, key=lambda p: p.stat().st_mtime)
        try:
            rel = cand.relative_to(LOGS_ROOT)
        except ValueError:
            rel = cand
        # latest (덮어씌어짐)
        dest = EXPORT_DIR / filename
        shutil.copy(cand, dest)
        # timestamp 백업 (보존)
        stem, suffix = cand.stem, cand.suffix
        dest_ts = EXPORT_DIR / f"{stem}_{ts}{suffix}"
        shutil.copy(cand, dest_ts)
        print("=" * 70)
        print(f"[play] ★ {filename} export 완료")
        print(f"       원본: logs/{rel}")
        print(f"       복사: {dest}")
        print(f"       백업: {dest_ts.name}")
        print("=" * 70)
        found_any = True

    if not found_any:
        print(f"[play] [WARN] logs 안에 policy.pt/onnx 둘 다 없음.")
        print(f"       IsaacLab play.py 가 정상 종료 안 했거나 export 안 됨.")
        print(f"       수동 확인: dir {LOGS_ROOT} /s | findstr policy")


def _export_video_to_exported() -> None:
    """logs 안 가장 최근 play 영상(.mp4)을 exported/ 로 복사. latest + timestamp 백업.

    --video 로 녹화한 경우에만 호출 (finally 에서 guard). policy.pt 와 동일 패턴:
    자식(IsaacLab play.py)이 logs/<run>/videos/play/ 에 mp4 저장 후 종료 →
    부모(이 wrapper)가 exported/ 직속으로 복사.
    """
    if not LOGS_ROOT.exists():
        print(f"[play] [WARN] logs 폴더 없음: {LOGS_ROOT}")
        return

    from datetime import datetime
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    vids = list(LOGS_ROOT.rglob("*.mp4"))
    if not vids:
        print("[play] [WARN] 영상(.mp4) 못 찾음 — --video 녹화가 끝까지 됐는지 확인")
        return

    cand = max(vids, key=lambda p: p.stat().st_mtime)
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    dest = EXPORT_DIR / "play_video.mp4"
    dest_ts = EXPORT_DIR / f"play_video_{ts}.mp4"
    shutil.copy(cand, dest)
    shutil.copy(cand, dest_ts)
    try:
        rel = cand.relative_to(LOGS_ROOT)
    except ValueError:
        rel = cand
    print("=" * 70)
    print("[play] ★ 영상 export 완료")
    print(f"       원본: logs/{rel}")
    print(f"       복사: {dest}")
    print(f"       백업: {dest_ts.name}")
    print("=" * 70)


def run_play() -> int:
    """부모: play 를 python.sh 자식으로 실행 → 자식이 강제종료해도 부모 생존 →
    __main__ 의 finally(policy.pt export 복사)가 실행됨. (train.py 와 동일 구조.)
    python.sh 없으면 in-process 폴백 (export 가 생략될 수 있음).
    """
    launcher = _isaac_python_launcher()
    if launcher:
        cmd = [launcher, str(Path(__file__).resolve()), CHILD_FLAG, *sys.argv[1:]]
        print(f"[play] play 자식 실행 (env 셋업 python.sh): {launcher}")
        print(f"[play]   args: {sys.argv[1:]}")
        print("-" * 70)
        return subprocess.run(cmd, cwd=str(PROJECT_DIR), env=os.environ.copy()).returncode

    print("[play] [WARN] python.sh 미발견 → in-process (policy.pt export 가 생략될 수 있음)")
    _runpy_isaaclab_play()
    return 0


if __name__ == "__main__":
    # ── 자식 모드: python.sh 가 띄운 실제 play 프로세스 ──
    if CHILD_FLAG in sys.argv:
        _runpy_isaaclab_play()
        os._exit(0)

    print("=" * 70)
    print("[play] ⚠️ exported/policy.pt 는 '시뮬 창을 닫은 뒤' 생성됩니다.")
    print("        (창이 떠 있는 동안엔 logs/<run>/exported/ 에만 있음 → 창 종료")
    print("         시 exported/ 직속으로 자동 복사. 창 안 닫으면 policy.pt 안 보임.)")
    print("=" * 70)
    # 1. 실행 전 — model_best.pt → logs 자동 sync
    _ensure_logs_has_model()

    # 2. IsaacLab play.py 실행 (subprocess 분리)
    exit_code = 1
    try:
        exit_code = run_play()
        print(f"\n[play] subprocess 종료 (exit={exit_code})")
    except KeyboardInterrupt:
        print("\n[play] ⚠️ Ctrl+C 받음 — 그래도 policy.pt 동기화 시도")
    except Exception as e:
        print(f"\n[play] ⚠️ subprocess 에러: {e} — 그래도 policy.pt 동기화 시도")
    finally:
        # 3. 어떤 상황에서도 — exported/policy.pt 자동 복사 (본선용).
        # Ctrl+C 든 에러든 IsaacLab 가 logs 에 export 했으면 root 로 옮김.
        print("[play] 동기화 시작 (finally)...")
        _export_policy_to_exported()
        if "--video" in sys.argv:
            _export_video_to_exported()

    # Isaac Sim 잔여 스레드 hang 방지 — export 후처리까지 끝낸 뒤 강제 종료
    os._exit(exit_code if isinstance(exit_code, int) else 0)
