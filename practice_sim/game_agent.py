"""Gemini Flash 전략 에이전트 — sync 호출 + 별도 스레드.

Isaac Sim 메인 루프는 sync. LLM 호출(200~500ms)을 메인에서 하면 시뮬 멈춤.
→ 별도 스레드 + Queue.

호출:
    1. initial_plan_sync()         : 게임 시작 1회 (blocking OK)
    2. request_replan_async()      : 이벤트/정기. 즉시 리턴.
    3. poll_command()              : 매 step 호출. Queue 폴링.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import warnings
from collections import deque
from queue import Queue, Empty
from typing import Optional

# Gemini 3.x thinking 모드의 'thought_signature' 응답 부분 무시 — JSON .text 만 쓰는데
# 매 호출마다 경고 메시지 시끄러움. 별 의미 없는 정보 메시지.
warnings.filterwarnings(
    "ignore",
    message=".*non-text parts in the response.*",
)
# google_genai.types 의 logger 도 같은 메시지 발생 — 무력화.
logging.getLogger("google_genai.types").setLevel(logging.ERROR)

try:
    from google import genai
    from google.genai import types as genai_types
    HAS_GENAI = True
except Exception as _e:
    # ImportError (미설치) + TypeError (Python 버전 비호환 — extra_items 등) 모두 포함.
    # google-genai 가 새 Python 기능 요구해서 Isaac Sim Python 3.11 에서 실패하는 경우 있음.
    print(f"[game_agent] google-genai 비활성: {type(_e).__name__}: {_e}")
    HAS_GENAI = False


REPLAN_INTERVAL_S = 20.0          # 정기 heartbeat — 20초마다 (이벤트 기반이 주력)
LLM_HISTORY_SIZE  = 5             # 최근 N개 LLM 결정 누적 (prompt 에 컨텍스트로 주입)
EVENT_MIN_INTERVAL_S = 3.0        # 이벤트 트리거 rate-limit — 3초 이내 stuck 외 이벤트 skip
INFLIGHT_STALE_S = 30.0           # LLM 호출 hang 안전망 — 30초+ 지연 시 강제 reset
def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


DEFAULT_GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite")
# gemini-3.1-flash-lite: 경량 JSON 추출 + 분류 전용. thinking 기본 OFF.
# (3.5-flash 의 thinking 토큰 소진 문제 없음)
DEFAULT_GEMINI_THINKING_LEVEL = os.getenv("GEMINI_THINKING_LEVEL", "minimal")
DEFAULT_GEMINI_TIMEOUT_MS = _env_int("GEMINI_TIMEOUT_MS", 30000)  # 초기 호출 이미지(2MB+) 업로드 여유
# gemini-3.1-flash-lite: thinking 기본 OFF → 출력 토큰만 소비. 보수적으로 1k/512.
INITIAL_MAX_OUTPUT_TOKENS = _env_int("GEMINI_INITIAL_MAX_OUTPUT_TOKENS", 1024)
REPLAN_MAX_OUTPUT_TOKENS = _env_int("GEMINI_REPLAN_MAX_OUTPUT_TOKENS", 512)
LLM_DEBUG = os.getenv("GEMINI_DEBUG", "0") == "1"


def _segment_blocked_by_obstacle(p1: tuple, p2: tuple, obstacles: list) -> bool:
    """선분 (p1→p2) 가 어떤 obstacle 의 inflated circle 을 지나는지.

    kind="climb" (계단/램프) 는 통과 가능 (정책이 climb) — 차단 X.
    kind="danger" / "block" 만 차단.
    """
    import math
    if not obstacles:
        return False
    x1, y1 = float(p1[0]), float(p1[1])
    x2, y2 = float(p2[0]), float(p2[1])
    dx, dy = x2 - x1, y2 - y1
    seg_len_sq = dx * dx + dy * dy
    if seg_len_sq < 1e-6:
        return False
    for ob in obstacles:
        if getattr(ob, "kind", "block") == "climb":
            continue  # 계단/램프는 climb 가능
        cx, cy = float(ob.pos_xy[0]), float(ob.pos_xy[1])
        t = ((cx - x1) * dx + (cy - y1) * dy) / seg_len_sq
        t = max(0.0, min(1.0, t))
        nx, ny = x1 + t * dx, y1 + t * dy
        d = math.sqrt((cx - nx) ** 2 + (cy - ny) ** 2)
        if d < ob.radius:
            return True
    return False


class GameAgent:
    def __init__(
        self,
        team_name: str,
        strategy: str,
        cubes: list,
        spawn_pos: tuple,
        api_key: str = "",
        model: str = DEFAULT_GEMINI_MODEL,
        thinking_level: str = DEFAULT_GEMINI_THINKING_LEVEL,
        timeout_ms: int = DEFAULT_GEMINI_TIMEOUT_MS,
        obstacles: Optional[list] = None,
        car_route: Optional[list] = None,
        climb_entries: Optional[dict] = None,
        maze_region: Optional[tuple] = None,       # Plane_maze 영역 (minx,maxx,miny,maxy) — 박스미로 구분
        map_image_bytes: Optional[list] = None,   # list[bytes] — 여러 각도 이미지
        robot_type: str = "humanoid",
        obs_mode: str = "flat",
        side: str = "blue",
    ):
        self.team_name = team_name
        self.side = side
        # 로그 prefix — 본선은 블루/레드 팀, 연습(단일 로봇)은 side 에 H1/Go2 가 들어옴.
        self._log_tag = {"blue": "블루팀", "red": "레드팀"}.get(side, side)
        # 학생 변형 표현 → 표준 용어 정규화 (LLM/내부 키워드 검색 모두 일관)
        self.strategy = self.normalize_strategy(strategy[:300])
        self.cubes = cubes
        self.obstacles = obstacles or []
        self.car_route = car_route or []
        self.climb_entries = climb_entries or {}   # {climb_name: (mx, my)} — LLM 경로 계획용
        self.maze_region = maze_region             # (minx,maxx,miny,maxy) or None — 박스미로 영역
        self.map_image_bytes = map_image_bytes     # initial 호출에 멀티모달 이미지로 전달
        self.robot_type = robot_type
        self.obs_mode = obs_mode       # "flat" (평지만) / "rough" (climb 가능)
        self.spawn_pos = spawn_pos
        self.model = model
        self.thinking_level = thinking_level
        self.timeout_ms = timeout_ms
        
        self.priority_order: list[int] = []
        self.current_target_id: Optional[int] = None
        self.current_waypoint: Optional[tuple] = None
        self.last_replan_time: float = 0.0
        self.last_reasoning: str = ""
        # Match 가 매 step set — climb phase 중이면 target 변경 차단
        # (ramp 올라가다 LLM 이 abandon 해서 내려오는 사고 방지).
        self.lock_target_change: bool = False
        # 최근 LLM 결정 N개 누적 → 다음 replan prompt 에 컨텍스트로 주입.
        self.llm_history: deque = deque(maxlen=LLM_HISTORY_SIZE)
        self._match_start_t: float = time.time()

        self.result_queue: Queue = Queue()
        self.replan_inflight: bool = False
        
        self.client = None
        self._llm_disabled = False   # 429(크레딧/쿼터 소진) 감지 시 이번 매치 동안 LLM off
        resolved_api_key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY", "")
        if HAS_GENAI and resolved_api_key:
            try:
                self.client = genai.Client(
                    api_key=resolved_api_key,
                    http_options=genai_types.HttpOptions(timeout=self.timeout_ms),
                )
            except TypeError:
                self.client = genai.Client(api_key=resolved_api_key)
            except Exception as e:
                print(f"[{self._log_tag}] Gemini client 초기화 실패: {e}")

    def _build_generate_config(self, max_output_tokens: int):
        # gemini-3.1-flash-lite: JSON 추출 전용 모델. system_instruction 간단히.
        kwargs = {
            "response_mime_type": "application/json",
            "max_output_tokens": max_output_tokens,
            "system_instruction": "Output only the JSON object. No preamble.",
        }
        try:
            if self.model.startswith("gemini-3"):
                kwargs["thinking_config"] = genai_types.ThinkingConfig(
                    thinking_level=self.thinking_level
                )
            elif self.model.startswith("gemini-2.5"):
                kwargs["temperature"] = 0.0
                kwargs["thinking_config"] = genai_types.ThinkingConfig(thinking_budget=0)
            else:
                kwargs["temperature"] = 0.0
        except Exception:
            pass
        return genai_types.GenerateContentConfig(**kwargs)

    def _generate_json(self, prompt: str, max_output_tokens: int,
                       image_bytes: Optional[list] = None) -> dict:
        """image_bytes: list[bytes] — 멀티 이미지 (예: top-view + side-view + marker-view).
        하위 호환: 단일 bytes 도 받아서 list 로 감싸 처리.
        """
        call_t = time.time()
        kind = "initial" if max_output_tokens >= INITIAL_MAX_OUTPUT_TOKENS else "replan"
        # 하위 호환
        if isinstance(image_bytes, (bytes, bytearray)):
            image_bytes = [image_bytes]
        img_tag = ""
        if image_bytes:
            total_b = sum(len(b) for b in image_bytes)
            img_tag = f" +imgs{len(image_bytes)}({total_b}B)"

        # 항상 짧은 요청 로그 (어느 팀이 어떤 호출 하는지)
        print(f"[LLM/{self._log_tag}] ▶ {kind} ({self.model}, prompt={len(prompt)}자{img_tag}, max_tokens={max_output_tokens})")
        if LLM_DEBUG:
            print(f"[LLM/{self._log_tag}]   prompt head:\n{prompt[:600]}")
            if len(prompt) > 600:
                print(f"[LLM/{self._log_tag}]   ... (생략 {len(prompt)-600}자)")

        # 멀티모달 — 이미지 여러 개 + text part
        if image_bytes:
            contents = [
                genai_types.Part.from_bytes(data=b, mime_type='image/png')
                for b in image_bytes
            ]
            contents.append(prompt)
        else:
            contents = prompt
        resp = self.client.models.generate_content(
            model=self.model,
            contents=contents,
            config=self._build_generate_config(max_output_tokens),
        )
        text = (resp.text or "").strip()
        elapsed = time.time() - call_t

        # Token usage 로깅 — thinking 토큰이 출력을 잠식하는지 확인용
        try:
            um = resp.usage_metadata
            if um:
                pt = getattr(um, "prompt_token_count", 0) or 0
                ot = getattr(um, "candidates_token_count", 0) or 0
                tt = getattr(um, "thoughts_token_count", 0) or 0
                fr = ""
                try:
                    cands = getattr(resp, "candidates", []) or []
                    if cands:
                        fr = f" finish={getattr(cands[0], 'finish_reason', '?')}"
                except Exception:
                    pass
                if tt > 0 or LLM_DEBUG:
                    print(f"[LLM/{self._log_tag}]   tokens prompt={pt} thoughts={tt} output={ot} max={max_output_tokens}{fr}")
        except Exception:
            pass

        if LLM_DEBUG:
            print(f"[LLM/{self._log_tag}] ◀ 응답 (verbose, {elapsed:.2f}s, {len(text)}자):\n{text[:600]}")
            if len(text) > 600:
                print(f"[LLM/{self._log_tag}]   ... (생략 {len(text)-600}자)")
            print(f"[LLM/{self._log_tag}] ─────────────────────────")

        if text.startswith("```"):
            text = text.removeprefix("```json").removeprefix("```").strip()
            text = text.removesuffix("```").strip()
        # Gemini 가 'Here is the JSON...' prefix 붙이는 경우 — '{' 위치부터 추출
        if not text.startswith("{") and "{" in text:
            i = text.find("{")
            text = text[i:]
        # 잘린 JSON (응답 토큰 초과) 복구 시도 — 미완성 array/object 닫기.
        # 예: '{"a": [1, 2, 3' → '{"a": [1, 2, 3]}'
        def _repair_truncated_json(s: str) -> str:
            if not s or not s.startswith("{"):
                return s
            # 마지막 ',' 뒤에 valid value 없으면 ',' 제거
            s = s.rstrip().rstrip(",")
            # 미닫힌 string ('"...' 가 끝났는지) — 마지막 따옴표가 홀수면 추가
            if (s.count('"') - s.count('\\"')) % 2 == 1:
                s += '"'
            # bracket 짝 맞추기
            depth_curly = s.count("{") - s.count("}")
            depth_square = s.count("[") - s.count("]")
            s += "]" * max(0, depth_square)
            s += "}" * max(0, depth_curly)
            return s
        try:
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError:
                # 1차 실패 → 복구 후 재시도
                repaired = _repair_truncated_json(text)
                if repaired == text:
                    raise
                parsed = json.loads(repaired)
                print(f"[LLM/{self._log_tag}] ⚠ truncated JSON 복구 ({len(text)}자→{len(repaired)}자)")
            # 항상 짧은 응답 로그 — target / waypoint / reasoning
            if isinstance(parsed, dict):
                target = parsed.get("first_target_id", parsed.get("next_target_id"))
                wp = parsed.get("first_waypoint", parsed.get("waypoint"))
                reasoning = parsed.get("reasoning", "")
                abandon = parsed.get("abandon_current")
                tag_abandon = " abandon=Y" if abandon else ""
                wp_str = f"[{wp[0]:.1f},{wp[1]:.1f}]" if (isinstance(wp, (list, tuple)) and len(wp) >= 2) else "-"
                print(f"[LLM/{self._log_tag}] ◀ {elapsed:.2f}s target={target} wp={wp_str}{tag_abandon} reason={reasoning[:120]}")
                # history 누적 — 다음 호출의 prompt 컨텍스트로
                self.llm_history.append({
                    "t_rel": time.time() - self._match_start_t,
                    "target": target,
                    "wp": list(wp) if (isinstance(wp, (list, tuple)) and len(wp) >= 2) else None,
                    "abandon": bool(abandon),
                    "reasoning": reasoning[:140],
                })
            else:
                print(f"[LLM/{self._log_tag}] ◀ {elapsed:.2f}s (non-dict response)")
            return parsed
        except json.JSONDecodeError as e:
            # 진단용 — 전체 raw 출력 (잘림 vs prefix vs 다른 문제 구분)
            print(f"[LLM/{self._log_tag}] ◀ {elapsed:.2f}s ✗ JSON 파싱 실패 ({e})")
            print(f"[LLM/{self._log_tag}]   raw ({len(text)}자): {text[:500]}")
            if len(text) > 500:
                print(f"[LLM/{self._log_tag}]   ... (생략 {len(text)-500}자)")
            raise
    
    def _is_quota_error(self, e) -> bool:
        """429 / 크레딧·쿼터 소진 에러인지."""
        s = str(e).lower()
        return ("429" in s or "resource_exhausted" in s or "depleted" in s
                or "quota" in s)

    def _maybe_disable_llm_on_quota(self, e) -> bool:
        """429(크레딧 소진)면 이번 매치 LLM off + 1회만 경고. 반환=쿼터에러 여부.
        (이후 호출은 API 안 때리고 바로 규칙 기반 → 매치 내내 429 도배 방지.)"""
        if not self._is_quota_error(e):
            return False
        if not self._llm_disabled:
            self._llm_disabled = True
            print(f"[{self._log_tag}] ⚠️ Gemini 크레딧/쿼터 소진(429) — 이번 매치 LLM 전략 OFF, "
                  f"규칙 기반으로 진행. (AI Studio 충전 후 다음 매치부터 자동 복구)")
        return True

    def initial_plan_sync(self) -> dict:
        if self.client is None or self._llm_disabled:
            return self._fallback_initial()

        prompt = self._build_initial_prompt()
        # 초기 호출은 이미지 첨부로 무거움 (2MB+) — timeout / 504 흔함. 최대 2회 재시도.
        last_err = None
        for attempt in (1, 2):
            try:
                plan = self._generate_json(
                    prompt,
                    max_output_tokens=INITIAL_MAX_OUTPUT_TOKENS,
                    image_bytes=self.map_image_bytes,
                )
                self._apply_initial_plan(plan)
                return plan
            except Exception as e:
                last_err = e
                # 429(크레딧 소진)면 재시도·텍스트폴백 다 무의미 → 즉시 규칙 기반
                if self._maybe_disable_llm_on_quota(e):
                    return self._fallback_initial()
                print(f"[{self._log_tag}] 초기 LLM 시도 {attempt} 실패: {e}")
        # 2회 다 실패 → 이미지 없이 텍스트만으로 한 번 더 시도 (가벼움)
        try:
            print(f"[{self._log_tag}] 텍스트-only 로 fallback 시도")
            plan = self._generate_json(
                prompt,
                max_output_tokens=INITIAL_MAX_OUTPUT_TOKENS,
                image_bytes=None,
            )
            self._apply_initial_plan(plan)
            return plan
        except Exception as e:
            self._maybe_disable_llm_on_quota(e)
            print(f"[{self._log_tag}] 초기 LLM 최종 실패 ({e}). 규칙 기반 fallback.")
            return self._fallback_initial()
    
    def _apply_initial_plan(self, plan: dict):
        self.priority_order = plan.get("priority_order", [c.id for c in self.cubes])
        self.current_target_id = plan.get("first_target_id")
        if "first_waypoint" in plan and plan["first_waypoint"]:
            self.current_waypoint = tuple(plan["first_waypoint"])
        else:
            tgt = self._cube_by_id(self.current_target_id)
            if tgt:
                self.current_waypoint = tgt.pos_xy
        self.last_replan_time = time.time()
        self.last_reasoning = plan.get("reasoning", "")
    
    def _fallback_initial(self) -> dict:
        sx, sy = self.spawn_pos
        # 학생 전략 키워드 boost — LLM 실패 시에도 strategy 최대한 반영
        strat = self.strategy
        # strat 은 이미 normalize_strategy() 거친 상태 — 표준 용어만 체크.
        boost_hex       = "단상" in strat
        boost_container = "컨테이너" in strat
        boost_box_maze  = "박스미로" in strat
        boost_flat      = "평지" in strat   # 평지(GROUND + 단독 박스 '평지 취급') 우선 수집
        skip_box_long   = ("박스언덕" in strat and "금지" in strat) or ("box_long" in strat)

        def sort_key(c):
            cat = self._cube_category(c)
            blocked = _segment_blocked_by_obstacle((sx, sy), c.pos_xy, self.obstacles)
            d2 = (c.pos_xy[0] - sx) ** 2 + (c.pos_xy[1] - sy) ** 2
            # 카테고리별 페널티/보너스
            pen = 0.0
            if cat.startswith("ON-HEXAGON"):
                pen = -200.0 if boost_hex else 100.0
            elif cat.startswith("IN-CONTAINER"):
                pen = -200.0 if boost_container else 100.0
            elif cat.startswith("GROUND-단독박스"):
                # 단독 박스(평지 취급) — '평지' 전략일 때만 boost. GROUND 분기보다 먼저.
                pen = -200.0 if boost_flat else 50.0
            elif cat.startswith("GROUND"):
                pen = -200.0 if boost_flat else (-100.0 if boost_box_maze else 0.0)
            elif cat.startswith("MAZE"):
                pen = -50.0 if boost_box_maze else 50.0
            elif cat.startswith("BOXHILL"):
                pen = 9999.0 if skip_box_long else 300.0  # 박스언덕 금지 시 skip
            if blocked:
                pen += 500.0
            return d2 + pen
        ordered = sorted(self.cubes, key=sort_key)
        # skip_targets — 박스언덕 위 cube + 학생이 '박스언덕 금지' 명시 시
        skip_ids = []
        if skip_box_long:
            for c in self.cubes:
                if self._cube_category(c).startswith("BOXHILL"):
                    skip_ids.append(c.id)

        plan = {
            "interpretation": f"(fallback) 학생 전략 키워드 boost [hex={boost_hex} container={boost_container} box={boost_box_maze} flat={boost_flat} skip_long={skip_box_long}]",
            "priority_order": [c.id for c in ordered],
            "first_target_id": ordered[0].id if ordered else None,
            "first_waypoint": list(ordered[0].pos_xy) if ordered else None,
            "reasoning": f"LLM 미사용 — 학생 전략 한국어 키워드 기반 우선순위.",
            "skip_targets": skip_ids,
        }
        self._apply_initial_plan(plan)
        return plan
    
    def request_replan_async(self, robot_pos, game_state: dict, event: Optional[dict] = None):
        # Stale 안전망 — 이전 호출이 30초+ 안 끝났으면 강제 reset (SDK hang 등)
        if self.replan_inflight:
            if hasattr(self, "_replan_inflight_since") and self._replan_inflight_since:
                if time.time() - self._replan_inflight_since > INFLIGHT_STALE_S:
                    print(f"[{self._log_tag}] ⚠️ LLM 호출 {INFLIGHT_STALE_S:.0f}s+ stale — 강제 reset")
                    self.replan_inflight = False
        if self.replan_inflight:
            return
        # 이벤트 트리거 rate-limit — 3초 이내 skip. 단 stuck 은 긴급 우회.
        if event is not None and self.last_replan_time > 0:
            ev_type = event.get("type") if isinstance(event, dict) else None
            if ev_type != "stuck":
                since = time.time() - self.last_replan_time
                if since < EVENT_MIN_INTERVAL_S:
                    return
            else:
                print(f"[{self._log_tag}] STUCK 감지 → LLM 강제 재계획 (rate-limit 우회)")
        if self.client is None or self._llm_disabled:
            result = self._fallback_replan(robot_pos, game_state)
            self.result_queue.put(result)
            return

        self.replan_inflight = True
        self._replan_inflight_since = time.time()
        threading.Thread(
            target=self._replan_thread,
            args=(robot_pos, game_state, event),
            daemon=True,
        ).start()
    
    def _replan_thread(self, robot_pos, game_state, event):
        try:
            prompt = self._build_replan_prompt(robot_pos, game_state, event)
            plan = self._generate_json(prompt, max_output_tokens=REPLAN_MAX_OUTPUT_TOKENS)
            self.result_queue.put(plan)
        except Exception as e:
            if not self._maybe_disable_llm_on_quota(e):   # 429 면 1회만 경고 + 이후 매치 off
                print(f"[{self._log_tag}] 재계획 실패: {e}. fallback.")
            self.result_queue.put(self._fallback_replan(robot_pos, game_state))
        finally:
            self.replan_inflight = False
    
    def _fallback_replan(self, robot_pos, game_state) -> dict:
        """LLM 실패 시 — 현재 target 유지가 원칙. priority 무시 X.

        규칙:
          1. 현재 target_id 가 있고 미수집이면 → 그대로 유지 (그대로 따라가)
          2. 현재 target 없거나 이미 수집 → priority_order 의 다음 미수집 cube
          3. 둘 다 없으면 → 가장 가까운 미수집 cube (마지막 fallback)
        """
        collected_set = set(game_state.get("collected_ids", []))
        # 1) 현재 target 유지
        if self.current_target_id is not None and self.current_target_id not in collected_set:
            cube = self._cube_by_id(self.current_target_id)
            if cube is not None:
                return {
                    "next_target_id": self.current_target_id,
                    "waypoint": list(cube.pos_xy),
                    "reasoning": "(fallback) 현재 target 유지 — LLM 실패에도 priority 보존",
                }
        # 2) priority_order 의 다음 미수집
        for cube_id in self.priority_order:
            if cube_id in collected_set:
                continue
            cube = self._cube_by_id(cube_id)
            if cube is None:
                continue
            return {
                "next_target_id": cube_id,
                "waypoint": list(cube.pos_xy),
                "reasoning": "(fallback) priority_order 다음 cube",
            }
        # 3) 최후 fallback — 가까운 미수집
        rx, ry = float(robot_pos[0]), float(robot_pos[1])
        remaining = [c for c in self.cubes if c.id not in collected_set]
        if not remaining:
            return {}
        target = min(remaining, key=lambda c: (c.pos_xy[0]-rx)**2 + (c.pos_xy[1]-ry)**2)
        return {
            "next_target_id": target.id,
            "waypoint": list(target.pos_xy),
            "reasoning": "(fallback) priority/current 둘 다 없음 — nearest",
        }
    
    def advance_to_next_priority(self, collected_ids) -> bool:
        """큐브 수집 직후 호출 — priority_order 의 다음 미수집 cube 로 즉시 waypoint 변경.

        LLM 호출 없이 즉시 (rate-limit 무관). LLM 의 재평가는 다음 정기 호출 (10초) 에 맡김.
        """
        collected_set = set(collected_ids) if collected_ids else set()
        # poll_command 의 stale LLM 응답 검증용 — 최근 collected snapshot 저장
        self._last_collected_set = collected_set
        # ★ 2026-06-01 (revert): "박스언덕 연속 수집 우선" 제거.
        #   cube_8 직후 cube_9 를 곧바로 노리면, robot 이 박스 face(rz<1.30, 못
        #   올라탄 상태)에서 cube_9 의 북쪽 marker(서쪽 바닥)로 가려다 박스에서
        #   서쪽으로 내려가며 추락 → 박스언덕 실패 급증. 그냥 priority_order 다음
        #   으로 진행 → cube_9 는 나중에 바닥에서 깨끗이 접근(기존 동작)이 더 안정적.
        for cube_id in self.priority_order:
            if cube_id in collected_set:
                continue
            cube = self._cube_by_id(cube_id)
            if cube is None:
                continue
            self.current_target_id = cube_id
            self.current_waypoint = cube.pos_xy
            print(f"[{self._log_tag}] cube 수집 → priority 다음 target id={cube_id} wp=({cube.pos_xy[0]:.1f},{cube.pos_xy[1]:.1f})")
            return True
        # priority_order 다 수집됨 또는 빈 경우 — fallback: 남은 cube 중 가장 가까운
        remaining = [c for c in self.cubes if c.id not in collected_set]
        if remaining:
            tgt = remaining[0]
            self.current_target_id = tgt.id
            self.current_waypoint = tgt.pos_xy
            print(f"[{self._log_tag}] cube 수집 → priority 소진, 남은 첫 cube id={tgt.id}")
            return True
        return False

    def poll_command(self) -> bool:
        try:
            plan = self.result_queue.get_nowait()
        except Empty:
            return False

        # ★ Stale LLM 응답 검증 — collected cube 를 target 으로 덮어쓰지 못하게.
        # LLM 응답이 13초+ 지연 도착하면 그 사이에 cube 수집됐을 수 있음.
        # 그 경우 응답의 target_id 가 이미 collected 면 무시하고 priority 다음으로 자동 진행.
        collected_set = getattr(self, "_last_collected_set", None) or set()
        proposed_target = plan.get("next_target_id")
        if proposed_target is not None and proposed_target in collected_set:
            print(f"[{self._log_tag}] ⚠️ LLM 응답 stale (target={proposed_target} 이미 수집) "
                  f"→ priority 다음 미수집 cube 로 자동 전환")
            advanced = False
            for cube_id in self.priority_order:
                if cube_id in collected_set:
                    continue
                cube = self._cube_by_id(cube_id)
                if cube is None:
                    continue
                self.current_target_id = cube_id
                self.current_waypoint = cube.pos_xy
                advanced = True
                break
            if not advanced:
                remaining = [c for c in self.cubes if c.id not in collected_set]
                if remaining:
                    self.current_target_id = remaining[0].id
                    self.current_waypoint = remaining[0].pos_xy
            if "reasoning" in plan:
                self.last_reasoning = f"(stale {proposed_target} 무시) {plan['reasoning']}"
            self.last_replan_time = time.time()
            return True

        # ★ climb phase 중에는 target 변경 차단 — ramp 도중 LLM 이 abandon 하면
        # 내려와버리는 사고 방지. 같은 target 의 waypoint update 는 허용.
        if (self.lock_target_change
                and proposed_target is not None
                and proposed_target != self.current_target_id):
            print(f"[{self._log_tag}] 🔒 climb 중 target 변경 차단 "
                  f"({self.current_target_id} → {proposed_target} 무시) "
                  f"— ramp/box 통과 우선")
            # waypoint/reasoning 도 새 target 용이므로 같이 무시. last_replan_time 만 갱신
            # → 다음 정기 replan 까지 LLM 호출 차단.
            self.last_replan_time = time.time()
            return True

        # ★ LLM hallucination 가드 — 현재 target 이 아직 미수집인데 다른 target
        # 으로 바꾸려 하면 abandon_current=True 가 아닌 한 거부.
        # 증상: LLM 이 "0, 1번 완료" 같은 환각으로 이미 추격 중인 cube_1 을
        # 버리고 cube_2 로 switch → 미로 도중 갑자기 다른 데로 감.
        proposed_abandon = bool(plan.get("abandon_current"))
        if (proposed_target is not None
                and self.current_target_id is not None
                and proposed_target != self.current_target_id
                and self.current_target_id not in collected_set
                and not proposed_abandon):
            print(f"[{self._log_tag}] 🚫 LLM hallucination 차단 "
                  f"(current={self.current_target_id} 미수집인데 → {proposed_target} 시도) "
                  f"— abandon_current=Y 없이는 변경 거부, 현재 target 유지")
            self.last_replan_time = time.time()
            return True

        if "next_target_id" in plan:
            self.current_target_id = plan["next_target_id"]
        if "waypoint" in plan and plan["waypoint"]:
            self.current_waypoint = tuple(plan["waypoint"])
        if "reasoning" in plan:
            self.last_reasoning = plan["reasoning"]
        self.last_replan_time = time.time()
        return True
    
    def should_replan_periodic(self) -> bool:
        return (time.time() - self.last_replan_time) > REPLAN_INTERVAL_S

    def should_replan_on_arrival(self, robot_xy) -> bool:
        """Robot 이 current_waypoint 0.6m 이내 도달했는지 판정.
        True 반환은 waypoint 당 1회만 — waypoint 가 바뀌면 재무장.

        LLM 호출 timing 결정은 Layer 1 (agent) 의 책임 — main.py 는 단순 polling.
        """
        wp = self.current_waypoint
        if wp is None:
            return False
        # 새 waypoint 면 도달 trigger 재무장
        if getattr(self, "_arrival_wp", None) != wp:
            self._arrival_wp = wp
            self._arrival_armed = True
        if not self._arrival_armed:
            return False
        dwp = ((wp[0] - float(robot_xy[0])) ** 2 + (wp[1] - float(robot_xy[1])) ** 2) ** 0.5
        if dwp < 0.6:
            self._arrival_armed = False
            return True
        return False

    def _cube_by_id(self, cube_id: Optional[int]):
        if cube_id is None:
            return None
        for c in self.cubes:
            if c.id == cube_id:
                return c
        return None

    # 표준 7개 + 학생들이 흔히 쓸만한 변형 모음 (공백 있는 표현 포함)
    OBSTACLE_ALIASES = {
        "단상":     ["단상", "헥사곤", "육각", "6각", "육각판", "중앙판", "가운데판", "중앙대"],
        "경사로":   ["경사로", "램프", "ramp", "비탈", "오르막"],
        "컨테이너": ["컨테이너", "container", "큰상자", "큰 상자", "상자집"],
        "계단":     ["계단", "stairs", "층계"],
        "박스언덕": ["박스언덕", "박스 언덕", "둔덕", "박스산", "박스 산",
                    "박스탑", "박스 탑", "박스봉", "박스 더미"],
        "박스미로": ["박스미로", "박스 미로", "미로", "박스지대", "박스 지대",
                    "박스들", "작은박스", "작은 박스"],
        "자동차":   ["자동차", "차량", "car"],
        "평지":     ["평지", "바닥", "땅바닥", "평평", "flat", "ground", "들판", "빈터"],
    }

    def normalize_strategy(self, text: str) -> str:
        """학생 전략 텍스트 안의 변형 표현을 표준 용어로 일괄 치환.
        예: '둔덕 금지하고 헥사곤 먼저' → '박스언덕 금지하고 단상 먼저'.

        센티넬 방식 — 변형 → \\x00N\\x00 → 표준. 이미 치환된 표준 안의
        부분문자열 (예: '박스미로' 안의 '미로') 재치환 방지.
        """
        out = text
        sentinels: dict = {}
        for i, (canon, variants) in enumerate(self.OBSTACLE_ALIASES.items()):
            sent = f"\x00{i}\x00"
            sentinels[sent] = canon
            # 같은 그룹 내 longest-match 우선 — '박스 언덕' 이 '둔덕' 보다 먼저
            for v in sorted(variants, key=lambda x: -len(x)):
                out = out.replace(v, sent)
        for sent, canon in sentinels.items():
            out = out.replace(sent, canon)
        return out

    def _kr_alias(self, name: str) -> str:
        """오브젝트 영문 이름 → 한국어 별칭 (LLM prompt 노출용).
        표준 용어: 단상/경사로/컨테이너/계단/박스언덕/박스미로/자동차.
        학생 변형 표현은 normalize_strategy() 가 표준으로 치환.
        """
        if name.startswith("hexagon"):    return "단상 (가운데 6각 플랫폼) ← 경사로로 climb"
        if name.startswith("container"):  return "컨테이너 (좌상단 큰 상자형) ← 계단으로 climb"
        if name.startswith("ramp"):       return "경사로 — 단상 진입용"
        if name.startswith("stairs"):     return "계단 — 컨테이너 진입용"
        if name.startswith("box_long"):   return "박스언덕 (우상단 0.45m 박스 적층, marker 경유)"
        if name.startswith("box_small"):  return "박스미로 (작은 박스 우회 지대)"
        if name.startswith("car"):        return "자동차 (차량, 1.3m 충돌)"
        return ""

    def _cube_category(self, cube) -> str:
        """cube 분류 — LLM 의 climb 판정 헬프.
        ON-HEXAGON / IN-CONTAINER  : 진짜 climb 필요
        MAZE (박스미로)            : 지상 우회 수집 (climb 안 씀)
        BOXHILL (박스언덕)         : marker 경유 등반
        ⚠️ MAZE 와 BOXHILL 은 완전히 다른 지형 — 라벨 접두사를 공유하지 않게
           분리해 둠 (LLM 이 "박스" 이름만 보고 같은 카테고리로 묶는 혼동 방지).
        GROUND                     : 평지
        """
        px, py, z = cube.pos_xy[0], cube.pos_xy[1], cube.z
        # 단상/컨테이너 obstacle 찾고 거리 비교
        nearest_platform = None
        nearest_d = float("inf")
        for ob in self.obstacles:
            if ob.kind != "platform":
                continue
            d = ((ob.pos_xy[0] - px) ** 2 + (ob.pos_xy[1] - py) ** 2) ** 0.5
            if d < nearest_d:
                nearest_d = d
                nearest_platform = ob
        # platform 의 반경 + 0.5 안에 있으면 platform 위 cube
        if z >= 0.5 and nearest_platform is not None and nearest_d < nearest_platform.radius + 0.5:
            if nearest_platform.name.startswith("hexagon"):
                return "ON-HEXAGON (ramp 경유)"
            elif nearest_platform.name.startswith("container"):
                return "IN-CONTAINER (stairs 경유)"
        # ★ Plane_maze 영역 기반 박스미로 vs 평지 — 맵에 Plane_maze 있으면 우선.
        #   영역 안 = 박스미로(미로 탐색 대상, *높이 무관*), 밖 = 평지. z 휴리스틱보다 정확.
        #   ⚠️ 영역 안은 z>=0.7 라도 미로 큐브 — 북쪽 미로의 높은 큐브가 '박스언덕'으로
        #   오분류돼 멀리 떨어진 boxlong 마커로 라우팅→헛등반·정체하던 것 방지 (2026-06-18 원칙).
        if self.maze_region is not None:
            mnx, mxx, mny, mxy = self.maze_region
            if mnx <= px <= mxx and mny <= py <= mxy:
                return "MAZE (박스미로 안 — 지상 우회로 수집, 등반 불필요)"
            if z < 0.7:
                return "GROUND-평지 (직접)"
        if z < 0.4:
            return "GROUND-평지 (직접)"
        # 박스 위 cube — 미로 vs 단독박스 구분: 주변 box_small 개수
        # 미로 = box_small 클러스터 (2개+ near). 단독 = 평지에 박스 1개.
        if z >= 0.4 and z < 0.7:
            nearby_box_small = sum(
                1 for ob in self.obstacles
                if ob.name.startswith("box_small")
                and ((ob.pos_xy[0]-px)**2 + (ob.pos_xy[1]-py)**2) ** 0.5 < 3.0
            )
            if nearby_box_small >= 2:
                return "MAZE (박스미로 안 — 지상 우회로 수집, 등반 불필요)"
            else:
                return "GROUND-단독박스 (평지에 박스 1개, 평지 취급)"
        if z >= 0.7:
            # ★ 박스언덕은 boxlong 마커 근처(≤6m)일 때만 — planner categorize_cube 와 동일 기준.
            #   멀면 (미로/지상의) 떠 있는 높은 큐브라 박스언덕 아님 → 미로/지상 nav 로 XY 수집.
            #   (Plane_maze 없는 맵에서 북쪽 미로의 높은 큐브가 남쪽 boxlong 마커로
            #    오라우팅되던 것 방지 — maze_region 미검출 시 z 휴리스틱 보강, 2026-06-18 원칙.)
            boxlong = [mk for nm, mk in self.climb_entries.items() if nm.startswith("boxlong")]
            near_boxlong = bool(boxlong) and min(
                ((mk[0] - px) ** 2 + (mk[1] - py) ** 2) ** 0.5 for mk in boxlong) < 6.0
            if near_boxlong:
                # robot 별 능력 차이 — humanoid+rough 면 박스언덕 marker 경유 climb 가능
                if self.robot_type == "humanoid" and self.obs_mode == "rough":
                    return "BOXHILL (박스언덕 — marker 경유 등반 필요)"
                return "BOXHILL (박스언덕 — 도달 어려움)"
            return "MAZE (박스미로 안 — 지상 우회로 수집, 등반 불필요)"
        return "BORDER (직접 시도)"

    def _climb_path_info(self, climbs_list) -> str:
        """climb 별 marker (지상 진입점) + top (플랫폼 진입점) 텍스트.
        top = climb_center + (climb_center - marker). LLM 경로 계획에 노출.
        """
        lines = []
        for ob in climbs_list:
            mk = self.climb_entries.get(ob.name)
            if mk is None:
                lines.append(f"  {ob.name}: marker 없음 (직접 climb 어려움)")
            else:
                mx, my = mk
                tx = ob.pos_xy[0] + (ob.pos_xy[0] - mx)
                ty = ob.pos_xy[1] + (ob.pos_xy[1] - my)
                lines.append(
                    f"  {ob.name}: marker=({mx:6.2f},{my:6.2f}) → top=({tx:6.2f},{ty:6.2f})"
                )
        return "\n".join(lines) or "  (없음)"

    def _build_initial_prompt(self) -> str:
        cube_list = "\n".join([
            f"  id={c.id:2d}: pos=({c.pos_xy[0]:6.2f}, {c.pos_xy[1]:6.2f}), z={c.z:.2f}  [{self._cube_category(c)}]"
            for c in self.cubes
        ])

        # 카테고리별 cube ID 요약 — LLM 환각 (예: "container cube = id=7") 방지
        by_cat = {}
        for c in self.cubes:
            cat_simple = (
                "IN-CONTAINER" if "IN-CONTAINER" in self._cube_category(c) else
                "ON-HEXAGON" if "ON-HEXAGON" in self._cube_category(c) else
                "BOXHILL" if "BOXHILL" in self._cube_category(c) else
                "MAZE" if "MAZE" in self._cube_category(c) else
                "GROUND"
            )
            by_cat.setdefault(cat_simple, []).append(c.id)
        cat_summary = "\n".join([
            f"  - {k:<15s}: {v}" for k, v in sorted(by_cat.items())
        ])

        # kind 별 분리
        danger   = [ob for ob in self.obstacles if ob.kind == "danger"]
        climb    = [ob for ob in self.obstacles if ob.kind == "climb"]
        platform = [ob for ob in self.obstacles if ob.kind == "platform"]
        block    = [ob for ob in self.obstacles if ob.kind == "block"]
        def _fmt(lst):
            return "\n".join([
                f"  {ob.name} = {self._kr_alias(ob.name)}: pos=({ob.pos_xy[0]:6.2f}, {ob.pos_xy[1]:6.2f}), r={ob.radius:.2f}"
                for ob in lst
            ]) or "  (없음)"
        # 로봇 유형 + 학습 단계별 능력 차이
        if self.robot_type == "quadruped":
            robot_desc = ("사족 보행 (Go2). 계단/경사로 climb 가능, 박스 미로 통과 유리. "
                          "⚠️ 박스언덕 (0.45m) 등반 불가 — cube_9, cube_10 같은 박스언덕 위 큐브 skip.")
        elif self.obs_mode == "rough":
            robot_desc = ("H1 휴머노이드 (Rough 학습, height_scan 사용). "
                          "stairs/ramp climb 가능 + 박스언덕 0.45m marker 경유 등반/하강 가능 (휴머노이드 전용). "
                          "⚠️ box_small 위 큐브는 학습 안 됨 — 도달 불가, skip. "
                          "박스 미로는 통로로만 통과.")
        else:
            robot_desc = ("H1 휴머노이드 (Flat 학습, 평지만). "
                          "⚠️ 계단/경사로/박스언덕/박스 위 climb 모두 불가 — z>=0.5 큐브 전부 skip.")

        img_count = len(self.map_image_bytes) if self.map_image_bytes else 0
        img_note = (f"\n[맵 이미지 {img_count}장 첨부됨] 여러 각도 — 큐브(노란 발광체) / "
                    "단상(중앙 6각 플랫폼) / 컨테이너(우상단, stairs 양옆) / 박스 미로(작은 박스들) / "
                    "차량(주황 트럭) 위치를 시각적으로 파악하고 텍스트 좌표와 대조해 전략 수립.\n"
                    if self.map_image_bytes else "")
        return f"""너는 {robot_desc} 의 전략 해석기이다.
{img_note}
역할 (간단):
  너의 일 = 학생 전략 텍스트 → priority_order (cube ID 순서) + skip_targets
  미들웨어 = 모든 경로 계산 (marker / top / cube 자동 진행)
  → 너는 waypoint 정확한 좌표 신경 X. 누구 먼저 잡을지만 결정.

⚠️ 학생 전략 (평가 기준):
\"\"\"
{self.strategy}
\"\"\"

규칙:
- priority_order = 학생 전략 그대로 cube ID 나열 (10개).
- skip_targets = 학생이 명시적으로 포기한 항목만 (예: '박스언덕 금지'). {"BOXHILL 자동 skip 금지 — 휴머노이드 rough 는 박스언덕 marker 경유 climb 가능." if self.robot_type == "humanoid" and self.obs_mode == "rough" else "도달 어려운 cube (사족 보행은 climb 불가)."}
- first_target_id = priority_order[0].
- first_waypoint = cube 좌표 (미들웨어가 자동 계산하지만 형식상 채우기 — 큐브 위치 그대로).

게임 룰:
- 큐브 10개 중 최대한 많이 수집 (180초)
- 30cm 이내 도달 = 수집
- 점수: 수집 +100, 차량 충돌 -30, 넘어짐 -50

⚠️ 오브젝트 정확히 구분:
  - hexagon: 정육각형 플랫폼 (z=0.5 위). 양쪽에 ramp_01, ramp_02 붙어 있음.
  - container: 큰 컨테이너 (z=1m 정도, 양옆 stairs_01, stairs_02 가 붙어 있음).
  - box_long: 0.6m 박스언덕 (적층 박스). {"★ marker_boxlong_01, marker_boxlong_02 2개 경유로 climb 가능 (휴머노이드 rough). 학생이 명시하면 적극 시도." if self.robot_type == "humanoid" and self.obs_mode == "rough" else "climb 불가 — skip."}
  - box_small: 0.4m 박스 (미로). 옆 통로로 우회.
  ⚠️ container 와 box_long 혼동 X — container 옆엔 반드시 stairs 가 있음.

⚠️ 카테고리 용어 1:1 매칭 (절대 섞지 마라):
  - 학생의 "단상"·"헥사곤" = hexagon(ON-HEXAGON) 큐브만.  컨테이너 아님.
  - 학생의 "컨테이너" = container(IN-CONTAINER) 큐브만.  단상 아님.
  - "박스언덕"=box_long(BOXHILL), "박스미로"=box_small(MAZE), "평지"=지상(GROUND) 큐브.
  - ⚠️ BOXHILL(박스언덕)과 MAZE(박스미로)는 **서로 다른 지형**이다. 학생이 한쪽만
    지정했으면 다른 쪽에 그 우선순위를 적용하지 말 것.
  → 학생이 "단상"만 적고 "컨테이너"를 언급 안 했으면, 컨테이너 큐브를 가깝다는 이유로
     단상 순서에 끼워넣지 마라. 학생이 명시하지 않은 카테고리는 명시한 카테고리들보다
     항상 *뒤*에 배치한다. ("단상(컨테이너)" 처럼 둘을 묶어 부르는 것도 금지.)

장애물 종류별 규칙:
[DANGER 차량] 자동회피 없음 — 충돌 시 -30 + 리스폰. 학생 전략으로 직접 회피해야 함.
  - 차량 순환 경로 (아래 좌표) 보고 waypoint 우회 / 잠시 정지 / 후진 등 직접 결정.
  - 차량 1.3m 안 진입 시 직접 충돌 (−30) — waypoint 에서 1.5m 이상 떨어지도록 plan.
[CLIMB 계단/램프] {"휴머노이드만 직접 올라감. 정면 직각 진입 (marker → top)." if self.robot_type == "humanoid" else "사족 보행 climb 불가 — 우회만."}
[PLATFORM hexagon/container] 직접 위/안 진입 불가 — 반드시 인접 climb 경유. 충돌 감점 X.
[BLOCK 박스] 못 지나감. {"우회 통로 찾기." if self.robot_type == "humanoid" else "사족 보행은 박스 사이 통과 유리."} 충돌 감점 X.

로봇 시작: ({self.spawn_pos[0]:.2f}, {self.spawn_pos[1]:.2f})

⚠️ 카테고리별 cube ID (이게 절대 진실 — 다른 ID 추측 금지):
{cat_summary}

큐브 위치 (z>=0.5 는 platform/박스 위, climb 경유 필요):
{cube_list}

⚠️ 학생 전략에 "컨테이너" 같은 단어가 있어도 — 어느 cube 가 container 인지는 위 [카테고리별 cube ID] 만 신뢰.
직관·과거 매치·ID 숫자 추측 금지. cube_id 는 절대 카테고리와 별개.

[DANGER] 차량 (1.3m 충돌):
{_fmt(danger)}

차량 순환 경로 (1→2→…→N→1 반복 이동):
{chr(10).join([f"  {i+1}: ({p[0]:.2f}, {p[1]:.2f})" for i, p in enumerate(self.car_route)]) or "  (없음)"}

[CLIMB] 계단/램프 (직접 올라가기):
{_fmt(climb)}

[CLIMB 경로] marker=지상 진입점, top=플랫폼 진입점 (이 둘을 잇는 일직선 = ramp 축):
{self._climb_path_info(climb)}

[PLATFORM] 단상/컨테이너 (위/안에 큐브 가능, 인접 climb 경유):
{_fmt(platform)}

[BLOCK] 박스 (우회만):
{_fmt(block)}

⚠️ 경로 계획 (3단 분리 원칙 — LLM 이 경로 책임):
- 큐브 카테고리 ([대괄호] 표시) 기준 행동:
  · GROUND: 평지 직접 접근 (박스/차량 우회).
  · ON-HEXAGON: 가까운 ramp 경유 (marker → top → cube).
  · IN-CONTAINER: 가까운 stairs 경유 (marker → top → cube).
  · MAZE: 박스 옆까지 직접 접근 (climb 안 씀, 0.5m 이내면 수집).
  · BOXHILL: {"휴머노이드 rough — boxlong marker (low → high) 경유 climb 가능. 학생이 박스언덕 우선이라 명시했으면 도전 (priority_order 상단)." if self.robot_type == "humanoid" and self.obs_mode == "rough" else "도달 어려움 — 학생 전략이 명시 안 하면 skip_targets 에 넣기."}
- 내려올 때 (robot 플랫폼 위 + cube 지상): 가장자리 직진 금지 (낙하 -50).
  top → marker → cube 순서.
- climb 선택: 학생 전략이 특정 climb 명시 안 했으면 robot 에서 가장 가까운 marker 의 것.
- 마커는 작은 점 — 반드시 정확히 그 위로 갈 필요 X. 1.8m 이내 근접하면 다음 단계 (top) 로.
- 차량 1.3m 안 절대 침범 X. (자동회피 없음 — 학생 전략으로 우회 / 정지 / 후진 직접 명령)

JSON으로만 답해라:
{{
  "interpretation": "전략 해석",
  "priority_order": [10개 id 순서],
  "skip_targets": [도달 불가 id 들],
  "first_target_id": int,
  "first_waypoint": [x, y],
  "reasoning": "1문장"
}}"""

    def _build_replan_prompt(self, robot_pos, game_state, event) -> str:
        ev_str = json.dumps(event, ensure_ascii=False) if event else "정기 재계획 (10초)"
        remaining = game_state.get("remaining_targets", [])
        # remaining 은 game_state 의 dict 형식 — cube object 가 아니라 ID 로 다시 조회
        def _cat_for(t):
            c = self._cube_by_id(t["id"])
            return self._cube_category(c) if c is not None else "?"
        remaining_str = "\n".join([
            f"  id={t['id']:2d}: pos=({t['pos'][0]:6.2f}, {t['pos'][1]:6.2f}), z={t['z']:.2f}  [{_cat_for(t)}]"
            for t in remaining
        ]) or "  (없음)"

        # 카테고리별 cube ID 요약 — 환각 방지 (모든 cube 기준, remaining 만이 아님)
        by_cat = {}
        for c in self.cubes:
            cat_simple = (
                "IN-CONTAINER" if "IN-CONTAINER" in self._cube_category(c) else
                "ON-HEXAGON" if "ON-HEXAGON" in self._cube_category(c) else
                "BOXHILL" if "BOXHILL" in self._cube_category(c) else
                "MAZE" if "MAZE" in self._cube_category(c) else
                "GROUND"
            )
            by_cat.setdefault(cat_simple, []).append(c.id)
        cat_summary = "\n".join([
            f"  - {k:<15s}: {v}" for k, v in sorted(by_cat.items())
        ])

        rz = float(robot_pos[2]) if len(robot_pos) >= 3 else 0.0
        on_platform = rz >= 1.4
        height_str = f"플랫폼 위 (pelvis z={rz:.2f})" if on_platform else f"지상 (pelvis z={rz:.2f})"

        # 최근 LLM 결정 히스토리 — 같은 실수 반복 방지 + 의도 일관성.
        if self.llm_history:
            history_lines = []
            for h in self.llm_history:
                wp_s = f"({h['wp'][0]:.1f},{h['wp'][1]:.1f})" if h.get('wp') else "-"
                ab = " abandon=Y" if h.get('abandon') else ""
                history_lines.append(
                    f"  T+{h['t_rel']:.0f}s: target={h['target']} wp={wp_s}{ab} \"{h['reasoning']}\""
                )
            history_str = "\n".join(history_lines)
        else:
            history_str = "  (이번이 첫 replan)"
        return f"""H1 로봇 전략 해석. 다음 target cube 결정.

역할 (단순):
  너 = 학생 전략 → 다음 cube ID 선택 (priority 따라)
  미들웨어 = 경로 계산 (marker → top → cube 자동 진행)

[이전 LLM 결정 (최근 {len(self.llm_history)}개)] — 일관성 유지:
{history_str}

⚠️ 학생 전략:
\"\"\"
{self.strategy}
\"\"\"

🚨 우선순위 엄수 (가장 중요):
- next_target_id = **학생 전략의 priority_order 다음 미수집 cube**.
- "가까워서", "효율적이라서" 같은 이유로 priority 순서 바꾸지 마라.
- 학생 전략이 명시한 순서가 절대 우선. LLM 이 자의적 재정렬 금지.

규칙:
- waypoint = cube 좌표 그대로 (미들웨어가 단계별 raw_waypoint 자동 계산).
- abandon_current=true 는 다음 조건에서만:
  (a) robot 이 8초 이상 stuck 이고 같은 cube 시도 중
  (b) cube 가 물리적 도달 불가 (out of bounds, climb 마커 없음)
  (c) skip_targets 에 명시된 cube
  → 단순히 "다른 cube 가 가까워서" 는 abandon 사유 아님.

⚠️ skip_targets 후보:
  {"- 휴머노이드 rough — 박스언덕 위 cube 도 marker 경유 climb 가능. 학생이 '박스언덕 금지' 명시한 경우에만 skip." if self.robot_type == "humanoid" and self.obs_mode == "rough" else "- BOXHILL cube (z>=0.7, 플랫폼 멀음) — climb 불가 시 skip 권장"}
  - 박스언덕 위 cube (학생 전략에 '박스언덕 금지' 명시했을 때만 skip)
  ★ 학생이 박스언덕 적극 시도 작전이면 BOXHILL 큐브를 priority_order 상단에 배치.

⚠️ 카테고리별 cube ID (이게 절대 진실 — 추측 금지):
{cat_summary}

⚠️ 학생 전략에 "컨테이너"/"단상" 단어 있어도 — 어느 cube 가 어느 카테고리인지는 위 표만 신뢰.
이전 결정에서 "container cube (id=X)" 라고 쓴 게 있어도, 이번 새 맵에선 ID 가 다를 수 있음.
[대괄호] 카테고리만 보고 매칭. ID 숫자 추측 금지.

상태:
- 로봇: pos=({float(robot_pos[0]):.2f}, {float(robot_pos[1]):.2f}), {height_str}
- 수집: {game_state.get('collected_ids', [])}
- 남은 큐브:
{remaining_str}
- 현재 타겟: id={self.current_target_id}
- 이벤트: {ev_str}
- 시간: {game_state.get('elapsed', 0):.1f}s / 180s

⚠️ 만약 이벤트가 'stuck' 이면 robot 가 박스에 끼어 움직이지 못함:
  - 현재 target 큐브 abandon_current=true
  - 다른 priority 의 큐브 (장애물 line-of-sight clear 한) 로 변경
  - 또는 현재 위치에서 박스 외곽 우회하는 중간 waypoint 좌표 제공

JSON:
{{
  "next_target_id": int,
  "waypoint": [x, y],
  "reasoning": "1문장",
  "abandon_current": true/false
}}"""


if __name__ == "__main__":
    print("game_agent.py 단위 테스트 (fallback)")
    from cube_game import Cube
    cubes = [
        Cube(id=0, name="glow_cube_01", prim_path="/p/01", pos_xy=(5.0, 0.0), z=0.117),
        Cube(id=1, name="glow_cube_02", prim_path="/p/02", pos_xy=(0.0, 5.0), z=0.636),
        Cube(id=2, name="glow_cube_03", prim_path="/p/03", pos_xy=(2.0, 2.0), z=0.117),
    ]
    
    agent = GameAgent(
        team_name="Test", strategy="평지 우선", cubes=cubes, spawn_pos=(0, 0), api_key="",
    )
    plan = agent.initial_plan_sync()
    print(f"우선순위: {plan['priority_order']}")
    print(f"첫 타겟: {plan['first_target_id']}")
    
    agent.request_replan_async(
        robot_pos=(5.0, 0.0),
        game_state={
            "collected_ids": [0],
            "remaining_targets": [{"id": c.id, "pos": list(c.pos_xy), "z": c.z, "name": c.name} for c in cubes if c.id != 0],
            "elapsed": 15.0,
        },
        event={"type": "cube_collected", "cube_id": 0},
    )
    time.sleep(0.05)
    updated = agent.poll_command()
    print(f"폴링: updated={updated}, target={agent.current_target_id}")
    print("✅ fallback 통과")
