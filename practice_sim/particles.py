"""큐브 수집 — 빛줄기 폭발 효과.

`UsdGeom.BasisCurves` (linear type) 사용 — 각 입자가 *2-vertex 선분* 이라
빛줄기/광선 형태로 렌더된다 (Points 의 동그란 점 ≠ 빛). 머리(head)는
두껍게, 꼬리(tail)는 얇게 — 테이퍼 streak.  HDR 색 (값 1+) 으로 RTX
bloom 유도 → "빛이 촥 퍼지는" 게임 이펙트.

각 burst (빛기둥 제거, 터지는 streak 만):
  · Pillar  (25%):       보조 수직 streak — 3~5 m, 약간 흩어짐
  · Fan     (50%):       깃털 광선 — 0.5~1.2 m, 황금/오렌지
  · Sparkle (25%):       주변 반짝이 — 0.1~0.25 m

Match.step 끝에 manager.update() 호출 — 모든 active burst frame advance.
"""

from __future__ import annotations

import math
import random
import time
from typing import Optional


class ParticleBurst:
    """단일 빛줄기 폭발. lifetime 후 자동 expiration."""

    def __init__(self, stage, position, base_color_rgb, n_particles: int = 130,
                 lifetime: float = 1.3):
        from pxr import UsdGeom, UsdShade, Sdf, Gf, Vt

        self.stage = stage
        self.start_t = time.time()
        # self.lifetime 은 __init__ 마지막에 입자별 최대값으로 갱신됨
        self._default_lifetime = lifetime
        self.root_path = f"/World/Particles/b{int(self.start_t * 1000)}_{random.randint(0,9999)}"

        bc = (float(base_color_rgb[0]), float(base_color_rgb[1]), float(base_color_rgb[2]))

        # ── root Xform — 두 개의 자식 BasisCurves prim 묶음 ──
        # core (anchored 노란 빛기둥) 와 aux (sparkle/fan/pillar) 를 분리해야
        # core 에만 UsdPreviewSurface 투명 material 바인딩 가능.
        UsdGeom.Xform.Define(stage, self.root_path)

        # aux BasisCurves — non-anchored streaks (기존 displayColor 기반 fade)
        self.aux_curves = UsdGeom.BasisCurves.Define(stage, f"{self.root_path}/Aux")
        self.aux_curves.CreateTypeAttr().Set(UsdGeom.Tokens.linear)

        # core BasisCurves — anchored 노란 빛기둥, material 로 진짜 투명도 렌더
        self.core_curves = UsdGeom.BasisCurves.Define(stage, f"{self.root_path}/Core")
        self.core_curves.CreateTypeAttr().Set(UsdGeom.Tokens.linear)

        # ── core 전용 material (UsdPreviewSurface, emissive + opacity) ──
        # RTX Real-Time 은 displayOpacity primvar 를 BasisCurves 에 무시 → 진짜
        # material binding 으로 transparency 활성화.
        mat_path = f"{self.root_path}/CoreMat"
        material = UsdShade.Material.Define(stage, mat_path)
        shader = UsdShade.Shader.Define(stage, f"{mat_path}/Surface")
        shader.CreateIdAttr("UsdPreviewSurface")
        # diffuse 노란색 강도 ↑↑ — opacity 절반 낮춰도 yellow 살리려 더 키움.
        shader.CreateInput("diffuseColor",
                           Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(12.0, 8.4, 0.6))
        # emissive 도 약간 더 올림 — glow 강화
        shader.CreateInput("emissiveColor",
                           Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.70, 0.48, 0.05))
        self._core_opa_input = shader.CreateInput("opacity",
                                                   Sdf.ValueTypeNames.Float)
        self._core_opa_input.Set(0.025)
        # opacityThreshold=0 → alpha test 안 함, 진짜 alpha blend 사용
        shader.CreateInput("opacityThreshold",
                           Sdf.ValueTypeNames.Float).Set(0.0)
        shader.CreateInput("useSpecularWorkflow",
                           Sdf.ValueTypeNames.Int).Set(0)
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(1.0)
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
        material.CreateSurfaceOutput().ConnectToSource(
            shader.ConnectableAPI(), "surface"
        )
        UsdShade.MaterialBindingAPI(self.core_curves).Bind(material)

        # 레이어 분배 — 빛기둥 효과 제거 (요청), pillar/fan/sparkle burst 만
        N_CORE = 0
        n_pillar  = max(1, int(n_particles * 0.25))   # 25% — 보조 수직 streak
        n_fan     = max(1, int(n_particles * 0.50))   # 50% — 황금 깃털 광선
        n_sparkle = n_particles - n_pillar - n_fan    # 25% — 반짝이
        total_streaks = N_CORE + n_particles

        self.heads = []           # Gf.Vec3f — 빛줄기 머리 (앞쪽)
        self.velocities = []      # [vx, vy, vz]
        self.streak_lengths = []  # m — 꼬리까지 거리
        self.colors = []          # Gf.Vec3f (HDR — 1.0 초과 가능)
        self.head_widths = []     # 머리 두께
        self.tail_width_ratios = []  # 꼬리/머리 비율 (1.0 = 균일, 0.15 = 강한 테이퍼)
        self.particle_lifetimes = []  # 입자별 lifetime (core 는 더 길게 → 천천히 사라짐)
        self.layer_types = []     # "core"/"pillar"/"fan"/"sparkle"
        # ── core 전용 (anchored 빛기둥) ──
        # is_anchored=True 면 spawn_pos 에 꼬리 고정, head_z 는 자라남.
        # velocity 기반 head 이동/streak 계산 skip.
        self.is_anchored = []
        self.spawn_positions = []   # Gf.Vec3f — 꼬리 고정 위치 (anchored only)
        self.beam_max_heights = []  # m — 빛기둥 최종 높이 (anchored only)
        self.growth_durations = []  # s — 0→최종 높이 도달 시간 (anchored only)

        for layer_idx in range(total_streaks):
            if layer_idx < N_CORE:
                layer = "core"
            elif layer_idx < N_CORE + n_pillar:
                layer = "pillar"
            elif layer_idx < N_CORE + n_pillar + n_fan:
                layer = "fan"
            else:
                layer = "sparkle"
            self.layer_types.append(layer)

            # ── 머리 초기 위치 ── core 는 *지면에 박힌* anchored 빛기둥.
            #   spawn 에서 head=tail 둘 다 시작 → growth_duration 동안 위로 자람.
            #   다른 layer 는 기존대로 spawn 에서 velocity 따라 streak.
            if layer == "core":
                # XY 살짝 흩어서 5 개가 완전 겹치지 않게 — 매우 좁게
                ox = random.uniform(-0.05, 0.05)
                oy = random.uniform(-0.05, 0.05)
                spawn_pos = Gf.Vec3f(float(position[0]) + ox,
                                     float(position[1]) + oy,
                                     float(position[2]))
                self.spawn_positions.append(spawn_pos)
                head = spawn_pos                          # 초기: 높이 0 (자라기 전)
                self.is_anchored.append(True)
                self.beam_max_heights.append(random.uniform(9.0, 12.0))   # 최종 높이
                self.growth_durations.append(random.uniform(0.30, 0.45))  # 빠르게 자람
            else:
                # 비-anchored 입자 — floor 에서 burst (사용자 요청: 카메라가 보통
                # 아래만 잡으니 터지는 요소들이 아래서 나와야 잘 보임).
                # cube z 위치 무시하고 z ≈ 0.05 (지면 살짝 위) 에서 시작.
                FLOOR_BURST_Z = 0.05
                head = Gf.Vec3f(float(position[0]),
                                float(position[1]),
                                FLOOR_BURST_Z)
                self.is_anchored.append(False)
                self.spawn_positions.append(head)         # placeholder (안 쓰임)
                self.beam_max_heights.append(0.0)
                self.growth_durations.append(0.0)
            self.heads.append(head)

            # ── Velocity ── layer 별 수직 강조 패턴
            theta = random.random() * math.pi * 2.0
            if layer == "core":
                # anchored — velocity 안 씀, 0 채워둠
                vx, vy, vz = 0.0, 0.0, 0.0
                streak_len = 0.0
            elif layer == "pillar":
                # 보조 수직 streak — 거의 수직, XY 매우 좁음
                radial = random.uniform(0.0, 0.10)
                vx = radial * math.cos(theta)
                vy = radial * math.sin(theta)
                vz = random.uniform(22.0, 32.0)            # 강한 수직 속도
                streak_len = random.uniform(3.0, 5.0)      # 매우 긴 빛줄기
            elif layer == "fan":
                # 팬 — 좁은 cone (위쪽으로 깃털처럼 퍼짐)
                phi = random.uniform(math.pi * 0.05, math.pi * 0.40)
                speed = random.uniform(10.0, 17.0)
                vx = speed * math.sin(phi) * math.cos(theta)
                vy = speed * math.sin(phi) * math.sin(theta)
                vz = speed * math.cos(phi) + random.uniform(2.0, 5.0)
                streak_len = random.uniform(0.5, 1.2)
            else:  # sparkle
                phi = random.uniform(0.0, math.pi * 0.6)
                speed = random.uniform(1.0, 4.0)
                vx = speed * math.sin(phi) * math.cos(theta)
                vy = speed * math.sin(phi) * math.sin(theta)
                vz = speed * math.cos(phi) + random.uniform(0.5, 2.5)
                streak_len = random.uniform(0.10, 0.25)
            self.velocities.append([vx, vy, vz])
            self.streak_lengths.append(streak_len)

            # ── HDR 색 (값 1+ 로 RTX bloom 유도) ──
            r = random.random()
            if layer == "core":
                # 노란빛 광선 — HDR 약간만 (값 낮춰서 흰 bloom 으로 묻히지 않고
                # 노란색이 진하게 보이게).  G/R 비율 0.72 → 진한 옐로우.
                c = Gf.Vec3f(2.5, 1.8, 0.2)
            elif layer == "pillar":
                if r < 0.6:
                    # 순백 highlight — HDR 매우 밝게
                    c = Gf.Vec3f(3.0, 3.0, 2.6)
                else:
                    # 강한 금
                    c = Gf.Vec3f(3.0, 2.0, 0.6)
            elif layer == "fan":
                if r < 0.50:
                    c = Gf.Vec3f(2.6, 1.5, 0.30)   # 황금
                elif r < 0.85:
                    c = Gf.Vec3f(2.8, 1.0, 0.25)   # 오렌지
                else:
                    c = Gf.Vec3f(2.6, 2.4, 1.6)    # 따뜻한 흰
            else:  # sparkle
                if r < 0.50:
                    c = Gf.Vec3f(2.5, 1.8, 0.4)
                elif r < 0.85:
                    c = Gf.Vec3f(2.6, 2.5, 1.9)
                else:
                    # 팀색 sparkle (정체성) — 2배 밝게
                    c = Gf.Vec3f(
                        min(3.0, bc[0] * 2.2 + 0.3),
                        min(3.0, bc[1] * 2.2 + 0.3),
                        min(3.0, bc[2] * 2.2 + 0.3),
                    )
            self.colors.append(c)

            # ── 머리 두께 + 꼬리 비율 + 입자별 lifetime ──
            if layer == "core":
                # 두꺼운 빛기둥 — 거의 균일 (anchored, 양끝 동일 두께), 빠르게 사라짐
                self.head_widths.append(random.uniform(0.80, 1.10))   # 기존 2배
                self.tail_width_ratios.append(1.0)                    # 균일 (지면도 같은 두께)
                # lifetime 통일 — material opacity 가 단일 값이라 5 개 동기 필요
                self.particle_lifetimes.append(1.5)
            elif layer == "pillar":
                self.head_widths.append(random.uniform(0.08, 0.14))
                self.tail_width_ratios.append(0.15)
                self.particle_lifetimes.append(self._default_lifetime)
            elif layer == "fan":
                self.head_widths.append(random.uniform(0.06, 0.14))
                self.tail_width_ratios.append(0.15)
                self.particle_lifetimes.append(self._default_lifetime)
            else:
                self.head_widths.append(random.uniform(0.03, 0.06))
                self.tail_width_ratios.append(0.15)
                self.particle_lifetimes.append(self._default_lifetime)

        # burst 전체 lifetime = 입자 최대값 (expiry 체크용)
        self.lifetime = max(self.particle_lifetimes)

        # ── 초기 attribute 일괄 설정 (elapsed=0 → fade=1) ──
        geom = self._build_geom_arrays(elapsed=0.0)

        # core BasisCurves — material 이 색/투명 담당, displayColor 불필요
        self.core_curves.CreatePointsAttr().Set(Vt.Vec3fArray(geom["core_points"]))
        self.core_curves.CreateCurveVertexCountsAttr().Set(Vt.IntArray(geom["core_vcounts"]))
        self.core_curves.CreateWidthsAttr().Set(Vt.FloatArray(geom["core_widths"]))
        try:
            self.core_curves.SetWidthsInterpolation(UsdGeom.Tokens.vertex)
        except Exception:
            pass

        # aux BasisCurves — displayColor (curve 당 1색, color*opa 로 fade)
        # aux 가 0 개 인 경우 (n_particles=0) 도 방어 — points 만 빈 배열로 set.
        self.aux_curves.CreatePointsAttr().Set(Vt.Vec3fArray(geom["aux_points"]))
        self.aux_curves.CreateCurveVertexCountsAttr().Set(Vt.IntArray(geom["aux_vcounts"]))
        self.aux_curves.CreateWidthsAttr().Set(Vt.FloatArray(geom["aux_widths"]))
        try:
            self.aux_curves.SetWidthsInterpolation(UsdGeom.Tokens.vertex)
        except Exception:
            pass
        self.aux_curves.CreateDisplayColorAttr().Set(Vt.Vec3fArray(geom["aux_colors"]))
        try:
            primvar_api = UsdGeom.PrimvarsAPI(self.aux_curves)
            dc = primvar_api.GetPrimvar("displayColor")
            if dc:
                dc.SetInterpolation(UsdGeom.Tokens.uniform)
        except Exception:
            pass

        # core material 초기 opacity 도 set (full)
        try:
            self._core_opa_input.Set(float(geom["core_opacity"]))
        except Exception:
            pass

    def _build_geom_arrays(self, elapsed: float):
        """현재 heads/velocities 로 core / aux 두 셋의 geometry 데이터 빌드.

        반환: dict {
            'core_points', 'core_widths', 'core_vcounts',     # core BasisCurves 용
            'core_opacity',                                    # core material shader 의 opacity 입력
            'aux_points', 'aux_widths', 'aux_vcounts',
            'aux_colors',                                      # displayColor (color * opa fade)
        }
        anchored (core) — tail = 지면 깊이 -3m (둥근 cap 가림), head_z = spawn_z +
                          max_h * 자라남.  width fade 안 함.  opacity = 0.20 * fade².
        그 외 (aux) — tail = head - normalize(vel) * streak_length * fade_scale.
                      color * opa 로 dim.
        """
        from pxr import Gf

        core_points = []
        core_widths = []
        core_vcounts = []
        core_opa_value = 0.0   # 5 개 core 동일 lifetime → 하나로 충분
        core_seen = False

        aux_points = []
        aux_widths = []
        aux_vcounts = []
        aux_colors = []

        for i, head in enumerate(self.heads):
            # ── 입자별 fade 계산 ──
            lt_i = self.particle_lifetimes[i]
            # anchored 는 sustain 길게 (lifetime 의 65%) + 짧고 빠른 페이드
            fade_start_ratio = 0.65 if self.is_anchored[i] else 0.45
            fade_start_i = lt_i * fade_start_ratio
            if elapsed >= lt_i:
                fade_i = 0.0
            elif elapsed > fade_start_i:
                fade_i = max(0.0, 1.0 - (elapsed - fade_start_i) / (lt_i - fade_start_i))
            else:
                fade_i = 1.0

            if self.is_anchored[i]:
                # ── 지면 anchored 빛기둥 — 위로 자람 + 그 자리에서 fade ──
                # BasisCurves linear 의 끝은 둥근 cap 으로 렌더 → 꼬리를 지면 깊이
                # (-3m) 두면 floor 가 둥근 끝을 가려서 *평평한 바닥* 처럼 보임.
                sp = self.spawn_positions[i]
                gdur = self.growth_durations[i]
                growth = 1.0 if gdur <= 0.0 else min(1.0, elapsed / gdur)
                growth_eased = 1.0 - (1.0 - growth) ** 2
                UNDERGROUND_Z = -3.0
                target_head_z = sp[2] + self.beam_max_heights[i]
                head_z = UNDERGROUND_Z + (target_head_z - UNDERGROUND_Z) * growth_eased
                tail = Gf.Vec3f(sp[0], sp[1], UNDERGROUND_Z)
                head_pos = Gf.Vec3f(sp[0], sp[1], head_z)
                core_points.append(tail)
                core_points.append(head_pos)
                hw = self.head_widths[i]          # 크기 유지 (fade 영향 X)
                core_widths.append(hw)            # tail (양끝 균일, ratio=1.0)
                core_widths.append(hw)            # head
                core_vcounts.append(2)
                # 투명도 — base 0.20 * pow(fade, 2)
                if not core_seen:
                    # diffuse 노란색 ↑↑ + opacity 0.025 → 진한 노랑 + 절반 투명도
                    CORE_BASE_OPACITY = 0.025
                    core_opa_value = CORE_BASE_OPACITY * fade_i * fade_i
                    core_seen = True
            else:
                vel = self.velocities[i]
                speed = math.sqrt(vel[0] * vel[0] + vel[1] * vel[1] + vel[2] * vel[2])
                sl_scale = 0.3 + 0.7 * fade_i
                sl = self.streak_lengths[i] * sl_scale
                if speed > 1e-6:
                    inv = sl / speed
                    tail = Gf.Vec3f(
                        head[0] - vel[0] * inv,
                        head[1] - vel[1] * inv,
                        head[2] - vel[2] * inv,
                    )
                else:
                    tail = head
                aux_points.append(tail)
                aux_points.append(head)
                hw = self.head_widths[i] * fade_i
                tail_ratio = self.tail_width_ratios[i]
                aux_widths.append(hw * tail_ratio)
                aux_widths.append(hw)
                aux_vcounts.append(2)
                base = self.colors[i]
                opa = fade_i
                aux_colors.append(Gf.Vec3f(base[0] * opa, base[1] * opa, base[2] * opa))

        return {
            "core_points": core_points,
            "core_widths": core_widths,
            "core_vcounts": core_vcounts,
            "core_opacity": core_opa_value,
            "aux_points": aux_points,
            "aux_widths": aux_widths,
            "aux_vcounts": aux_vcounts,
            "aux_colors": aux_colors,
        }

    def update(self, dt: float) -> bool:
        """Frame advance. Return True if alive, False if expired."""
        elapsed = time.time() - self.start_t
        if elapsed > self.lifetime:
            return False
        try:
            from pxr import Vt, Gf
        except Exception:
            return False

        # 빛이 위로 솟구쳤다 사라지는 느낌 — gravity 약화
        GRAVITY = -3.0

        # head 이동 + gravity (anchored 는 _build_geom_arrays 에서 head 직접 계산)
        for i, vel in enumerate(self.velocities):
            if self.is_anchored[i]:
                continue   # 지면 anchor — 위치 갱신 안 함
            h = self.heads[i]
            self.heads[i] = Gf.Vec3f(
                h[0] + vel[0] * dt,
                h[1] + vel[1] * dt,
                h[2] + vel[2] * dt,
            )
            vel[2] += GRAVITY * dt

        # geometry 재빌드 — fade 는 _build_geom_arrays 내부에서 입자별로 계산
        geom = self._build_geom_arrays(elapsed=elapsed)
        try:
            # core — points/widths 갱신, material opacity update
            self.core_curves.GetPointsAttr().Set(Vt.Vec3fArray(geom["core_points"]))
            self.core_curves.GetWidthsAttr().Set(Vt.FloatArray(geom["core_widths"]))
            if self._core_opa_input is not None:
                self._core_opa_input.Set(float(geom["core_opacity"]))
            # aux — points/widths/color 갱신
            self.aux_curves.GetPointsAttr().Set(Vt.Vec3fArray(geom["aux_points"]))
            self.aux_curves.GetWidthsAttr().Set(Vt.FloatArray(geom["aux_widths"]))
            self.aux_curves.GetDisplayColorAttr().Set(Vt.Vec3fArray(geom["aux_colors"]))
        except Exception:
            return False
        return True

    def cleanup(self):
        """stage 에서 prim 제거."""
        try:
            self.stage.RemovePrim(self.root_path)
        except Exception:
            pass


class ParticleManager:
    """Active particle bursts 관리. Match 가 보유."""

    def __init__(self):
        self.bursts: list[ParticleBurst] = []
        self._last_update_t: Optional[float] = None
        self._max_active = 40   # 동시 burst 상한 (성능 보호)

    def spawn_burst(self, stage, position, base_color_rgb,
                    n_particles: int = 130, lifetime: float = 1.3):
        """빛줄기 폭발 생성. cube_collected 이벤트 시 호출."""
        if stage is None or position is None:
            return
        # 상한 도달 — 가장 오래된 burst 제거
        while len(self.bursts) >= self._max_active:
            old = self.bursts.pop(0)
            old.cleanup()
        try:
            burst = ParticleBurst(stage, position, base_color_rgb,
                                  n_particles=n_particles, lifetime=lifetime)
            self.bursts.append(burst)
        except Exception as e:
            print(f"[particle] spawn 실패 (skip): {e}")

    def update(self):
        """매 step 호출 — frame 진행 + expired cleanup."""
        if not self.bursts:
            return
        now = time.time()
        if self._last_update_t is None:
            dt = 0.016
        else:
            dt = min(0.1, now - self._last_update_t)  # cap to 100ms
        self._last_update_t = now

        alive = []
        for b in self.bursts:
            if b.update(dt):
                alive.append(b)
            else:
                b.cleanup()
        self.bursts = alive

    def cleanup_all(self):
        """매치 종료 시 호출 — 모든 burst 즉시 제거."""
        for b in self.bursts:
            b.cleanup()
        self.bursts = []


# ─────────────────────────────────────────────────────────────────────────
#  팀 색 → base RGB
# ─────────────────────────────────────────────────────────────────────────
TEAM_COLORS = {
    "blue": (0.15, 0.45, 1.0),   # 파랑
    "red":  (1.0, 0.20, 0.20),   # 빨강
}


def team_color(side: str) -> tuple:
    """side ("blue"/"red") → 파티클 base color."""
    return TEAM_COLORS.get(side, (1.0, 1.0, 0.3))  # default 노랑
