"""Height scanner — PhysX raycast 기반 187 ray 지형 측정.

Isaac Lab의 RayCasterCfg(GridPatternCfg(0.1, [1.6, 1.0]), ray_alignment="yaw")
와 *유사한* 동작. ⚠️ 정확히 동일하진 않음 — 주의 사항:

⚠️ 학습 vs 현재 코드 차이 (Phase 0 검증 필수):

  1. mesh_prim_paths: 
       학습 cfg: ["/World/ground"]  ← ground mesh만 raycast
       현재:     모든 collider        ← 자기 발/콜라이더에도 맞을 수 있음
     영향: hit_z 값이 *자기 콜라이더*에서 측정되면 학습과 다른 obs.
     해결: Isaac Sim PhysX query에 mesh filter 또는 *내장 RayCaster sensor 직접 사용*.
     본선 PC 검증 시 obs.npy 비교로 영향 측정.
  
  2. attached prim:
       학습 cfg: torso_link (H1 override)
       현재:     articulation root (pelvis) — main.py가 base_pos 전달
     영향: pelvis와 torso_link 높이 차이 ~0.4m → ray origin 다름.
     평지에서 일정 offset만 차이 (clip 안 걸리면 OK).
"""

from __future__ import annotations

import math
import numpy as np

from observation import (
    HEIGHT_SCAN_TOTAL,
    build_height_scan_offsets,
    quat_to_yaw,
)

try:
    from omni.physx import get_physx_scene_query_interface
    HAS_PHYSX = True
except ImportError:
    HAS_PHYSX = False


RAY_HEIGHT_ABOVE_BASE = 20.0   # Isaac Lab stock RayCasterCfg.offset.pos.z=20
MAX_RAY_DISTANCE = 25.0


class HeightScanner:
    def __init__(self):
        self.local_offsets = build_height_scan_offsets()  # (187, 2)
        self.scene_query = None
        if HAS_PHYSX:
            self.scene_query = get_physx_scene_query_interface()
        self._buf = np.zeros(HEIGHT_SCAN_TOTAL, dtype=np.float32)
    
    def scan(self, base_pos: np.ndarray, base_quat: np.ndarray) -> np.ndarray:
        """187개 ray cast.
        
        Returns:
            np.ndarray (187,) — 각 grid 점의 world z hit 좌표
        """
        if not HAS_PHYSX or self.scene_query is None:
            self._buf.fill(0.0)  # 평지 가정
            return self._buf
        
        yaw = quat_to_yaw(base_quat)
        cos_y = math.cos(yaw)
        sin_y = math.sin(yaw)
        
        base_x = float(base_pos[0])
        base_y = float(base_pos[1])
        base_z = float(base_pos[2])
        ray_z_origin = base_z + RAY_HEIGHT_ABOVE_BASE
        
        for i in range(HEIGHT_SCAN_TOTAL):
            lx, ly = self.local_offsets[i]
            wx = base_x + cos_y * lx - sin_y * ly
            wy = base_y + sin_y * lx + cos_y * ly
            
            hit_info = self.scene_query.raycast_closest(
                (wx, wy, ray_z_origin),
                (0.0, 0.0, -1.0),
                MAX_RAY_DISTANCE,
            )
            
            if hit_info and hit_info.get("hit", False):
                self._buf[i] = ray_z_origin - hit_info["distance"]
            else:
                self._buf[i] = base_z - 100.0
        
        return self._buf.copy()
