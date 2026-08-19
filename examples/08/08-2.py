# 8강 · 방향마다 가장 가까운 거리를 뽑는 summarize_lidar
# Isaac Sim Script Editor 에 붙여 실행하세요 (강의 본문과 같은 코드).

import numpy as np

azimuth = np.deg2rad(np.arange(-180, 180, 1))
distances = np.full(len(azimuth), 5.0)
distances[(azimuth >= np.deg2rad(-15)) & (azimuth < np.deg2rad(15))] = 0.8
distances[(azimuth >= np.deg2rad(15)) & (azimuth < np.deg2rad(60))] = 2.4
distances[(azimuth >= np.deg2rad(-60)) & (azimuth < np.deg2rad(-15))] = 3.1
distances[(azimuth >= np.deg2rad(60)) & (azimuth < np.deg2rad(120))] = 4.0
distances[(azimuth >= np.deg2rad(-120)) & (azimuth < np.deg2rad(-60))] = 3.6

def summarize_lidar(distances, azimuth):
    """방향마다 가장 가까운 거리만 남긴다."""

    def nearest_in_range(min_deg, max_deg):
        min_rad = np.deg2rad(min_deg)
        max_rad = np.deg2rad(max_deg)
        mask = (azimuth >= min_rad) & (azimuth < max_rad)
        if mask.sum() == 0:
            return float('inf')
        return float(distances[mask].min())

    return {
        "front":       nearest_in_range(-15, 15),
        "front_left":  nearest_in_range(15, 60),
        "front_right": nearest_in_range(-60, -15),
        "left":        nearest_in_range(60, 120),
        "right":       nearest_in_range(-120, -60),
    }


summary = summarize_lidar(distances, azimuth)
for direction, dist in summary.items():
    print(f"  {direction}: {dist:.2f}m")
