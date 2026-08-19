# 8강 · 안전 가드레일
# Isaac Sim Script Editor 에 붙여 실행하세요 (강의 본문과 같은 코드).

summary = {
    "front": 0.8,
    "front_left": 2.4,
    "front_right": 3.1,
    "left": 4.0,
    "right": 3.6,
}

def is_safe_to_move_forward(summary, min_safe_distance=1.0):
    """앞으로 가도 안전한가?"""
    return summary["front"] > min_safe_distance


def closest_direction(summary):
    """가장 막힌 방향 찾기."""
    return min(summary.items(), key=lambda x: x[1])


if not is_safe_to_move_forward(summary):
    blocker = closest_direction(summary)
    print(f"전방 장애물! 가장 가까운 방향: {blocker[0]} ({blocker[1]:.2f}m)")
else:
    print("전방 이동 안전")
