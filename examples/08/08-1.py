# 8강 · Script Editor에서 라이다 장착
# Isaac Sim Script Editor 에 붙여 실행하세요 (강의 본문과 같은 코드).

import asyncio
import omni.usd
import omni.kit.app
import numpy as np
from isaacsim.core.api import World
from isaacsim.core.api.objects import FixedCuboid
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.core.prims import SingleArticulation
from isaacsim.storage.native import get_assets_root_path
from isaacsim.sensors.rtx import LidarRtx

async def main():
    if World.instance() is not None:
        World.instance().clear_instance()
    omni.usd.get_context().new_stage()
    world = World(stage_units_in_meters=1.0)
    world.scene.add_default_ground_plane()

    assets_root = get_assets_root_path()
    h1_usd = assets_root + "/Isaac/Robots/Unitree/H1/h1.usd"
    add_reference_to_stage(usd_path=h1_usd, prim_path="/World/H1")
    h1 = world.scene.add(SingleArticulation(
        prim_path="/World/H1", name="h1_humanoid",
        position=np.array([0.0, 0.0, 1.05])))

    world.scene.add(FixedCuboid(
        prim_path="/World/wall", name="wall",
        position=np.array([3.0, 0.0, 1.0]),
        scale=np.array([0.2, 4.0, 2.0])))

    lidar = LidarRtx(
        prim_path="/World/H1/chest_lidar",
        position=np.array([0.0, 0.0, 1.4]),
        orientation=np.array([1, 0, 0, 0]),
    )

    await world.reset_async()
    lidar.initialize()
    lidar.add_linear_depth_data_to_frame()
    lidar.add_azimuth_data_to_frame()

    for _ in range(30):
        await omni.kit.app.get_app().next_update_async()

    data = lidar.get_current_frame()
    distances = data["linear_depth_data"]
    azimuth = data["azimuth"]

    print("빔 개수 =", len(distances))
    print("가장 가까운 거리 =", round(float(distances.min()), 2), "m")

asyncio.ensure_future(main())
