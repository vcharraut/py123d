# Exports where the CARLA leaderboard scores each traffic light of a town: [OpenDRIVE signal id, [(road id, lane id, s)]],
# one position per lane, as the leaderboard's RunningRedLightTest.get_traffic_light_waypoints finds them: points every
# 1 m along the trigger volume's x axis (within 0.9 of its extent), one waypoint per lane, each advanced in 0.5 m steps
# up to the last position before the junction (or left where it is if it starts inside one). A vehicle runs the red
# light when its tail crosses the lane there. Run in the CARLA 1.0 co-sim image, or Python 3.12 + carla wheel.
#   python scripts/opendrive_parity/export_traffic_lights.py <out.json> <port> Town03 [Town04 ...]
import json
import math
import os
import sys

import carla
import numpy as np

out, port, towns = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
client = carla.Client("localhost", port)
client.set_timeout(300)
lights = json.load(open(out)) if os.path.exists(out) else {}
for town in towns:
    world = client.get_world()
    if world.get_map().name.split("/")[-1] not in (town, town + "_Opt"):
        names = {n.split("/")[-1] for n in client.get_available_maps()}
        world = client.load_world(town if town in names else town + "_Opt")
    cmap = world.get_map()
    # NOTE: On large maps actors farther than actor_active_distance from the hero are dormant and not listed.
    settings = world.get_settings()
    settings.actor_active_distance = 1e6
    world.apply_settings(settings)
    heroes = [a for a in world.get_actors().filter("vehicle.*") if a.attributes.get("role_name") == "hero"]
    if not heroes:  # NOTE: export_stop_signs.py leaves its hero in the world
        hero_bp = world.get_blueprint_library().filter("vehicle.lincoln.mkz*")[0]
        hero_bp.set_attribute("role_name", "hero")
        spawn = cmap.get_spawn_points()[0]
        spawn.location.z += 150
        heroes = [world.spawn_actor(hero_bp, spawn)]
        heroes[0].set_simulate_physics(False)
    world.wait_for_tick()
    world.wait_for_tick()

    rows = []
    for light in sorted(world.get_actors().filter("traffic.traffic_light*"), key=lambda a: a.id):
        base = light.get_transform()
        area_loc = base.transform(light.trigger_volume.location)
        yaw, ext = math.radians(base.rotation.yaw), light.trigger_volume.extent
        wps = []
        for x in np.arange(-0.9 * ext.x, 0.9 * ext.x, 1.0):
            wp = cmap.get_waypoint(area_loc + carla.Location(x=math.cos(yaw) * x, y=math.sin(yaw) * x))
            if not wps or (wps[-1].road_id, wps[-1].lane_id) != (wp.road_id, wp.lane_id):
                wps.append(wp)
        ends = []
        for wp in wps:
            while not wp.is_junction:
                nxt = wp.next(0.5)[0]
                if nxt and not nxt.is_junction:
                    wp = nxt
                else:
                    break
            ends.append([wp.road_id, wp.lane_id, round(wp.s, 2)])
        rows.append([light.get_opendrive_id(), ends])
    lights[town] = rows
    print(town, len(rows), "lights,", sum(len(r[1]) for r in rows), "lanes", flush=True)
json.dump(lights, open(out, "w"))
