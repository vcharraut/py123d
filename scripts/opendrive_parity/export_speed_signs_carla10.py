# Exports the speed signs of a CARLA 1.0 town to carla_maps/speed_signs.json, like export_speed_signs.py for 0.9.16.
# CARLA 1.0 needs another method: a traffic.speed_limit.90 actor can give a car 80 km/h, and a sign acts on lanes up to
# 11 m from its trigger volume. So this reads the limit a car takes at every 1 m lane point near a sign, whatever the
# sign's name: [road id, lane id, s, limit in km/h] where a limit starts in driving direction. Many cars are placed at
# once, as Town13 has 200k points. A car first takes the rare limit 50 on another sign, to show a change; points near a
# sign that then seems to do nothing are read again from 30. Restart the server before each run. Python 3.10 + carla
# 1.0 wheel.
#   python3.10 scripts/opendrive_parity/export_speed_signs_carla10.py <out.json> <port> Town13
import json, os, sys, time
import carla
import numpy as np

CARS, TICKS, RADIUS, STEP, MAX_DZ = 150, 3, 14.0, 1.0, 5.0  # [-], [-] after a teleport, [m], [m], [m]
out, port, town = sys.argv[1], int(sys.argv[2]), sys.argv[3]
client = carla.Client("localhost", port); client.set_timeout(600)
world = client.get_world()
if not world.get_map().name.endswith(town):
    world = client.load_world(town)
settings = world.get_settings()
settings.synchronous_mode, settings.fixed_delta_seconds, settings.actor_active_distance = True, 0.05, 1e6
world.apply_settings(settings)
cmap = world.get_map()
bp = world.get_blueprint_library().find("vehicle.lincoln.mkz")
in_air = lambda tf, n: carla.Transform(tf.location + carla.Location(z=150.0 + 4.0 * n), tf.rotation)
bp.set_attribute("role_name", "hero")
hero = world.spawn_actor(bp, in_air(cmap.get_spawn_points()[0], 0)); hero.set_simulate_physics(False)
for _ in range(20):
    world.tick()

signs = [(a.type_id.split(".")[-1], a.get_transform().transform(a.trigger_volume.location))
         for a in world.get_actors().filter("traffic.speed_limit.*")]
sign_xyz = np.array([[loc.x, loc.y, loc.z] for _, loc in signs])
points = cmap.generate_waypoints(STEP)
xyz = np.array([[w.transform.location.x, w.transform.location.y, w.transform.location.z] for w in points])
cells = {}
for n, (x, y, _) in enumerate(sign_xyz):
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            cells.setdefault((int(x // RADIUS) + dx, int(y // RADIUS) + dy), []).append(n)
near = {}  # point index -> signs within reach, the nearest first
for i, (x, y, z) in enumerate(xyz):
    ids = np.array(cells.get((int(x // RADIUS), int(y // RADIUS)), []), dtype=int)
    if len(ids):
        d = sign_xyz[ids] - [x, y, z]
        dist = np.hypot(d[:, 0], d[:, 1])
        order = np.argsort(dist)
        ids = ids[order][((dist < RADIUS) & (np.abs(d[:, 2]) < MAX_DZ))[order]]
        if len(ids):
            near[i] = ids
bp.set_attribute("role_name", "probe")
cars = []
for n in range(CARS):
    cars.append(world.spawn_actor(bp, in_air(points[n * len(points) // CARS].transform, n + 1)))
    cars[-1].set_simulate_physics(False)
    if n % 25 == 0:
        world.tick()
print(town, "signs", len(signs), "lane points", len(points), "near a sign", len(near), flush=True)


def place(transforms):
    for car, tf in zip(cars, transforms):
        car.set_transform(carla.Transform(tf.location + carla.Location(z=0.3), tf.rotation))
    for _ in range(TICKS):
        world.tick()
    return [car.get_speed_limit() for car in cars[: len(transforms)]]


def find_primer(limit):
    """A lane point where a car takes the limit."""
    for name, loc in signs:
        if name == str(int(limit)):
            tf = cmap.get_waypoint(loc).transform
            if place([tf])[0] == limit:
                return tf
    raise RuntimeError(f"No lane point gives {limit} km/h")


def read_limits(ids, primer_limit):
    """The limit a car with the primer limit takes at each point, if it changes."""
    primer, taken, start = find_primer(primer_limit), {}, time.time()
    held = place([primer] * CARS)
    for k in range(0, len(ids), CARS):
        stale = [limit != primer_limit for limit in held]
        if any(stale):
            # NOTE: Cars that keep the primer limit go there too, which changes nothing for them.
            held = place([primer] * CARS)
            assert all(limit == primer_limit for limit in held)
        batch = ids[k : k + CARS]
        held = place([points[i].transform for i in batch]) + held[len(batch) :]
        taken.update({i: limit for i, limit in zip(batch, held) if limit != primer_limit})
        if k // CARS % 100 == 0:
            print(f"{time.time() - start:.0f} s: {k}/{len(ids)} points, {len(taken)} with a limit", flush=True)
    return taken


taken = read_limits(list(near), 50.0)
seen = {near[i][0] for i in taken}
taken.update(read_limits([i for i, ids in near.items() if i not in taken and not seen.issuperset(ids)], 30.0))

lanes = {}
for i, limit in taken.items():
    lanes.setdefault((points[i].road_id, points[i].lane_id), []).append((points[i].s, limit))
rows = []
for (road, lane), hits in sorted(lanes.items()):
    hits.sort(reverse=lane > 0)  # driving direction: lanes with id < 0 follow s
    for (prev_s, prev_limit), (s, limit) in zip([(np.inf, None)] + hits[:-1], hits):
        if limit != prev_limit or abs(s - prev_s) > 1.5 * STEP:
            rows.append([road, lane, round(float(s), 1), limit])

reach = [np.hypot(*(sign_xyz[near[i][0]] - xyz[i])[:2]) for i in taken]
print(town, len(rows), "rows; distance to the nearest sign p99, max [m]:", np.percentile(reach, [99, 100]).round(1), flush=True)
data = json.load(open(out)) if os.path.exists(out) else {}
data[town] = rows
open(out, "w").write(json.dumps(dict(sorted(data.items())), indent=2) + "\n")
for actor in cars + [hero]:
    actor.destroy()
world.tick()
