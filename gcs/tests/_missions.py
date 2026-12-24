"""A short recorded mission, and a station to replay it."""

import math
import signal

import numpy as np

from drone_gcs import protocol as P
from drone_gcs.app import GCSApp
from drone_gcs.geometry import C_BODY_TO_NADIR_CAM, PinholeCamera, intrinsics_from_fov
from drone_gcs.link import Receiver, Sender
from drone_gcs.sim.fake_world import FakeWorld
from drone_gcs.sim.flight import CarrotFlight, lawnmower

from ._util import rmtree, short_tmpdir, wait_for

N_CAMERA = 20  # camera frames in the recording


def make_small_recording(path, n_camera=N_CAMERA):
    """Record the start of a flight over a small world, through the real link; returns the messages per type.

    HELLO, MISSION, GT_OBJECTS, then per camera frame 4 TELEMETRY, 2 SCAN and 1 CAMERA, then END. The drone passes
    several objects. Every call gives the same content, apart from HELLO and the wall-clock times."""
    area = (-8.0, 8.0, -8.0, 8.0)
    world = FakeWorld(area, seed=3)
    z = world.hmax + 4.0
    route = lawnmower(area, 4.0, z)
    flight = CarrotFlight(route)
    width, height = 160, 120
    K = intrinsics_from_fov(width, height, 75.0)
    tmp = short_tmpdir("dgcs_mk")
    addr = f"unix:{tmp}/mk.sock"
    try:
        with Receiver(addr, record=path) as rx:
            tx = Sender(addr, name="fake_drone", camera_queue=n_camera)  # room for every frame: nothing is dropped
            assert tx.wait_connected(5.0)
            ground = float(np.median(world.ground))
            tx.send_mission(area, 0.25, route, z, name="small", ground_z=ground, z_range=(world.hmin, world.hmax))
            tx.send_gt_objects(world.gt_objects())
            for k in range(4 * n_camera):
                flight.step(0.05)
                t = (k + 1) * 0.05
                tx.send_telemetry(t, flight.p, flight.quat, flight.v, wp_index=flight.wp_index)
                if k % 2 == 0:
                    origin = flight.p + np.array([0.0, 0.0, -0.1])
                    points, valid = world.scan_grid(origin, flight.yaw)
                    tx.send_scan(t, points, valid, origin)
                if k % 4 == 0:
                    c, s = math.cos(flight.yaw), math.sin(flight.yaw)
                    R_yaw = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
                    cam = PinholeCamera(K, width, height, R_yaw @ C_BODY_TO_NADIR_CAM, flight.p + [0.0, 0.0, -0.08])
                    rgb, depth = world.render(cam)
                    tx.send_camera(t, rgb, K, cam.t, cam.quat, depth, frame_id=k // 4)
            tx.send_end("complete", t, flush_timeout=10.0)
            assert wait_for(lambda: rx.counts[P.END] == 1, 10.0)
            assert tx.stats()["dropped"] == 0
            tx.close()
            return dict(rx.counts)
    finally:
        world.close()
        rmtree(tmp)


def run_app(cfg):
    """Run a station to its end in this process; returns it and its exit code. It installs signal handlers, so the ones
    of the test runner are put back."""
    app = GCSApp(cfg)
    saved = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)}
    try:
        code = app.run()
    finally:
        for s, handler in saved.items():
            signal.signal(s, handler)
    return app, code
