# Copyright (c) 2026 Hector Lugo
# SPDX-License-Identifier: MIT

"""Send the state of Isaac Lab 3.0 robots and sensors over the link.

Isaac Lab, torch and warp are never imported: the objects are only read. Isaac Lab stores quaternions as (x, y, z, w),
the link as (w, x, y, z).

    stream = IsaacLabStreamer(Sender(name="isaac"), origin=env.scene.env_origins[0])
    stream.mission(area=(-20, 20, -20, 20), resolution=0.25, planned_path=path, survey_altitude=8.0)
    stream.telemetry(t, robot)  # after every env.step
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np

from .geometry import camera_quat_to_ros, quat_xyzw_to_wxyz
from .link import Sender, area_dict, never_raises
from .protocol import is_proxy_array, to_numpy


def row(x: Any, i: int) -> np.ndarray:
    """Row ``i`` of an Isaac Lab array. A torch tensor is indexed first, so only that row leaves the GPU."""
    if is_proxy_array(x):
        x = x.torch
    if hasattr(x, "detach"):
        return to_numpy(x[i])
    return to_numpy(x)[i]


def _async_capture(data: Any) -> dict | None:
    """Pose, intrinsics and frame number that belong to the image when OVRTX renders asynchronously. The image is then
    one capture old, and the live pose does not fit it."""
    info = getattr(data, "info", None)
    rgb_info = info.get("rgb") if isinstance(info, dict) else None
    capture = rgb_info.get("capture") if isinstance(rgb_info, dict) else None
    return capture if isinstance(capture, dict) and capture else None


class IsaacLabStreamer:
    """Reads one environment of Isaac Lab and calls ``Sender.send_*``. Its methods never raise either.

    ``origin`` is the environment's origin in the world. It is subtracted from everything read from Isaac Lab, so the
    station works in the frame of the environment. Positions passed in are in that frame too, unless ``world=True``."""

    def __init__(self, sender: Sender, env_id: int = 0, origin: Any = None, jpeg: bool = False):
        self.sender = sender
        self.env_id = env_id  # also the drone_id on the link
        self.origin = np.zeros(3) if origin is None else np.asarray(to_numpy(origin), dtype=np.float64)
        self.jpeg = jpeg
        self._last_frame: int | None = None

    def _fail(self, what: str, e: Exception) -> bool:
        return self.sender._fail(f"IsaacLabStreamer.{what}", e)

    def _local(self, pos: Any) -> np.ndarray:
        return np.asarray(to_numpy(pos), dtype=np.float64) - self.origin

    def _local_object(self, obj: dict | tuple) -> dict | tuple:
        if isinstance(obj, dict):
            return {**obj, "pos": self._local(obj["pos"]).tolist()}
        return obj[0], self._local(obj[1]).tolist()

    @never_raises
    def mission(
        self,
        area: Any,
        resolution: float,
        planned_path: Any = None,
        survey_altitude: float | None = None,
        *,
        world: bool = False,
        **kw: Any,
    ) -> bool:
        """Announce the survey, with the arguments of :meth:`Sender.send_mission`."""
        if world:
            ox, oy, oz = self.origin
            a = area_dict(area)
            area = (a["x_min"] - ox, a["x_max"] - ox, a["y_min"] - oy, a["y_max"] - oy)
            if planned_path is not None:
                path = np.asarray(to_numpy(planned_path), dtype=np.float64)
                planned_path = path - self.origin[: path.shape[1]]
            if survey_altitude is not None:
                survey_altitude = float(survey_altitude) - oz
            if kw.get("ground_z") is not None:
                kw["ground_z"] = float(kw["ground_z"]) - oz
            if kw.get("z_range") is not None:
                kw["z_range"] = [float(z) - oz for z in to_numpy(kw["z_range"])]
        return self.sender.send_mission(area, resolution, planned_path, survey_altitude, drone_id=self.env_id, **kw)

    @never_raises
    def telemetry(self, t: float, robot: Any, wp_index: int | None = None, carrot: Any = None, **extra: Any) -> bool:
        """Root state of ``robot``. ``carrot`` (the point it follows) is in the world frame, like the robot."""
        d, i = robot.data, self.env_id
        return self.sender.send_telemetry(
            t,
            self._local(row(d.root_pos_w, i)),
            quat_xyzw_to_wxyz(row(d.root_quat_w, i)),
            row(d.root_lin_vel_w, i),
            ang_vel=row(d.root_ang_vel_w, i),
            wp_index=wp_index,
            carrot=None if carrot is None else self._local(carrot),
            drone_id=i,
            **extra,
        )

    @never_raises
    def scan(self, t: float, ray_caster: Any, **extra: Any) -> bool:
        """Hits of a ``RayCaster`` and the position of the sensor."""
        d, i = ray_caster.data, self.env_id
        hits = np.asarray(row(d.ray_hits_w, i), dtype=np.float32) - self.origin.astype(np.float32)
        return self.sender.send_scan(t, hits, origin=self._local(row(d.pos_w, i)), drone_id=i, **extra)

    @never_raises
    def camera(self, t: float, camera: Any, force: bool = False, **extra: Any) -> bool:
        """Send the image if it is a new capture, so it can be called every step. ``False`` if nothing was sent.

        The station would count a repeated image as another sighting. ``force`` sends it all the same."""
        d, i = camera.data, self.env_id  # reading .data makes Isaac Lab update an outdated camera
        capture = _async_capture(d)
        counter = getattr(camera, "frame", None) if capture is None else capture.get("frame")
        if counter is not None:
            frame_id = int(row(counter, i))
            if frame_id == self._last_frame and not force:
                return False
        else:
            frame_id = 0 if self._last_frame is None else self._last_frame + 1
        self._last_frame = frame_id
        if capture is not None and all(k in capture for k in ("pos_w", "quat_w_world", "intrinsic_matrices")):
            K, pos = capture["intrinsic_matrices"], capture["pos_w"]
            quat = camera_quat_to_ros(quat_xyzw_to_wxyz(row(capture["quat_w_world"], i)), "world")
        else:
            K, pos = d.intrinsic_matrices, d.pos_w
            quat = quat_xyzw_to_wxyz(row(d.quat_w_ros, i))
        depth = None
        if "distance_to_image_plane" in d.output:
            depth = row(d.output["distance_to_image_plane"], i)
        return self.sender.send_camera(
            t,
            row(d.output["rgb"], i),
            row(K, i),
            self._local(row(pos, i)),
            quat,
            depth=depth,
            jpeg=self.jpeg,
            frame_id=frame_id,
            drone_id=i,
            **extra,
        )

    @never_raises
    def gt_objects(self, objects: Iterable[dict | tuple], *, world: bool = False) -> bool:
        """Ground truth for the evaluation: ``{"class", "pos"}`` or ``(class, pos)`` per object."""
        if world:
            objects = [self._local_object(obj) for obj in objects]
        return self.sender.send_gt_objects(objects, drone_id=self.env_id)

    @never_raises
    def gt_terrain(self, heights: Any, x_min: float, y_min: float, resolution: float, *, world: bool = False) -> bool:
        """True terrain height (ny, nx) for the evaluation."""
        if world:
            ox, oy, oz = self.origin
            heights = np.asarray(to_numpy(heights), dtype=np.float32) - np.float32(oz)
            x_min, y_min = float(x_min) - ox, float(y_min) - oy
        return self.sender.send_gt_terrain(heights, x_min, y_min, resolution, drone_id=self.env_id)

    def end(self, reason: str = "complete", t: float | None = None, **kw: Any) -> bool:
        """End of the mission, with the arguments of :meth:`Sender.send_end`."""
        return self.sender.send_end(reason, t, **kw)
