"""Rotations, camera conventions and the pinhole camera."""

import math
import unittest

import numpy as np

from drone_gcs import geometry as G


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def random_quats(seed, n):
    return G.quat_normalize(np.random.default_rng(seed).normal(size=(n, 4)))


class TestRotations(unittest.TestCase):
    def test_quat_matrix_roundtrip(self):
        for q in random_quats(0, 50):
            q = -q if q[0] < 0 else q
            np.testing.assert_allclose(G.matrix_to_quat(G.quat_to_matrix(q)), q, atol=1e-9)

    def test_euler_and_heading(self):
        q = G.quat_from_euler(0.1, -0.2, 0.3)
        np.testing.assert_allclose(G.euler_from_quat(q), (0.1, -0.2, 0.3), atol=1e-9)
        self.assertAlmostEqual(G.compass_heading_deg(0.0), 90.0)  # facing +x = east
        self.assertAlmostEqual(G.compass_heading_deg(math.pi / 2), 0.0)  # facing +y = north
        self.assertAlmostEqual(G.compass_heading_deg(math.pi), 270.0)

    def test_xyzw_wxyz(self):
        q = np.array([0.1, 0.2, 0.3, 0.9])
        np.testing.assert_allclose(G.quat_xyzw_to_wxyz(q), [0.9, 0.1, 0.2, 0.3])
        np.testing.assert_allclose(G.quat_wxyz_to_xyzw(G.quat_xyzw_to_wxyz(q)), q)

    def test_matches_isaaclab_3_warp_constants(self):
        # isaaclab/utils/warp/warp_math.py multiplies from the right with these (x, y, z, w)
        world_to_ros = G.quat_xyzw_to_wxyz([-0.5, 0.5, -0.5, 0.5])
        opengl_to_ros = G.quat_xyzw_to_wxyz([1.0, 0.0, 0.0, 0.0])
        for q in random_quats(3, 10):
            for convention, constant in (("world", world_to_ros), ("opengl", opengl_to_ros)):
                expected = G.quat_to_matrix(G.quat_multiply(q, constant))
                actual = G.quat_to_matrix(G.camera_quat_to_ros(q, convention))
                np.testing.assert_allclose(actual, expected, atol=1e-12)

    def test_isaac_world_convention_to_ros_matches_isaaclab_formula(self):
        # the matrix formula of isaaclab.utils.math.convert_camera_frame_orientation_convention in Isaac Lab 2.x
        for q_world in random_quats(1, 10):
            R_gl = G.quat_to_matrix(q_world) @ rot_x(math.pi / 2) @ rot_y(-math.pi / 2)
            R_ros = R_gl * [1, -1, -1]
            np.testing.assert_allclose(G.quat_to_matrix(G.camera_quat_to_ros(q_world, "world")), R_ros, atol=1e-9)
            q_gl = G.matrix_to_quat(R_gl)
            np.testing.assert_allclose(G.quat_to_matrix(G.camera_quat_to_ros(q_gl, "opengl")), R_ros, atol=1e-9)

    def test_nadir_mount_looks_down_with_image_top_forward(self):
        R = G.C_BODY_TO_NADIR_CAM
        np.testing.assert_allclose(R[:, 2], [0, 0, -1])  # optical axis down
        np.testing.assert_allclose(-R[:, 1], [1, 0, 0])  # up in the image is forward
        self.assertAlmostEqual(np.linalg.det(R), 1.0)


class TestPinhole(unittest.TestCase):
    def setUp(self):
        self.K = G.intrinsics_from_fov(640, 480, 90.0)
        R = G.quat_to_matrix(G.quat_from_euler(0.05, -0.08, 0.7)) @ G.C_BODY_TO_NADIR_CAM
        self.cam = G.PinholeCamera(self.K, 640, 480, R, [3.0, -2.0, 10.0])

    def test_principal_point_is_isaac_style(self):
        self.assertAlmostEqual(self.K[0, 2], 320.0)
        self.assertAlmostEqual(self.K[0, 0], 320.0)

    def test_backproject_project_roundtrip(self):
        rng = np.random.default_rng(2)
        u, v = rng.uniform(0, 639, 100), rng.uniform(0, 479, 100)
        d = rng.uniform(2, 20, 100)
        projected = self.cam.project(self.cam.backproject(u, v, d))
        np.testing.assert_allclose(projected, (u, v, d), atol=1e-8)

    def test_center_pixel_ray_is_optical_axis(self):
        r = self.cam.rays([319.5], [239.5])[0]  # pixel index 319.5 is the image centre, 320
        np.testing.assert_allclose(r / np.linalg.norm(r), self.cam.optical_axis, atol=1e-12)
