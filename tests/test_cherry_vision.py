import unittest
from types import SimpleNamespace

import numpy as np

from robotcode.cherry_vision import CherryMap, CherryView, find_cherries


class TestCherryVision(unittest.TestCase):
    RADIUS = 0.0075

    def _scene(self):
        height, width = 480, 640
        fx = fy = 600.0
        cx, cy = 320.0, 240.0

        v, u = np.indices((height, width), dtype=float)
        rays = np.stack((
            (u - cx) / fx,
            -(v - cy) / fy,
            -np.ones_like(u),
        ), axis=-1)

        ray_sq = np.einsum("ijk,ijk->ij", rays, rays)
        ray_unit = rays / np.sqrt(ray_sq)[..., None]

        centres = np.array([
            [-0.0065, 0.035, -0.550],
            [0.0065, 0.035, -0.558],
            [-0.075, -0.025, -0.540],
            [0.090, -0.025, -0.660],
            [0.065, 0.020, -0.600],
            [-0.035, -0.065, -0.650],
        ])

        ripeness = [
            "ripe",
            "ripe",
            "turning",
            "turning",
            "green",
            "green",
        ]

        colours = {
            "ripe": np.array([0.78, 0.05, 0.06]),
            "turning": np.array([0.93, 0.55, 0.08]),
            "green": np.array([0.55, 0.75, 0.20]),
        }

        depth = np.full((height, width), 0.90, dtype=float)
        background_light = 0.55 + 0.40 * u / width
        rgb = background_light[..., None] * np.array([0.36, 0.25, 0.16])

        sun = np.array([-0.4, 0.7, 0.6])
        sun /= np.linalg.norm(sun)

        for centre, colour in zip(centres, ripeness):
            projection = np.einsum("ijk,k->ij", rays, centre)
            constant = centre @ centre - self.RADIUS ** 2
            discriminant = projection ** 2 - ray_sq * constant

            distance = (
                projection - np.sqrt(np.maximum(discriminant, 0))
            ) / ray_sq

            visible = (
                (discriminant >= 0)
                & (distance > 0)
                & (distance < depth)
            )

            surface = rays[visible] * distance[visible, None]
            normals = (surface - centre) / self.RADIUS

            sunlight = np.maximum(normals @ sun, 0)
            headlight = np.maximum(
                np.einsum("ij,ij->i", normals, -ray_unit[visible]),
                0,
            )

            light = 0.35 + 0.35 * sunlight + 0.30 * headlight

            depth[visible] = distance[visible]
            rgb[visible] = light[:, None] * colours[colour]

        target = centres[4]
        leaf_depth = 0.565
        leaf_x = rays[..., 0] * leaf_depth
        leaf_y = rays[..., 1] * leaf_depth

        edge_x = target[0] * leaf_depth / -target[2]
        edge_y = target[1] * leaf_depth / -target[2]

        leaf = (
            (leaf_x >= edge_x)
            & (leaf_x <= edge_x + 0.018)
            & (np.abs(leaf_y - edge_y) <= 0.014)
            & (leaf_depth < depth)
        )

        depth[leaf] = leaf_depth
        rgb[leaf] = np.array([0.06, 0.26, 0.09]) * 0.75

        rng = np.random.default_rng(42)

        rgb = np.clip(
            np.rint(rgb * 255 + rng.normal(0, 2, rgb.shape)),
            0,
            255,
        ).astype(np.uint8)

        depth += rng.normal(0, 0.002 * depth ** 2)
        depth = depth.astype(np.float32)

        frame = SimpleNamespace(
            rgb=rgb,
            depth=depth,
            fx=fx,
            fy=fy,
            cx=cx,
            cy=cy,
        )

        cam_pos = np.array([0.08, -0.03, 1.10])

        cam_rot = np.array([
            [0.0, 0.0, -1.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ])

        expected = centres @ cam_rot.T + cam_pos

        return frame, cam_pos, cam_rot, expected, ripeness

    def test_six_cherries(self):
        frame, cam_pos, cam_rot, expected, ripeness = self._scene()

        views = find_cherries(
            frame,
            cam_pos,
            cam_rot,
            radius=self.RADIUS,
        )

        self.assertEqual(len(views), 6)

        positions = np.array([view.position for view in views])

        distances = np.linalg.norm(
            expected[:, None, :] - positions[None, :, :],
            axis=2,
        )

        matches = np.argmin(distances, axis=1)

        self.assertEqual(len(set(matches.tolist())), 6)

        for index, match in enumerate(matches):
            with self.subTest(cherry=index):
                view = views[match]

                self.assertEqual(view.ripeness, ripeness[index])
                self.assertLess(distances[index, match], 0.0025)
                self.assertGreaterEqual(view.pixels, 25)
                self.assertLessEqual(view.fit_error, 0.0025)

    def test_map_weighted_merge_and_vote(self):
        cherry_map = CherryMap()

        first = np.array([0.50, 0.10, 1.20])
        second = first + np.array([0.004, 0.0, 0.0])
        other = first + np.array([0.030, 0.0, 0.0])

        cherry_map.add([
            CherryView("turning", first, 100, 0.001),
            CherryView("green", other, 80, 0.001),
        ])

        cherry_map.add([
            CherryView("ripe", second, 300, 0.001),
        ])

        self.assertEqual(len(cherry_map.entries), 2)
        self.assertEqual(len(cherry_map.ripe()), 1)

        entry = cherry_map.ripe()[0]

        self.assertEqual(entry.pixels, 400)
        self.assertEqual(entry.ripeness, "ripe")
        self.assertFalse(entry.done)

        np.testing.assert_allclose(
            entry.position,
            (first * 100 + second * 300) / 400,
        )

        np.testing.assert_allclose(
            cherry_map.others(entry),
            other.reshape(1, 3),
        )

        moved = entry.position + np.array([0.0, 0.002, 0.0])
        cherry_map.move(entry, moved)

        np.testing.assert_allclose(entry.position, moved)

        cherry_map.mark_done(entry)

        self.assertTrue(entry.done)
        self.assertEqual(cherry_map.ripe(), [])
        self.assertEqual(
            cherry_map.others(cherry_map.entries[1]).shape,
            (0, 3),
        )

        cherry_map.clear()

        self.assertEqual(cherry_map.entries, [])
        self.assertEqual(cherry_map.ripe(), [])


if __name__ == "__main__":
    unittest.main()
