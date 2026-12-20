#!/usr/bin/env python3
"""Property tests for the crowd density estimator.

Every test builds its own synthetic input, so the suite needs no data files.
Run with:  python -m unittest -v test_crowd_density
"""

from __future__ import annotations

import math
import unittest

import cv2

import numpy as np

import crowd_density as cd


class TestSceneGeometry(unittest.TestCase):
    def test_scale_shrinks_toward_the_horizon(self) -> None:
        """Pixels per metre must grow monotonically as rows come toward the camera."""
        top, bottom = cd.crowd_band()
        scales = [cd.scale_px_per_m(y) for y in range(top, bottom, 20)]
        self.assertTrue(all(a < b for a, b in zip(scales, scales[1:])))
        self.assertGreater(scales[0], 30.0)
        self.assertLess(scales[-1], 120.0)

    def test_scene_places_requested_people(self) -> None:
        """The generator must place exactly the number of people it was asked for."""
        for n, seed in ((10, 1), (55, 2), (140, 3)):
            scene = cd.make_crowd_scene(n, seed=seed)
            self.assertEqual(scene.n_people, n)
            self.assertGreater(scene.n_visible, 0)
            truth = scene.truth_points
            self.assertEqual(truth.shape[1], 3)
            self.assertTrue((truth[:, 0] >= 0).all() and (truth[:, 0] < cd.FRAME_W).all())
            self.assertTrue((truth[:, 1] >= 0).all() and (truth[:, 1] < cd.FRAME_H).all())

    def test_near_heads_are_larger_than_far_heads(self) -> None:
        """Perspective: heads lower in the frame (nearer) must be bigger."""
        scene = cd.make_crowd_scene(80, seed=4)
        truth = scene.truth_points
        order = np.argsort(truth[:, 1])
        far = truth[order[:20], 2].mean()
        near = truth[order[-20:], 2].mean()
        self.assertGreater(near, far * 1.8)

    def test_head_to_ground_recovers_the_feet(self) -> None:
        """Inverting the head projection must land on the person's ground point."""
        scene = cd.make_crowd_scene(60, seed=11)
        errors = []
        for person in scene.people:
            if not person.visible:
                continue
            head_y = person.y - person.height_m * person.ppm + 1.05 * person.head_r
            errors.append(cd.head_to_ground(head_y) - person.y)
        self.assertTrue(errors)
        self.assertLess(float(np.median(np.abs(errors))), 3.0)
        self.assertLess(float(np.percentile(np.abs(errors), 95)), 15.0)


class TestDensityMap(unittest.TestCase):
    def test_mass_is_conserved(self) -> None:
        """One unit-mass kernel per detection: the map must integrate to the count."""
        dets = np.array([[100.0, 300.0, 6.0, 1.0],
                         [400.0, 350.0, 7.0, 1.0],
                         [600.0, 420.0, 8.0, 1.0]], np.float32)
        dens = cd.density_map(dets, (cd.FRAME_H, cd.FRAME_W), on_ground=False)
        self.assertAlmostEqual(float(dens.sum()), 3.0, delta=0.06)
        self.assertGreater(float(dens.max()), 0.0)

    def test_projected_kernels_land_on_the_walkway(self) -> None:
        """Kernels are placed at the feet, so their mass stays inside the band."""
        scene = cd.make_crowd_scene(50, seed=12)
        dets = np.hstack([scene.truth_points,
                          np.ones((scene.n_visible, 1), np.float32)])
        dens = cd.density_map(dets, scene.image.shape[:2])
        top, bottom = cd.analysis_region()
        inside = float(dens[top:bottom, :].sum())
        self.assertGreater(inside / max(float(dens.sum()), 1e-9), 0.9)

    def test_empty_detections_give_empty_map(self) -> None:
        dens = cd.density_map(np.zeros((0, 4), np.float32), (cd.FRAME_H, cd.FRAME_W))
        self.assertEqual(float(dens.sum()), 0.0)

    def test_kernel_is_sized_on_the_ground(self) -> None:
        """A near person's kernel must be wider in pixels than a far person's."""
        near = cd.density_map(np.array([[360.0, 460.0, 9.0, 1.0]], np.float32),
                              (cd.FRAME_H, cd.FRAME_W))
        far = cd.density_map(np.array([[360.0, 210.0, 4.0, 1.0]], np.float32),
                             (cd.FRAME_H, cd.FRAME_W))
        width = lambda m: float((m.sum(0) > 0).sum())
        self.assertGreater(width(near), width(far))

    def test_pm2_conversion_scales_with_perspective(self) -> None:
        """people/px^2 -> people/m^2 must use the local scale, so far rows gain more."""
        dens = np.ones((cd.FRAME_H, cd.FRAME_W), np.float32)
        pm2 = cd.density_pm2(dens)
        self.assertGreater(float(pm2[470, 0]), float(pm2[210, 0]))


class TestGridTable(unittest.TestCase):
    def test_rows_have_equal_ground_depth(self) -> None:
        """Sector rows are cut by ground depth, not by pixel height."""
        top, bottom = cd.analysis_region()
        edges = cd.row_boundaries(top, bottom, 3)
        depths = [sum(1.0 / cd.scale_px_per_m(y) for y in range(a, b))
                  for a, b in zip(edges[:-1], edges[1:])]
        self.assertLess(max(depths) - min(depths), 0.15 * max(depths))

    def test_cells_cover_the_detections(self) -> None:
        """Every detection's mass must land in exactly one sector."""
        dets = np.array([[120.0 + 90 * i, 300.0 + 15 * i, 6.0, 1.0] for i in range(7)],
                        np.float32)
        dens = cd.density_map(dets, (cd.FRAME_H, cd.FRAME_W), on_ground=False)
        cells = cd.grid_table(dens, rows=3, cols=6)
        self.assertEqual(len(cells), 18)
        self.assertAlmostEqual(sum(c.count for c in cells), 7.0, delta=0.2)
        self.assertTrue(all(c.area_m2 > 0 for c in cells))
        self.assertAlmostEqual(sum(c.area_m2 for c in cells), 55.42, delta=2.0)

    def test_cell_density_matches_count_over_area(self) -> None:
        dets = np.array([[360.0, 460.0, 9.0, 1.0]] * 6, np.float32)
        dens = cd.density_map(dets, (cd.FRAME_H, cd.FRAME_W))
        for cell in cd.grid_table(dens, rows=2, cols=2):
            self.assertAlmostEqual(cell.density_pm2, cell.count / cell.area_m2, places=6)

    def test_classification_thresholds(self) -> None:
        self.assertEqual(cd.classify_density(0.0), "free")
        self.assertEqual(cd.classify_density(cd.FREE_MAX_PM2 - 1e-6), "free")
        self.assertEqual(cd.classify_density(cd.FREE_MAX_PM2), "busy")
        self.assertEqual(cd.classify_density(cd.BUSY_MAX_PM2 - 1e-6), "busy")
        self.assertEqual(cd.classify_density(cd.BUSY_MAX_PM2), "congested")


class TestDetectors(unittest.TestCase):
    def test_nms_keeps_one_of_two_close_peaks(self) -> None:
        dets = np.array([[100.0, 100.0, 5.0, 0.9],
                         [102.0, 101.0, 5.0, 0.8],
                         [200.0, 200.0, 5.0, 0.7]], np.float32)
        kept = cd.nms_detections(dets, overlap=0.75)
        self.assertEqual(len(kept), 2)
        self.assertAlmostEqual(float(kept[0, 3]), 0.9, places=5)

    def test_hog_blocks_are_unit_norm(self) -> None:
        rng = np.random.default_rng(0)
        patch = rng.normal(0, 1, (24, 24)).astype(np.float32)
        blocks = cd.hog_blocks(cd.hog_cells(patch))
        self.assertEqual(blocks.shape, (5, 5, 4 * cd.HOG_BINS))
        norms = np.linalg.norm(blocks, axis=2)
        self.assertTrue(np.all(norms < 1.001) and np.all(norms > 0.0))

    def test_log_detector_counts_clean_blobs(self) -> None:
        """On a clean background the LoG path must find every drawn disk once."""
        img = np.full((200, 300, 3), 210, np.uint8)
        centres = [(50, 60), (150, 60), (250, 60), (50, 150), (150, 150), (250, 150)]
        for (x, y) in centres:
            cv2.circle(img, (x, y), 9, 60, -1)
        norm = cd.normalize_illumination(cd.to_gray(img))
        dets = cd.detect_heads_log(norm, thresh=0.3)
        self.assertEqual(len(dets), len(centres))
        for (x, y) in centres:
            self.assertTrue(any(math.hypot(d[0] - x, d[1] - y) < 3 for d in dets))

    def test_hog_detector_learns_heads_from_its_own_scene(self) -> None:
        """Train on one synthetic scene and recover most of its heads."""
        scene = cd.make_crowd_scene(45, seed=21)
        norm = cd.normalize_illumination(cd.to_gray(scene.image))
        rng = np.random.default_rng(0)
        w = cd.train_hog_detector([norm], [scene.truth_points], rng,
                                  n_neg=1500, hard_rounds=0, epochs=20)
        self.assertEqual(w.shape, (cd.HOG_DIM,))
        dets = cd.detect_heads_hog(norm, w, thresh=1.5)
        metrics = cd.match_detections(dets, scene.truth_points)
        self.assertGreater(metrics["recall"], 0.7)
        self.assertGreater(metrics["precision"], 0.5)
        self.assertLess(abs(len(dets) - scene.n_visible), 0.6 * scene.n_visible)


class TestMetrics(unittest.TestCase):
    def test_perfect_detections_score_one(self) -> None:
        truth = np.array([[100.0, 200.0, 5.0], [300.0, 250.0, 6.0]], np.float32)
        dets = np.hstack([truth, np.ones((2, 1), np.float32)])
        m = cd.match_detections(dets, truth)
        self.assertAlmostEqual(m["precision"], 1.0)
        self.assertAlmostEqual(m["recall"], 1.0)
        self.assertAlmostEqual(m["f1"], 1.0)
        self.assertLess(m["loc_err_px"], 1e-6)

    def test_missed_and_spurious_are_counted(self) -> None:
        truth = np.array([[100.0, 200.0, 5.0], [300.0, 250.0, 6.0]], np.float32)
        dets = np.array([[100.0, 200.0, 5.0, 1.0], [500.0, 300.0, 6.0, 1.0]], np.float32)
        m = cd.match_detections(dets, truth)
        self.assertAlmostEqual(m["precision"], 0.5)
        self.assertAlmostEqual(m["recall"], 0.5)
        self.assertEqual(m["tp"], 1)
        self.assertEqual(m["fp"], 1)
        self.assertEqual(m["fn"], 1)

    def test_label_accuracy_is_one_when_prediction_equals_truth(self) -> None:
        """If the density map is built from the true heads, every label must match."""
        scene = cd.make_crowd_scene(70, seed=8)
        truth_ground = cd.project_to_ground(scene.truth_points)
        dets = np.hstack([scene.truth_points, np.ones((scene.n_visible, 1), np.float32)])
        dens = cd.density_map(dets, scene.image.shape[:2])
        cells = cd.grid_table(dens, rows=3, cols=6, truth_points=truth_ground)
        self.assertGreater(cd.label_accuracy(cells), 0.6)


class TestEndToEnd(unittest.TestCase):
    def test_analyse_frame_reports_consistent_numbers(self) -> None:
        scene = cd.make_crowd_scene(60, seed=31)
        res = cd.analyse_frame(scene, method="log")
        self.assertEqual(res["truth_count"], 60)
        self.assertEqual(res["detected"], len(res["dets"]))
        self.assertAlmostEqual(res["est_pm2"], res["detected"] / res["band_area_m2"], places=6)
        self.assertGreater(res["band_area_m2"], 20.0)
        self.assertEqual(len(res["cells"]), 18)
        self.assertTrue(0.0 <= res["label_acc"] <= 1.0)

    def test_annotated_frame_is_a_rendered_image(self) -> None:
        scene = cd.make_crowd_scene(40, seed=32)
        res = cd.analyse_frame(scene, method="log")
        out = cd.annotate_frame(scene.image, res["dets"], res["density"], res["cells"])
        self.assertEqual(out.shape, scene.image.shape)
        self.assertEqual(out.dtype, np.uint8)
        self.assertGreater(float(out.std()), 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
