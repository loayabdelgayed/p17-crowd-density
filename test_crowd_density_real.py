import json
import os
import unittest

import cv2
import numpy as np

import crowd_density as cd

HERE = os.path.dirname(os.path.abspath(__file__))
IMAGE = os.path.join(HERE, "data", "real", "tawaf_night.jpg")
CAMERA = os.path.join(HERE, "data", "real", "tawaf_night_camera.json")
CALIB = os.path.join(HERE, "data", "real", "texture_calibration.json")


def load_real():
    image = cv2.imread(IMAGE)
    if image is None:
        raise unittest.SkipTest("real photograph not present")
    h, w = image.shape[:2]
    cam = cd.Camera.from_json(CAMERA).scaled(w, h)
    return image, cam


class TestCameraModel(unittest.TestCase):
    def test_from_json_reads_the_shipped_model(self):
        cam = cd.Camera.from_json(CAMERA)
        self.assertGreater(cam.ppm_near, cam.ppm_far)
        self.assertTrue(0.0 < cam.horizon_frac < 1.0)
        self.assertTrue(0.0 <= cam.band_top_frac < 1.0)

    def test_scaled_keeps_scale_ratios_but_tracks_size(self):
        cam = cd.Camera.from_json(CAMERA)
        small = cam.scaled(800, 512)
        self.assertEqual((small.width, small.height), (800, 512))
        self.assertAlmostEqual(small.ppm_near / small.ppm_far,
                               cam.ppm_near / cam.ppm_far, places=6)
        # a half-width image must not keep the old pixel scale
        self.assertAlmostEqual(small.ppm_near, cam.ppm_near * 512.0 / cam.height, places=6)

    def test_scale_decreases_with_depth(self):
        _, cam = load_real()
        top = cd.scale_px_per_m(0, cam=cam)
        bottom = cd.scale_px_per_m(cam.height - 1, cam=cam)
        self.assertGreater(bottom, top)


class TestTexturePath(unittest.TestCase):
    def test_edge_density_separates_smooth_sky_from_crowd(self):
        # Measured on the shipped photograph: the arcade sky above the walkway has
        # almost no edges, the crowd inside the band has a lot. (A synthetic
        # checkerboard is not used here because this OpenCV build segfaults in
        # cv2.Canny on that degenerate input.)
        image, _ = load_real()
        h, w = image.shape[:2]
        sky = cd.patch_edge_density(image, (60, 10, 200, 40))
        crowd = cd.patch_edge_density(image, (700, 600, 200, 120))
        self.assertGreater(crowd, sky)
        self.assertTrue(0.0 <= sky <= 1.0 and 0.0 <= crowd <= 1.0)
        self.assertLess(sky, 0.10)

    def test_same_pixel_patch_covers_less_ground_in_the_near_field(self):
        # The near field has more pixels per metre, so the same 140x100 window
        # covers fewer square metres there than it does further up the frame.
        _, cam = load_real()
        near = cd.patch_area_m2((700, 800, 140, 100), cam)
        far = cd.patch_area_m2((700, 500, 140, 100), cam)
        self.assertGreater(near, 0.0)
        self.assertLess(near, far)

    def test_calibration_fit_is_monotone_and_positive(self):
        image, cam = load_real()
        table = json.load(open(CALIB, encoding="utf-8"))
        fit = cd.calibrate_texture(image, cam, table)
        self.assertGreater(fit["a"], 0.0, "denser texture must mean more people")
        self.assertEqual(len(fit["rows"]), len(table["patches"]))
        for row in fit["rows"]:
            self.assertGreater(row["area_m2"], 0.0)
            self.assertGreater(row["pm2"], 0.0)
            self.assertTrue(0.0 < row["edge_density"] < 1.0)

    def test_texture_cells_cover_the_grid_and_respect_the_thresholds(self):
        image, cam = load_real()
        table = json.load(open(CALIB, encoding="utf-8"))
        fit = cd.calibrate_texture(image, cam, table)
        cells = cd.texture_cells(image, cam, fit, rows=3, cols=6)
        self.assertEqual(len(cells), 18)
        for cell in cells:
            self.assertGreaterEqual(cell.density_pm2, 0.0)
            self.assertAlmostEqual(cell.count, cell.density_pm2 * cell.area_m2, places=6)
            self.assertEqual(cell.label,
                             cd.classify_density(cell.density_pm2))
        # the sector grid must tile the walkway band without gaps in x
        row0 = sorted([c for c in cells if c.row == 0], key=lambda c: c.col)
        self.assertEqual(row0[0].x0, 0)
        self.assertEqual(row0[-1].x1, image.shape[1])


class TestRealPipeline(unittest.TestCase):
    def test_analyse_real_reports_both_counts_and_a_sector_table(self):
        image, cam = load_real()
        res = cd.analyse_real(image, cam, method="hog", other="log", rows=2, cols=3)
        self.assertGreaterEqual(res["detected"], 0)
        self.assertIn("other_detected", res)
        self.assertEqual(len(res["cells"]), 6)
        self.assertGreater(res["band_area_m2"], 0.0)
        self.assertTrue(0.0 <= res["label_agreement"] <= 1.0)

    def test_synthetic_pipeline_is_unchanged_by_the_camera_default(self):
        scene = cd.make_crowd_scene(60, seed=11)
        res = cd.analyse_frame(scene)
        self.assertGreater(res["detected"], 0)
        self.assertEqual(len(res["cells"]), 18)


if __name__ == "__main__":
    unittest.main()
