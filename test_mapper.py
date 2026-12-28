import unittest

import cv2 as cv
import numpy as np

from mapper import FilmColors, Wall, align, demo, example, levels, pattern


class Tests(unittest.TestCase):
    def test_perspective(self):
        size = (960, 540)
        image, target = pattern(size)
        src = np.float32([[0, 0], [959, 0], [959, 539], [0, 539]])
        dst = np.float32([[64, 42], [897, 9], [920, 502], [90, 516]])
        project = cv.getPerspectiveTransform(src, dst)
        photo = cv.warpPerspective(image, project, size)
        recovered = align(photo, size)
        pts = cv.perspectiveTransform(target[None], recovered @ project)
        self.assertLess(np.max(abs(pts[0] - target)), 2.0)

    def test_invalid_pattern(self):
        with self.assertRaises(ValueError):
            align(np.zeros((400, 640, 3), np.uint8), (640, 400))

    def test_mask(self):
        size = (640, 360)
        for mode in ("fill", "edges"):
            wall = Wall(size, example(size), mode)
            result = wall.draw(.5, *demo(.5))
            self.assertTrue(result.any())
            self.assertFalse(result[wall.mask == 0].any())
        with self.assertRaises(ValueError):
            Wall(size, [[[-1, 0], [0, 9], [40, 20]]], "fill")

    def test_cut(self):
        grid = np.zeros((27, 48, 3), np.uint8)
        movie = FilmColors([0, .04, .08], [grid, grid, grid+255])
        self.assertEqual(movie.cuts, [.08])
        self.assertLess(movie.sample(.079)[0].max(), .01)
        self.assertGreater(movie.sample(.08)[0].min(), .99)

    def test_bands(self):
        silence = np.zeros(16000, np.float32)
        self.assertFalse(levels(silence, 30, 30).any())
        silence[8000] = 1
        power = levels(silence, 30, 30)
        self.assertEqual(power.shape, (30, 12))
        self.assertTrue((power[15] > .8).all())
        self.assertFalse(power[:10].any())


if __name__ == "__main__":
    unittest.main()
