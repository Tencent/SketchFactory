import unittest

try:
    import numpy as np
    from sketch_factory.generator import _draw_sine, _poly
except ImportError as exc:
    raise unittest.SkipTest(f"Optional test dependencies are not installed: {exc}")


class GeneratorTests(unittest.TestCase):
    def test_poly_shape(self):
        points = _poly([10, 20, 30, 40])
        self.assertEqual(
            points.tolist(), [[10, 20], [40, 20], [40, 60], [10, 60]]
        )

    def test_sine_wave_changes_canvas(self):
        canvas = np.zeros((100, 200), dtype=np.uint8)
        _draw_sine(canvas, [10, 20, 150, 20])
        self.assertGreater(int(canvas.sum()), 0)
