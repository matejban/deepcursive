import numpy as np

from deepcursive.raster import rasterize, smooth_stroke


def _line(x0, y0, x1, y1, n=5):
    return np.stack([np.linspace(x0, x1, n), np.linspace(y0, y1, n)], axis=1).astype(np.float32)


def test_rasterize_size_and_ink_present():
    image = rasterize([_line(0, 0, 300, 100), _line(0, 100, 300, 0)], height=64)
    assert image.mode == "L"
    assert image.height == 64
    assert image.width > 64  # wider than tall, like the ink
    pixels = np.asarray(image)
    assert pixels.min() < 80  # ink drawn
    assert pixels[0, 0] == 255  # white background in the padding


def test_rasterize_respects_max_width():
    image = rasterize([_line(0, 0, 5000, 50)], height=64, max_width=256)
    assert image.size == (256, 64)
    assert np.asarray(image).min() < 128


def test_rasterize_empty_and_single_point():
    assert rasterize([], height=32).size == (32, 32)
    dot = rasterize([np.array([[5.0, 5.0]], dtype=np.float32)], height=32)
    assert np.asarray(dot).min() < 128


def test_smooth_stroke_keeps_endpoints_and_adds_points():
    stroke = np.array([[0, 0], [1, 1], [2, 0], [3, 1]], dtype=np.float32)
    smooth = smooth_stroke(stroke, subdivisions=4)
    assert len(smooth) == (len(stroke) - 1) * 4 + 1
    np.testing.assert_allclose(smooth[0], stroke[0])
    np.testing.assert_allclose(smooth[-1], stroke[-1])
    # passes through the original points
    np.testing.assert_allclose(smooth[4], stroke[1], atol=1e-9)
    short = np.array([[0, 0], [1, 1]], dtype=np.float32)
    assert smooth_stroke(short).shape == (2, 2)
