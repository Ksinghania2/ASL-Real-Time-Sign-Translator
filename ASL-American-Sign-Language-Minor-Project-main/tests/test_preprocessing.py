import pytest

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")

from asl_translator.preprocessing import prepare_tensor, compute_roi_box


def test_compute_roi_box():
    box = compute_roi_box((480, 640, 3), 260, 0.55, 0.15)
    assert box[2] - box[0] <= 260
    assert box[3] - box[1] <= 260


def test_prepare_tensor_shape():
    import numpy as np
    roi = np.zeros((100, 100, 3), dtype="uint8")
    t = prepare_tensor(roi, target_size=32, normalize_pixels=True)
    assert t.shape == (1, 32, 32, 3)
    assert t.dtype.name.startswith("float")