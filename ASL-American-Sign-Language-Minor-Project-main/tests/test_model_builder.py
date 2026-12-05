import pytest

tf = pytest.importorskip("tensorflow")

from asl_translator.training.model_builder import build_cnn


def test_build_cnn():
    model = build_cnn(num_classes=5, input_shape=(16, 16, 3))
    assert model.output_shape == (None, 5)