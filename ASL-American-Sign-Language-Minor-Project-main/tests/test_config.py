from asl_translator.config import ASLConfig


def test_default_config():
    cfg = ASLConfig()
    assert cfg.smoothing.confidence_threshold == 92.0
    assert cfg.preprocessing.target_size == 64


def test_from_dict():
    raw = {"camera": {"device_index": 2}, "log_level": "DEBUG"}
    cfg = ASLConfig.from_dict(raw)
    assert cfg.camera.device_index == 2
    assert cfg.log_level == "DEBUG"