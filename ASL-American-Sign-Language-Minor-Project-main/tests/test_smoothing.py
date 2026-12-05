from asl_translator.smoothing import TemporalSmoother, ConfidenceGate


def test_smoother_majority():
    s = TemporalSmoother(window_size=5, min_stable_frames=3)
    for _ in range(4):
        s.update("A")
    s.update("B")
    assert s.update("A") == "A"


def test_confidence_gate():
    g = ConfidenceGate(90.0)
    assert g.passes(95.0)
    assert not g.passes(80.0)