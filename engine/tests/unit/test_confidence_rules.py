def apply_resolution_dampening(confidence, res1, res2):
    if res1 != res2:
        confidence *= 0.85
    return max(confidence, 50)

def test_resolution_dampening():
    conf = apply_resolution_dampening(83, 3840, 1920)
    assert 70.4 <= conf <= 70.6

