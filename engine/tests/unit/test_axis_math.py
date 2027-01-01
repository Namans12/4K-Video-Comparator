import math

def axis_score(evidence, penalty, k):
    return evidence * math.exp(-penalty / k)

def test_penalty_does_not_zero_out():
    score = axis_score(evidence=50, penalty=80, k=30)
    assert score > 0

def test_penalty_monotonicity():
    s1 = axis_score(50, 10, 30)
    s2 = axis_score(50, 40, 30)
    assert s1 > s2
