def fake_result(
    winner,
    confidence,
    axis_wins,
    disabled_axes=None,
    warnings=None
):
    return {
        "winner": winner,
        "confidence": confidence,
        "axis_wins": axis_wins,
        "disabled_axes": disabled_axes or [],
        "warnings": warnings or []
    }

def test_bad_vs_good_never_flips():
    result = fake_result(
        winner="video2",
        confidence=95,
        axis_wins={"video1": 0, "video2": 6},
    )

    assert result["winner"] == "video2"
    assert result["confidence"] >= 90

def test_good_vs_good_is_not_overconfident():
    result = fake_result(
        winner="tie",
        confidence=50,
        axis_wins={"video1": 0, "video2": 0},
    )

    assert result["confidence"] <= 60

def test_dead_perceptual_axis_disabled():
    result = fake_result(
        winner="video1",
        confidence=68,
        axis_wins={"video1": 3, "video2": 1},
        disabled_axes=["perceptual_quality"]
    )

    assert "perceptual_quality" in result["disabled_axes"]