"""GUI get_config(): presets are honoured unless the user explicitly changed a checkbox."""
import pytest

gui = pytest.importorskip("video_comparator_gui")


class _Var:
    """Minimal tk.Variable stand-in with trace_add, like the real one."""

    def __init__(self, value):
        self._v = value
        self._cbs = []

    def get(self):
        return self._v

    def set(self, v):
        self._v = v
        for cb in list(self._cbs):
            cb("name", "", "write")

    def trace_add(self, mode, cb):
        assert mode == "write"
        self._cbs.append(cb)


def _gui(mode="default", **overrides):
    g = gui.VideoComparatorGUI.__new__(gui.VideoComparatorGUI)
    g.mode_var = _Var(mode)
    g.smart_sampling_var = _Var(True)
    g.video_alignment_var = _Var(True)
    g.neural_iqa_var = _Var(True)
    g.gpu_enabled_var = _Var(True)
    g.cache_enabled_var = _Var(True)
    g.same_source_var = _Var(False)
    g.generate_html_var = _Var(True)
    g.adaptive_sampling_var = _Var(True)
    g.precision_mode_var = _Var(True)
    g.pairs_var = _Var(30)
    g.apply_theme = lambda: None
    g._install_override_tracking()
    for name, value in overrides.items():
        getattr(g, name).set(value)
    return g


def test_ultra_fast_preset_keeps_smart_sampling_off_when_checkbox_untouched():
    """The unticked-by-preset value used to be overwritten by the checkbox default (True),
    so the fast comparator was unreachable from the preset."""
    cfg = _gui("ultra_fast").get_config()
    assert cfg.enable_smart_sampling is False
    assert cfg.enable_video_alignment is False
    assert cfg.enable_adaptive_sampling is False


def test_fast_preset_values_stand():
    cfg = _gui("fast").get_config()
    assert cfg.enable_video_alignment is False and cfg.enable_adaptive_sampling is False
    assert cfg.enable_smart_sampling is True


def test_explicit_checkbox_change_beats_the_preset():
    g = _gui("ultra_fast")
    g.smart_sampling_var.set(True)                    # user ticks it by hand
    cfg = g.get_config()
    assert cfg.enable_smart_sampling is True
    assert cfg.enable_video_alignment is False        # untouched options still follow the preset


def test_explicit_untick_beats_a_preset_that_enables_it():
    g = _gui("fast")
    g.gpu_enabled_var.set(False)
    assert g.get_config().enable_gpu is False


def test_default_mode_applies_every_checkbox():
    cfg = _gui("default", smart_sampling_var=False, precision_mode_var=False).get_config()
    assert cfg.enable_smart_sampling is False and cfg.precision_mode is False


def test_slider_sample_count_always_applies():
    g = _gui("ultra_fast")
    g.pairs_var.set(45)
    assert g.get_config().sample_count == 45


def test_choosing_a_preset_resets_earlier_overrides_without_counting_its_own_sets():
    g = _gui("default")
    g.smart_sampling_var.set(True)                    # explicit change in default mode
    assert "smart_sampling" in g._user_overrides
    g.mode_var.set("same_source")
    g._on_mode_change()
    # earlier override cleared; the preset's own programmatic sets are not "user" changes
    assert g._user_overrides == set()
    cfg = g.get_config()
    assert cfg.same_source_mode is True


def test_get_config_tolerates_stubs_without_override_tracking():
    g = _gui("ultra_fast")
    del g._user_overrides
    assert g.get_config().enable_smart_sampling is False


# ---------------------------------------------------------------- the preset selector itself
def test_every_card_value_is_a_mode_get_config_understands():
    values = [p[0] for p in gui.VideoComparatorGUI._MODE_PRESETS]
    assert values == ["ultra_fast", "fast", "default", "accurate", "same_source"]
    for v in values:
        assert gui.VideoComparatorGUI._preset_config(v) is not None


def test_accurate_is_more_thorough_than_the_default_not_less():
    acc = gui.VideoComparatorGUI._preset_config("accurate")
    dft = gui.VideoComparatorGUI._preset_config("default")
    assert acc.sample_count > dft.sample_count
    assert acc.samples_per_hour > dft.samples_per_hour and acc.max_samples >= dft.max_samples
    assert acc.min_samples > dft.min_samples


def test_choosing_a_preset_moves_the_sample_slider_to_the_preset_value():
    g = _gui("accurate")
    g.pairs_var.set(30)
    g._on_mode_change()
    assert g.pairs_var.get() == 60
    g.mode_var.set("default")
    g._on_mode_change()
    assert g.pairs_var.get() == 30
    g.mode_var.set("same_source")
    g._on_mode_change()
    assert g.pairs_var.get() == 40 and g.same_source_var.get() is True
    assert g.get_config().sample_count == 40            # the slider (now showing the preset's value) is what applies
