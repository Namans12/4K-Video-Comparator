"""
Quick end-to-end check of Dolby Vision PROFILE handling: does the app classify profile 5 / 8.1 /
8.4 (and a container-signalled profile 7) correctly, tell 8.1 from 8.4, notice a file that claims
Dolby Vision but has no RPU, and reward genuine DV only when the pixels do not argue against it?

Small clips (640x360, 3 s) so it runs in a few minutes.  The base layer is the same HDR10 stream for
every clip, so the profiles differ ONLY in their Dolby Vision metadata; "heavy" is the same content
at CRF 40.  Profile 7 cannot be generated (dovi_tool only converts 7 -> 8.1; a real profile-7 file
needs a second enhancement-layer stream), so that clip is *signalled* as profile 7 in the container
around a single-layer stream - it tests how the app handles container/bitstream disagreement, not
real dual-layer playback.

    set VC_RUN_E2E=1
    conda run -n cv --no-capture-output python -m pytest tests/e2e/test_dv_profiles.py -q -rA
"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path
from typing import Dict, Optional

import pytest

import e2e_support as es
from e2e_support import _skip_reason
from hdr_format_support import clip_root, hgen, skip_reason

pytestmark = pytest.mark.e2e

W, H, SECONDS = 640, 360, 3.0
FPS = 24000 / 1001

if not os.environ.get("VC_E2E_WORK_DIR") and not os.environ.get("VC_E2E_CLIP_DIR"):
    os.environ["VC_E2E_WORK_DIR"] = str(clip_root() / "dv_profile_runs")

_CLIPS: Dict[str, Path] = {}


def _build_dv(g, base: Path, nframes: int, work: Path, out: Path, *, rpu_profile: str, box_profile: int,
              compat_id: int, el: bool = False, strip: bool = False) -> None:
    """Inject a generated RPU into ``base`` and wrap it with a DV configuration record."""
    dovi = g.find_tool("dovi_tool")
    cfg, rpu = work / "dv_cfg.json", work / f"rpu_{rpu_profile}.bin"
    if not rpu.exists():
        g.write_dv_config(cfg, nframes)
        g._run([dovi, "generate", "-j", cfg, "-p", rpu_profile, "-o", rpu], what=f"dovi_tool generate {rpu_profile}")
    dv_hevc = work / f"{out.stem}.dv.hevc"
    g._run([dovi, "inject-rpu", "-i", base, "--rpu-in", rpu, "-o", dv_hevc], what="inject-rpu")
    src = dv_hevc
    if strip:
        src = work / f"{out.stem}.stripped.hevc"
        g._run([dovi, "remove", dv_hevc, "-o", src], what="dovi_tool remove")
    plain, with_box = work / f"{out.stem}.plain.mp4", work / f"{out.stem}.dv.mp4"
    g.mux(src, plain, "mp4", ["-tag:v", "hvc1"])
    g.mp4_add_dv_config(plain, with_box, g.dv_config_box(box_profile, g.dv_level(W, H, FPS), compat_id=compat_id,
                                                         rpu=True, el=el, bl=True))
    g._run([g.mtc().find_ffmpeg(), "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-i", str(with_box),
            "-c", "copy", "-f", "matroska", str(out)], what="mp4->mkv")
    for f in (dv_hevc, plain, with_box):
        f.unlink(missing_ok=True)


@pytest.fixture(scope="session")
def clips() -> Dict[str, Path]:
    reason = skip_reason()
    if reason:
        pytest.skip(reason)
    if _CLIPS:
        return _CLIPS
    g = hgen()
    root = clip_root() / "dv_profiles"
    work = root / "work"
    work.mkdir(parents=True, exist_ok=True)
    marker = root / "built.ok"
    names = ["hdr10_ref", "hdr10_heavy", "dv81_ref", "dv81_heavy", "dv84_ref", "dv5_ref", "dv7_signalled",
             "dv81_stripped"]
    if not marker.exists():
        base_ref, base_heavy = work / "base_ref.hevc", work / "base_heavy.hevc"
        g.encode_base(base_ref, W, H, SECONDS, crf=20, quick=True)
        g.encode_base(base_heavy, W, H, SECONDS, crf=40, quick=True)
        n = g.count_packets(base_ref)
        g.mux(base_ref, root / "hdr10_ref.mkv")
        g.mux(base_heavy, root / "hdr10_heavy.mkv")
        _build_dv(g, base_ref, n, work, root / "dv81_ref.mkv", rpu_profile="8.1", box_profile=8, compat_id=1)
        _build_dv(g, base_heavy, n, work, root / "dv81_heavy.mkv", rpu_profile="8.1", box_profile=8, compat_id=1)
        _build_dv(g, base_ref, n, work, root / "dv84_ref.mkv", rpu_profile="8.4", box_profile=8, compat_id=4)
        _build_dv(g, base_ref, n, work, root / "dv5_ref.mkv", rpu_profile="5", box_profile=5, compat_id=0)
        # container says profile 7 (dual layer, MEL/FEL base compat id 6, EL present); the stream is single layer
        _build_dv(g, base_ref, n, work, root / "dv7_signalled.mkv", rpu_profile="8.1", box_profile=7, compat_id=6,
                  el=True)
        _build_dv(g, base_ref, n, work, root / "dv81_stripped.mkv", rpu_profile="8.1", box_profile=8, compat_id=1,
                  strip=True)
        marker.write_text("ok")
    for name in names:
        _CLIPS[name] = root / f"{name}.mkv"
    return _CLIPS


def _inspect(path: Path):
    from dolby_vision_analyzer import DolbyVisionAnalyzer
    a = DolbyVisionAnalyzer()
    if not a.is_available():
        pytest.skip("dovi_tool not available")
    return a.inspect(path)


# --------------------------------------------------------------------------- classification
@pytest.mark.parametrize("clip, label, base_layer", [
    ("dv81_ref", "8.1", "HDR10"),
    ("dv84_ref", "8.4", "HLG"),
    ("dv5_ref", "5", "none"),
])
def test_profile_is_classified(clips, clip, label, base_layer):
    r = _inspect(clips[clip])
    assert r.status == "ok", (r.status, r.message)
    assert r.metadata.profile_label == label and r.metadata.base_layer == base_layer
    assert r.metadata.level > 0           # read from the container, not hard-coded to 0


def test_81_and_84_are_told_apart(clips):
    assert _inspect(clips["dv81_ref"]).metadata.profile_label != _inspect(clips["dv84_ref"]).metadata.profile_label


def test_stripped_file_is_not_dolby_vision(clips):
    r = _inspect(clips["dv81_stripped"])
    assert r.status == "rpu_missing" and r.base_layer == "HDR10"


def test_signalled_profile_7_is_reported_honestly(clips):
    """Container says profile 7 with an enhancement layer; the stream has no EL.  Whatever the app
    concludes, it must not crash and must expose what the container signalled."""
    from dolby_vision_analyzer import describe_inspection
    d = describe_inspection(_inspect(clips["dv7_signalled"]))
    assert d["signaled_profile"] == 7 and d["el_present_flag"] is True
    assert d["status"] in ("ok", "unknown", "rpu_missing")
    print("profile-7 signalled clip ->", {k: d.get(k) for k in ("status", "profile_label", "base_layer", "message")})


# --------------------------------------------------------------------------- rewards (through the real CLI)
def _run(clips, a, b):
    rec = es.run_cli(str(clips[a]), str(clips[b]), label=f"{a} vs {b}")
    assert rec["rc"] == 0, rec["stderr"][-800:]
    comp = (rec["json"] or {}).get("comparison") or {}
    return comp, rec


def _winner_name(comp, a, b):
    return {"video1": a, "video2": b}.get(comp.get("winner"), "tie")


@pytest.mark.parametrize("dv", ["dv81_ref", "dv5_ref", "dv84_ref"])
def test_genuine_dv_wins_a_pixel_tie_as_a_labelled_policy_preference(clips, dv):
    """Identical pixels: genuine DV beats HDR10, in either argument order, with confidence 0 -
    a hierarchy preference, never a quality claim."""
    for a, b in ((dv, "hdr10_ref"), ("hdr10_ref", dv)):
        comp, _ = _run(clips, a, b)
        assert _winner_name(comp, a, b) == dv, (a, b, comp.get("winner"), comp.get("decision_stage"),
                                                comp.get("decision_confidence_reason"))
        assert comp["decision_stage"] == "tie_break"
        assert comp["classification"] == "soft_preference"      # a policy preference, not "tie" beside a winner
        assert float(comp.get("confidence_score", 0) or 0) == 0.0
        assert str(comp.get("hard_rule_applied", "")).startswith("DYNAMIC_RANGE")


def test_dv_label_never_beats_clearly_better_pixels(clips):
    for a, b in (("dv81_heavy", "hdr10_ref"), ("hdr10_ref", "dv81_heavy")):
        comp, _ = _run(clips, a, b)
        assert _winner_name(comp, a, b) == "hdr10_ref", (comp.get("winner"), comp.get("decision_stage"),
                                                         comp.get("hard_rule_applied"))


def test_stripped_dv_gets_no_credit_and_is_reported(clips):
    comp, _ = _run(clips, "dv81_stripped", "hdr10_ref")
    report = comp.get("dv_report") or {}
    assert (report.get("video1") or {}).get("status") == "rpu_missing"
    assert (report.get("video1") or {}).get("effective_hdr_format") == "HDR10"
    assert any("NOT Dolby Vision" in w for w in report.get("warnings", []))
    # same format after correction, identical pixels -> nothing to reward
    assert comp["winner"] == "tie"


def test_genuine_dv_beats_a_stripped_copy(clips):
    for a, b in (("dv81_ref", "dv81_stripped"), ("dv81_stripped", "dv81_ref")):
        comp, _ = _run(clips, a, b)
        assert _winner_name(comp, a, b) == "dv81_ref", (a, b, comp.get("winner"), comp.get("decision_stage"))


def test_report_distinguishes_81_from_84_and_warns_about_base_layers(clips):
    comp, _ = _run(clips, "dv81_ref", "dv84_ref")
    report = comp.get("dv_report") or {}
    assert report["video1"]["profile_label"] == "8.1" and report["video2"]["profile_label"] == "8.4"
    assert (report["video1"]["base_layer"], report["video2"]["base_layer"]) == ("HDR10", "HLG")
    assert any("Different base layers" in w for w in report.get("warnings", []))
    assert (comp.get("dv_comparison") or {}).get("base_layer_mismatch") is True


def test_reports_carry_the_dv_section(clips):
    _, rec = _run(clips, "dv81_ref", "dv84_ref")
    txt = Path(rec["text_path"]).read_text(encoding="utf-8", errors="replace")
    html = Path(rec["html_path"]).read_text(encoding="utf-8", errors="replace")
    assert "DOLBY VISION:" in txt and "profile 8.1" in txt and "profile 8.4" in txt
    assert "Dolby Vision</h2>" in html and "8.4" in html
