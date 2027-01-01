"""The CLI's HTML report follows the directory of --output-json/--output-text."""
import argparse
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import video_comparator as vc


def _args(**overrides):
    ns = dict(
        fast=False, accurate=False, no_cache=False, quiet=False, no_smart_sampling=False,
        no_alignment=False, skip_intro=120.0, skip_credits=120.0,
        output_json="comparison_report.json", output_text="comparison_report.txt",
        output_html=None,
    )
    ns.update(overrides)
    return argparse.Namespace(**ns)


def test_html_report_defaults_to_the_json_report_directory(tmp_path):
    out = tmp_path / "nested" / "run1"
    cfg = vc.build_config_from_args(_args(output_json=str(out / "res.json"),
                                          output_text=str(out / "res.txt")))
    assert Path(cfg.output_html) == out / "res.html"


def test_explicit_output_html_wins(tmp_path):
    cfg = vc.build_config_from_args(_args(output_json=str(tmp_path / "a" / "r.json"),
                                          output_html=str(tmp_path / "b" / "page.html")))
    assert Path(cfg.output_html) == tmp_path / "b" / "page.html"


def test_html_report_default_is_not_the_hardcoded_reports_dir(tmp_path):
    from config import DEFAULT_CONFIG
    cfg = vc.build_config_from_args(_args(output_json=str(tmp_path / "r.json")))
    assert cfg.output_html != DEFAULT_CONFIG.output_html
    assert Path(cfg.output_html).parent == tmp_path


def test_cli_main_passes_the_derived_html_path(monkeypatch, tmp_path):
    captured = {}

    class FakeComparator:
        def __init__(self, v1, v2, config=None, **kw):
            captured["config"] = config

        def compare_videos(self):
            pass

        def generate_remux_plan(self, **kw):
            pass

        def save_report(self):
            pass

        def generate_text_report(self):
            pass

    monkeypatch.setattr(vc, "MovieVideoComparator", FakeComparator)
    monkeypatch.setattr(sys, "argv", [
        "vc", "a.mkv", "b.mkv", "--output-json", str(tmp_path / "out" / "x.json"),
        "--output-text", str(tmp_path / "out" / "x.txt"), "--no-remux-plan"])
    with pytest.raises(SystemExit) as ei:
        vc.main()
    assert ei.value.code == 0
    assert Path(captured["config"].output_html) == tmp_path / "out" / "x.html"

    monkeypatch.setattr(sys, "argv", [
        "vc", "a.mkv", "b.mkv", "--output-json", str(tmp_path / "out" / "x.json"),
        "--output-html", str(tmp_path / "web" / "p.html"), "--no-remux-plan"])
    with pytest.raises(SystemExit):
        vc.main()
    assert Path(captured["config"].output_html) == tmp_path / "web" / "p.html"


def _comparator(cfg, calls):
    comp = vc.MovieVideoComparator.__new__(vc.MovieVideoComparator)
    comp.logger = logging.getLogger("t")
    comp.config = cfg
    comp.results = {"video1": {}, "video2": {}, "comparison": {}}
    comp.video1_path = Path("a.mkv")
    comp.video2_path = Path("b.mkv")

    def generate_report(results, output_path, video1_path, video2_path):
        calls.append(output_path)
        Path(output_path).write_text("<html></html>")

    comp.html_generator = SimpleNamespace(generate_report=generate_report)
    return comp


def test_save_report_writes_html_in_the_configured_directory_and_creates_it(tmp_path):
    cfg = vc.build_config_from_args(_args(output_json=str(tmp_path / "fresh" / "dir" / "r.json")))
    calls = []
    comp = _comparator(cfg, calls)
    comp.save_report()
    assert (tmp_path / "fresh" / "dir" / "r.json").exists()
    assert calls == [str(tmp_path / "fresh" / "dir" / "r.html")]
    assert (tmp_path / "fresh" / "dir" / "r.html").exists()


def test_save_report_with_explicit_path_puts_html_beside_it(tmp_path):
    cfg = vc.build_config_from_args(_args(output_json=str(tmp_path / "cfg" / "c.json")))
    calls = []
    comp = _comparator(cfg, calls)
    comp.save_report(str(tmp_path / "elsewhere" / "custom.json"))
    assert calls == [str(tmp_path / "elsewhere" / "custom.html")]
