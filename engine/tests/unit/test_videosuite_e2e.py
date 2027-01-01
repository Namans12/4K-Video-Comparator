"""Opt-in proof of the real CLI chain using only generated temporary media."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

import ffmpeg_locator


ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.skipif(
    os.environ.get("VIDEOSUITE_E2E") != "1",
    reason="set VIDEOSUITE_E2E=1 to run the real-CLI end-to-end test",
)
def test_videosuite_real_cli_chain(tmp_path):
    ffmpeg = ffmpeg_locator.find_ffmpeg(prefer_cuda=False)
    if ffmpeg is None:
        pytest.skip("ffmpeg is unavailable")

    env = dict(
        os.environ,
        PYTHONPATH=str(ROOT),
        PYTHONUTF8="1",
        VC_CACHE_DIR=str(tmp_path / "cache"),
        VIDEOSUITE_SETTINGS=str(tmp_path / "none.json"),
    )
    media = tmp_path / "media"
    media.mkdir()
    clips = [media / name for name in ("A clip.mkv", "B&clip.mkv", "C clip.mkv")]
    for out, crf in zip(clips, (18, 30, 40)):
        generated = subprocess.run(
            [ffmpeg, "-y", "-v", "error", "-f", "lavfi", "-i",
             "testsrc2=size=640x360:rate=24:duration=10", "-c:v", "libx264",
             "-crf", str(crf), "-pix_fmt", "yuv420p", str(out)],
            cwd=tmp_path, env=env, capture_output=True, timeout=120,
        )
        assert generated.returncode == 0, generated.stderr.decode("utf-8", errors="replace")[-2000:]

    def run_cli(*args, timeout=120):
        return subprocess.run(
            [sys.executable, "-m", "videosuite", *args],
            cwd=tmp_path, env=env, capture_output=True, timeout=timeout,
        )

    def success_json(result):
        assert result.returncode == 0, result.stderr.decode("utf-8", errors="replace")[-2000:]
        return json.loads(result.stdout)

    version = success_json(run_cli("version", "--json"))
    assert version["schema"] == "videosuite-version/1"
    assert "device_quality" in version["capabilities"]

    paths = [str(clip) for clip in clips]
    reports = tmp_path / "reports"
    comparison_result = run_cli(
        "compare", *paths, "--out", str(reports), "--mode", "fast",
        "--device", "galaxy_tab_s9_ultra", "--json", timeout=3600,
    )
    comparison = success_json(comparison_result)
    assert comparison["schema"] == "videosuite-compare/1"
    assert len(comparison["pairs"]) == 3
    assert comparison["failed"] == 0
    assert all(Path(pair["report"]).exists() for pair in comparison["pairs"])
    assert b"[1/3]" in comparison_result.stderr

    ranked = success_json(run_cli(
        "rank", *paths, "--reports", str(reports),
        "--device", "galaxy_tab_s9_ultra", "--json",
    ))
    assert ranked["schema"] == "videosuite-rank/1"
    assert len(ranked["quality"]) == 3
    assert all(row["games"] == 2 for row in ranked["quality"])
    assert set(ranked["devices"]) == {
        "galaxy_tab_s9_ultra/vlc", "galaxy_tab_s9_ultra/samsung_video",
    }
    for device in ranked["devices"].values():
        assert device["quality_basis"] in ("device", "neutral")
        assert sum(len(device[section]) for section in (
            "ranking", "will_not_play", "not_compared",
        )) == 3
    assert ranked["stale_reports"] == []

    scored = success_json(run_cli(
        "score", paths[0], "--device", "galaxy_tab_s9_ultra", "--json",
    ))
    assert scored["records"][0]["best_player"]["galaxy_tab_s9_ultra"]["player"] in (
        "vlc", "samsung_video",
    )

    missing = run_cli("rank", paths[0], "--reports", str(tmp_path / "missing"))
    assert missing.returncode == 2
