"""One oddly timed frame moves every later frame by one: pairs must still show the same picture (Avatar 01 and 02)."""
import logging
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

import enhanced_comparator as ec
from streaming_processor import VideoFrameGenerator

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not on PATH")
LONG_FRAME = 120
INDICES = list(range(10, 290, 20))


@pytest.mark.parametrize("fps, mode, uneven", [
    (24.0, "cfr", False), (24000 / 1001, "cfr", False), (23.976, None, False), (25.0, None, False),
    (23.999916814, None, True), (24.0, "vfr", True), (12.0, None, False), (0.0, None, False),
])
def test_which_files_count_as_unevenly_timed(fps, mode, uneven):
    found = ec.EnhancedVideoComparator._frames_unevenly_timed(SimpleNamespace(fps=fps, fps_mode=mode))
    assert found is uneven


@pytest.fixture(scope="module")
def pair(tmp_path_factory):
    """The same pictures twice: steady at 24 fps, and with frame 120 shown twice as long."""
    d = tmp_path_factory.mktemp("uneven")
    steady, odd = d / "steady.mkv", d / "odd.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=480x270:rate=24:duration=12.5",
                    "-c:v", "libx264", "-g", "24", "-bf", "2", "-pix_fmt", "yuv420p", str(steady)], check=True)
    later = f"if(gte(N,{LONG_FRAME}),1/(24*TB),0)"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(steady), "-c", "copy", "-video_track_timescale", "24000",
                    "-bsf:v", f"setts=pts='PTS+{later}':dts='DTS+{later}'", str(odd)], check=True)
    return steady, odd


def _differences(comp, one, two):
    gen1, gen2 = VideoFrameGenerator(str(one), INDICES), VideoFrameGenerator(str(two), INDICES)
    try:
        return [float(np.abs(a.frame.astype(int) - b.frame).mean()) for a, b in comp._stream_frame_pairs(gen1, gen2)]
    finally:
        gen1.close()
        gen2.close()


@needs_ffmpeg
@pytest.mark.parametrize("swapped", [False, True])
@pytest.mark.parametrize("offset", [0.0, None])     # paired by time, and by frame number
def test_every_pair_shows_the_same_picture(pair, swapped, offset):
    one, two = reversed(pair) if swapped else pair
    comp = ec.EnhancedVideoComparator.__new__(ec.EnhancedVideoComparator)
    comp.logger, comp.video1_path, comp.video2_path = logging.getLogger("uneven"), one, two
    comp._check_cancelled = lambda: None
    comp._stream_pair_offsets = [offset] * len(INDICES)
    assert max(_differences(comp, one, two)) > 0.5                    # the fault: some pairs are one frame apart
    comp._pair_by_picture(INDICES, INDICES)
    assert max(_differences(comp, one, two)) == 0.0
