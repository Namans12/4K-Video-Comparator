import logging
import math

import pytest

pytest.importorskip("cv2")

from video_comparator import MovieVideoComparator


def test_compare_compression_uses_fps_when_frame_rate_missing():
    comparator = MovieVideoComparator.__new__(MovieVideoComparator)
    comparator.logger = logging.getLogger("test_compare_compression")

    v1 = {
        'metadata': {
            'video': {
                'bitrate': 10_000_000,
                'width': 1920,
                'height': 1080,
                'fps': 30,
                'codec': 'h264',
            }
        }
    }
    v2 = {
        'metadata': {
            'video': {
                'bitrate': 10_000_000,
                'width': 1920,
                'height': 1080,
                'fps': 60,
                'codec': 'h264',
            }
        }
    }
    comparison = {'category_winners': {}, 'differences': {}}
    reasons = []

    comparator._compare_compression(v1, v2, comparison, reasons)

    bpp1 = comparison['differences']['bitrate']['video1']['bpp']
    bpp2 = comparison['differences']['bitrate']['video2']['bpp']
    expected1 = 10_000_000 / (1920 * 1080 * 30)
    expected2 = 10_000_000 / (1920 * 1080 * 60)

    assert math.isclose(bpp1, expected1, rel_tol=1e-6)
    assert math.isclose(bpp2, expected2, rel_tol=1e-6)
    assert comparison['category_winners'][comparator.CAT_COMPRESSION]['winner'] == 'video1'
