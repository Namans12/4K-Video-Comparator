import logging
import threading

import logging_config as lc


def test_timing_stats_get_all_stats_does_not_deadlock():
    stats = lc.TimingStats()
    stats.record("sweep_test_op", 0.25)
    out = {}

    def run():
        out["stats"] = stats.get_stats()
        out["summary"] = stats.get_summary()

    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(timeout=5)
    assert not t.is_alive(), "TimingStats.get_stats() deadlocked on its own lock"
    assert out["stats"]["sweep_test_op"]["count"] >= 1
    assert "sweep_test_op" in out["summary"]


def test_setup_logging_default_file_name_works(tmp_path):
    # datetime was never imported -> NameError whenever log_file_name was omitted.
    logger = lc.setup_logging(log_dir=str(tmp_path / "nested" / "logs"))
    try:
        logger.info("hello")
        assert list((tmp_path / "nested" / "logs").glob("video_comparator_*.log"))
    finally:
        for h in list(logger.handlers):
            h.close()
            logger.removeHandler(h)


def test_colored_formatter_does_not_leak_ansi_codes_into_the_record():
    fmt = lc.ColoredFormatter("%(levelname)s|%(name)s|%(message)s", use_colors=True)
    fmt.use_colors = True  # force even when stdout is not a tty
    rec = logging.LogRecord("n", logging.WARNING, __file__, 1, "msg", (), None)
    fmt.format(rec)
    assert rec.levelname == "WARNING" and rec.name == "n"
