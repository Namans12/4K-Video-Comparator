import sys
import time

from dolby_vision_analyzer import DolbyVisionAnalyzer


def test_child_that_floods_stderr_does_not_deadlock_the_poll_loop():
    analyzer = DolbyVisionAnalyzer.__new__(DolbyVisionAnalyzer)  # no tool discovery needed
    t0 = time.time()
    rc, err = analyzer._run_cancellable(
        [sys.executable, "-c", "import sys; sys.stderr.write('x' * 400000)"],
        None, timeout_secs=15, poll_interval=1,
    )
    # With stderr=PIPE and no draining, the child blocked on a full pipe until the timeout.
    assert rc == 0
    assert len(err) == 400000
    assert time.time() - t0 < 10


def test_cancel_event_still_stops_a_long_running_child():
    import threading
    analyzer = DolbyVisionAnalyzer.__new__(DolbyVisionAnalyzer)
    ev = threading.Event()
    threading.Timer(0.5, ev.set).start()
    rc, msg = analyzer._run_cancellable(
        [sys.executable, "-c", "import time; time.sleep(30)"], ev, timeout_secs=60, poll_interval=1,
    )
    assert rc == -1 and msg == "cancelled"
