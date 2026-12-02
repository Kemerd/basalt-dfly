"""A Stop that arrives while the engine reads the prompt is sent at once, not after the first token."""
import io
import os
import queue
import sys
import threading
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from serve.engine.errors import EngineSilent  # noqa: E402
from serve.engine.process import ProcessEngine, time  # noqa: E402


class ControlCancelTest(unittest.TestCase):
    def _engine(self, lines):
        eng = object.__new__(ProcessEngine)
        eng.lines = queue.Queue()
        for l in lines:
            eng.lines.put(l)
        eng.sent = []
        eng._send = eng.sent.append
        eng._ctl_mode = "solo"
        eng._ctl_result = None
        eng.progress = None
        eng.prefill_tok_s_mean = None
        eng._last_done = None
        eng._parse_done = lambda line: None
        return eng

    def test_stop_during_prompt_read(self):
        cancel = threading.Event()
        eng = self._engine(["PP 256 4096 1 100.0", "PP 512 4096 2 100.0", "PP 768 4096 3 100.0", "DONE 0"])
        gen = eng._control(cancel, lambda t: None)
        self.assertIsNone(next(gen))               # first PP line, nothing cancelled yet
        self.assertEqual(eng.sent, [])
        cancel.set()
        self.assertIsNone(next(gen))               # the next PP line: STOP goes out now
        self.assertEqual(eng.sent, ["STOP"])
        self.assertIsNone(next(gen))
        self.assertEqual(eng.sent, ["STOP"])       # once

    def test_a_client_that_left_stops_the_read_at_once(self):
        # no line comes while a chunk is read: stop_request writes the STOP itself, and the loop never repeats it
        cancel = threading.Event()
        eng = self._engine(["RESUME 100"])
        gen = eng._control(cancel, lambda t: None)
        seen = []
        reader = threading.Thread(target=lambda: seen.extend(gen), daemon=True)
        reader.start()
        deadline = time.monotonic() + 5.0
        while not eng._ctl_started and time.monotonic() < deadline:
            time.sleep(0.001)
        self.assertTrue(eng._ctl_started)
        eng.stop_request(threading.Event())         # another request's event: not this one's STOP
        self.assertEqual(eng.sent, [])
        cancel.set()
        eng.stop_request(cancel)
        self.assertEqual(eng.sent, ["STOP"])        # now, not at the loop's next 0.5 s look
        eng.stop_request(cancel)
        eng.lines.put("PP 256 4096 1 100.0")        # the loop sees the event too, and the STOP is out already
        eng.lines.put("DONE 0")
        reader.join(5)
        self.assertFalse(reader.is_alive())
        self.assertEqual(eng.sent, ["STOP"])
        eng.stop_request(cancel)                    # the request is over: nothing for the next one to catch
        self.assertEqual(eng.sent, ["STOP"])

    def test_a_client_that_left_before_the_request_began_is_stopped_at_resume(self):
        # the engine drops a STOP that reaches it before it began the request, so none is written until RESUME
        cancel = threading.Event()
        eng = self._engine([])
        gen = eng._control(cancel, lambda t: None)
        reader = threading.Thread(target=lambda: list(gen), daemon=True)
        reader.start()
        time.sleep(0.05)
        cancel.set()
        eng.stop_request(cancel)
        self.assertEqual(eng.sent, [])
        eng.lines.put("RESUME 100")
        eng.lines.put("DONE 0")
        reader.join(5)
        self.assertFalse(reader.is_alive())
        self.assertEqual(eng.sent, ["STOP"])

    def test_a_client_that_left_stops_a_solo_request_at_once(self):
        # the loop of an engine without batch slots: the STOP is on the pipe when stop_request returns, once
        eng = ProcessEngine.__new__(ProcessEngine)
        eng.proc = mock.Mock()
        eng.proc.stdin = io.StringIO()
        eng.proc.poll.return_value = None
        eng.lines, eng.can_stop, eng.max_context = queue.Queue(), True, 4096
        eng.silence_s, eng.log_path = 0, None
        cancel = threading.Event()
        got = []
        reader = threading.Thread(target=lambda: got.extend(eng.generate([1, 2, 3], 8, {}, cancel)), daemon=True)
        reader.start()
        time.sleep(0.05)
        cancel.set()
        eng.stop_request(cancel)                    # before RESUME: the engine would drop it, so nothing is written
        self.assertNotIn("STOP", eng.proc.stdin.getvalue())
        cancel.clear()
        eng.lines.put("RESUME 0")
        deadline = time.monotonic() + 5.0
        while not eng._ctl_started and time.monotonic() < deadline:
            time.sleep(0.001)
        self.assertTrue(eng._ctl_started)
        cancel.set()
        eng.stop_request(cancel)
        self.assertEqual(eng.proc.stdin.getvalue().count("STOP"), 1)     # now, not at the loop's next 0.5 s look
        eng.lines.put("DONE 0 3 1.0 0.0 cancel")
        reader.join(5)
        self.assertFalse(reader.is_alive())
        self.assertEqual(eng.proc.stdin.getvalue().count("STOP"), 1)     # the loop's own STOP is not a second one
        eng.stop_request(cancel)                    # the request is over
        self.assertEqual(eng.proc.stdin.getvalue().count("STOP"), 1)

    def test_no_stop_without_cancel(self):
        eng = self._engine(["PP 256 4096 1 100.0", "DONE 0"])
        for _ in eng._control(threading.Event(), lambda t: None):
            pass
        self.assertEqual(eng.sent, [])

    def test_drain_timeout_measures_silence_between_replies(self):
        eng = self._engine([])
        eng.proc = mock.Mock()
        eng.proc.poll.return_value = None
        eng.slot_cv = threading.Condition()
        eng.silence_s = 1.5
        eng.gen = 1
        now = 0.0
        replies = iter(["PP 256 512 1 256.0", "PL 256 512", "BWAIT 0"])

        def get(timeout):
            nonlocal now
            now += timeout
            try:
                return next(replies)
            except StopIteration:
                raise queue.Empty from None

        eng.lines.get = get
        with mock.patch.object(time, "monotonic", lambda: now):
            self.assertEqual(eng._drain_control(("BADM", "BWAIT"), born=1), "BWAIT 0")
            self.assertGreater(now, eng.silence_s)
            eng.proc.kill.assert_not_called()
            with self.assertRaises(EngineSilent):
                eng._drain_control("PMATCH", born=1)
        eng.proc.kill.assert_called_once()

    def test_batch_control_retires_the_silent_child(self):
        eng = self._engine([])
        eng.proc = mock.Mock()
        eng.proc.poll.return_value = None
        eng.slot_cv = threading.Condition()
        eng.silence_s = 0.01
        eng._ctl_mode = "batch"
        with self.assertRaises(EngineSilent):
            list(eng._control(threading.Event(), lambda t: None))
        eng.proc.kill.assert_called_once()
        self.assertTrue(eng.ended)

    def test_held_prompt_and_slot_cleanup_retire_a_silent_child(self):
        for phase in ("prompt", "slot"):
            with self.subTest(phase=phase):
                eng = ProcessEngine("unused", [], lazy=True)
                eng.proc = mock.Mock(stdin=io.StringIO())
                eng.proc.poll.return_value = None
                eng.ended, eng.gen, eng.silence_s = False, 1, 0.01
                eng.prompt_lock, eng.wlock = threading.Lock(), threading.Lock()
                if phase == "prompt":
                    eng.prompt_q = queue.Queue()
                    with self.assertRaises(EngineSilent):
                        eng._hold_prompt([1], None)
                    self.assertFalse(eng.prompt_lock.locked())
                else:
                    eng.slot_q, eng.slot_busy = [queue.Queue()], [True]
                    eng.slot_held, eng.slot_epoch = [0], [0]
                    self.assertIsNone(eng._release_slot_when_done(0, cancel=threading.Event()))
                    self.assertEqual(eng.slot_busy, [False])
                eng.proc.kill.assert_called_once()


if __name__ == "__main__":
    unittest.main()
