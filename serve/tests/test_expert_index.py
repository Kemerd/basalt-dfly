"""The expert index's plumbing (`--expert-index`): the route and keep keys on a GEN line, the route file format (the
bytes tests/core/route_vector_test.cpp checks the engine writes), ProcessEngine.place against a fake engine (the want
file it writes, the PLACE line, a cancel that becomes STOP), and the mock engine's counterpart."""
from __future__ import annotations

import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from serve.engine.mock import MockEngine
from serve.engine.process import ProcessEngine, read_route, write_want
from serve.util.text import ByteTokenizer


class Keys(unittest.TestCase):
    def test_route_and_keep_are_sent_only_when_asked(self):
        self.assertNotIn("route=", ProcessEngine.sampling_keys({}))
        self.assertIn(" route=a-1_b", ProcessEngine.sampling_keys({"route": "a-1_b"}))
        self.assertIn(" keep=0", ProcessEngine.sampling_keys({"keep": False}))
        self.assertNotIn("keep=", ProcessEngine.sampling_keys({"keep": True}))

    def test_a_name_the_engine_would_refuse_is_not_sent(self):
        for bad in ("../x", "a b", "", "x" * 65, 7):
            self.assertNotIn("route=", ProcessEngine.sampling_keys({"route": bad}))


class Format(unittest.TestCase):
    def test_the_engines_bytes_read_back(self):
        # the bytes of route_vector_test.cpp: 3 layers x 8 experts, flags 5, two parts
        raw = b"BRTE" + struct.pack("<5I", 1, 3, 8, 5, 2)
        raw += struct.pack("<QI", 12, 2) + struct.pack("<If", 0, 3.0) + struct.pack("<If", 23, 1.5)
        raw += struct.pack("<QI", 40, 1) + struct.pack("<If", 9, 40.0)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "7.route"
            p.write_bytes(raw)
            r = read_route(p)
        self.assertEqual(r, {"flags": 5, "layers": 3, "experts": 8,
                             "parts": [{"rows": 12, "count": {0: 3.0, 23: 1.5}}, {"rows": 40, "count": {9: 40.0}}]})

    def test_a_want_is_one_sorted_part(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "w.want"
            write_want(p, 3, 8, {23: 1.5, 0: 3.0, 4: 0.0})
            raw = p.read_bytes()
            self.assertFalse((Path(d) / "w.want.tmp").exists())
        want = b"BRTE" + struct.pack("<5I", 1, 3, 8, 0, 1) + struct.pack("<QI", 0, 2) + \
            struct.pack("<If", 0, 3.0) + struct.pack("<If", 23, 1.5)
        self.assertEqual(raw, want)

    def test_a_broken_file_is_none(self):
        good = b"BRTE" + struct.pack("<5I", 1, 3, 8, 0, 1) + struct.pack("<QI", 0, 1) + struct.pack("<If", 2, 1.0)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.route"
            self.assertIsNone(read_route(p))                    # missing
            for bad in (good[:-1], good + b"\0", b"XRTE" + good[4:], good[:4] + b"\x02" + good[5:],
                        good[:-8] + struct.pack("<If", 24, 1.0), good[:-4] + struct.pack("<f", -1.0)):
                p.write_bytes(bad)
                self.assertIsNone(read_route(p), bad)
            with self.assertRaises(ValueError):
                write_want(p, 3, 8, {24: 1.0})


FAKE = r'''
import os, queue, shutil, sys, threading, time
index = sys.argv[sys.argv.index("--expert-index") + 1]
os.makedirs(index, exist_ok=True)
print("INFO engine=fake context=4096 expert_index=1", flush=True)
print("READY 4096 stop", flush=True)
log = open(sys.argv[-1], "a")
lines = queue.Queue()


def read():
    for raw in sys.stdin:
        log.write(raw)
        log.flush()
        lines.put(raw)
    lines.put("QUIT")


threading.Thread(target=read, daemon=True).start()
while True:
    raw = lines.get()
    if raw.startswith("PLACE"):
        name = raw.split()[1]
        shutil.copy(os.path.join(index, name + ".want"), os.path.join(index, name + ".seen"))
        if "step=1" not in raw:
            print(f"PLACE {name} wanted=4 kept=1 planned=3 moved=3 noplace=0 steps=1 bytes=100 ms=1.5 stopped=0", flush=True)
            continue
        # a slow placement: a STOP before PLACING is dropped, as the engine does; one after it ends the steps
        time.sleep(0.3)
        while not lines.empty() and lines.queue[0].startswith("STOP"):
            lines.get()
        print(f"PLACING {name} planned=3", flush=True)
        while not lines.get().startswith("STOP"):
            pass
        print(f"PLACE {name} wanted=4 kept=1 planned=3 moved=1 noplace=0 steps=1 bytes=10 ms=9.0 stopped=1", flush=True)
    elif raw.startswith("GEN"):
        print("T 65", flush=True)
        print("DONE 1 3 1.0 1.0 length 0 0 0 0 0 0 0 0.0 2 0 1", flush=True)
    elif raw.startswith("QUIT"):
        break
'''


class Place(unittest.TestCase):
    def engine(self) -> tuple[ProcessEngine, Path, Path]:
        """A ProcessEngine on the fake engine, in a directory removed after the engine closed (Windows holds its log
        open until then)."""
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, True)
        script = d / "fake_engine.py"
        script.write_text(FAKE, encoding="utf-8")
        lines = d / "lines.txt"
        real = subprocess.Popen
        p = mock.patch.object(subprocess, "Popen", lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:],
                                                                           str(lines)], **kw))
        p.start()
        self.addCleanup(p.stop)
        engine = ProcessEngine("basalt", ["--expert-index", str(d / "index")], log=str(d / "engine.log"))
        self.addCleanup(engine.close)
        return engine, lines, d

    def test_place_writes_the_want_and_reads_the_reply(self):
        engine, lines, d = self.engine()
        self.assertEqual(engine.info.get("expert_index"), 1)
        want = {"layers": 3, "experts": 8, "parts": [{"rows": 5, "count": {1: 2.0}}, {"rows": 2, "count": {9: 1.0}}]}
        out = engine.place(want, threading.Event(), top=16)
        self.assertEqual((out["moved"], out["stopped"], out["ms"]), (3, 0, 1.5))
        sent = lines.read_text().splitlines()[-1]
        self.assertTrue(sent.startswith("PLACE ") and sent.endswith(" top=16"), sent)
        name = sent.split()[1]
        self.assertFalse((Path(d) / "index" / f"{name}.want").exists())     # removed once answered
        self.assertEqual(read_route(Path(d) / "index" / f"{name}.seen")["parts"],
                         [{"rows": 0, "count": {1: 2.0, 9: 1.0}}])

    def test_cancel_stops_the_placement(self):
        engine, lines, d = self.engine()
        cancel = threading.Event()
        threading.Timer(0.05, cancel.set).start()       # before PLACING: its STOP is dropped and sent again
        out = engine.place({"layers": 3, "experts": 8, "count": {1: 1.0}}, cancel, step=1, timeout=10)
        self.assertEqual(out["stopped"], 1)
        self.assertEqual(lines.read_text().splitlines().count("STOP"), 2)

    def test_route_keys_reach_the_gen_line(self):
        engine, lines, d = self.engine()
        list(engine.generate([1, 2, 3], 1, {"route": "r1", "keep": False}, threading.Event()))
        gen = [x for x in lines.read_text().splitlines() if x.startswith("GEN")][-1]
        self.assertIn(" route=r1 keep=0 ", gen)

    def test_without_the_flag_place_is_refused_here(self):
        engine = ProcessEngine("missing-executable", [], lazy=True)
        with self.assertRaises(ValueError):
            engine.place({"layers": 1, "experts": 2, "count": {0: 1.0}}, threading.Event())


class Mock(unittest.TestCase):
    def test_the_mock_reports_routes_and_places(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertFalse(hasattr(MockEngine(ByteTokenizer(), "hello"), "info"))    # no index: no facts
            m = MockEngine(ByteTokenizer(), "hello", index_dir=Path(d))
            self.assertEqual(m.info.get("expert_index"), 1)
            toks = list(m.generate([1, 2, 3], 4, {"route": "m1"}, threading.Event()))
            r = read_route(Path(d) / "m1.route")
            self.assertEqual([p["rows"] for p in r["parts"]], [3, len(toks)])
            self.assertEqual(r["flags"], 0)
            m.place_s = 0.5
            cancel = threading.Event()
            threading.Timer(0.05, cancel.set).start()
            t = time.monotonic()
            out = m.place(r, cancel)
            self.assertLess(time.monotonic() - t, 0.4)
            self.assertEqual(out["stopped"], 1)
            self.assertEqual(len(m.places), 1)
            m.place_s = 0.0
            self.assertEqual(m.place(r, threading.Event())["stopped"], 0)


if __name__ == "__main__":
    unittest.main()
