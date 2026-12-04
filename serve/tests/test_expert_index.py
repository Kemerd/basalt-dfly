"""The expert index's plumbing (`--expert-index`): the route and keep keys on a GEN line, the route file format (the
bytes tests/core/route_vector_test.cpp checks the engine writes), ProcessEngine.place against a fake engine (the want
file it writes, the PLACE line, a cancel that becomes STOP), and the mock engine's counterpart; then the server's index
over the mock: the store, the paths a request names, a project's files, placement, learning and the indexer."""
from __future__ import annotations

import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path
from unittest import mock

import numpy as np

from serve.config import check_engine_flags
from serve.engine.mock import MockEngine
from serve.engine.modelfile import with_index_dir
from serve.engine.process import ProcessEngine, read_route, write_route, write_want
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.index.paths import paths_in_play, texts_in_play
from serve.index.store import MAX_PAST, TOP, ProjectIndex, layer_shares, sparse_top
from serve.index.walk import denied, project_files, read_text
from serve.service import Service
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]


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

    def test_a_file_past_the_layouts_largest_is_refused(self):
        full = {i: 1.0 for i in range(24)}
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.route"
            write_route(p, 3, 8, [{"rows": 1, "count": full}, {"rows": 1, "count": full}])
            self.assertEqual(p.stat().st_size, 24 + 2 * (12 + 8 * 24))           # the largest one: read
            self.assertIsNotNone(read_route(p))
            with open(p, "ab") as f:
                f.write(b"\0" * (1 << 20))
            self.assertIsNone(read_route(p))


FAKE = r'''
import os, queue, shutil, sys, threading, time
index = sys.argv[sys.argv.index("--expert-index") + 1]
os.makedirs(index, exist_ok=True)
print("INFO engine=fake context=4096 expert_index=1" + (" text_prompt=1 batch_slots=2 slot_cache=1 slot0_solo=1 "
      "solo_any_slot=1 continuous=1" if "--batch" in sys.argv else ""), flush=True)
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
    def engine(self, batch: bool = False) -> tuple[ProcessEngine, Path, Path]:
        """A ProcessEngine on the fake engine, in a directory removed after the engine closed (Windows holds its log
        open until then). `batch`: the fake says it has two slots, as Flash-Next serves."""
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
        engine = ProcessEngine("basalt", ["--expert-index", str(d / "index")] + (["--batch", "2"] if batch else []),
                               log=str(d / "engine.log"))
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
        # the bar an expert in VRAM is kept above: sent when given, a count or infinity
        for hot, tail in ((math.inf, " top=16 hot=inf"), (0.5, " top=16 hot=0.5"), (0, " top=16 hot=0")):
            engine.place(want, threading.Event(), top=16, hot=hot)
            self.assertTrue(lines.read_text().splitlines()[-1].endswith(tail), hot)
        for bad in (-1, float("nan"), True, "2"):
            with self.assertRaises(ValueError):
                engine.place(want, threading.Event(), hot=bad)

    def test_cancel_stops_the_placement(self):
        engine, lines, d = self.engine()
        cancel = threading.Event()
        threading.Timer(0.05, cancel.set).start()       # before PLACING: its STOP is dropped and sent again
        out = engine.place({"layers": 3, "experts": 8, "count": {1: 1.0}}, cancel, step=1, timeout=10)
        self.assertEqual(out["stopped"], 1)
        self.assertEqual(lines.read_text().splitlines().count("STOP"), 2)

    def test_stop_place_writes_stop_at_once_between_placing_and_place(self):
        # as preempt_drafts does: the STOP goes out from the request's thread, not at the placement's next poll
        engine, lines, d = self.engine()
        out, done = {}, threading.Event()

        def run():
            out.update(engine.place({"layers": 3, "experts": 8, "count": {1: 1.0}}, threading.Event(), step=1,
                                    timeout=10))
            done.set()

        threading.Thread(target=run, daemon=True).start()
        time.sleep(0.6)                                    # the fake printed PLACING at 0.3 s and waits for a STOP
        self.assertFalse(done.is_set())
        t = time.monotonic()
        engine.stop_place()
        self.assertTrue(done.wait(5), "stop_place did not end the placement")
        self.assertLess(time.monotonic() - t, 0.04)        # one pipe round trip, not a 50 ms poll
        self.assertEqual((out["stopped"], lines.read_text().splitlines().count("STOP")), (1, 1))
        engine.stop_place()                                # none runs: nothing is written
        time.sleep(0.05)
        self.assertEqual(lines.read_text().splitlines().count("STOP"), 1)

    def test_route_keys_reach_the_gen_line(self):
        engine, lines, d = self.engine()
        list(engine.generate([1, 2, 3], 1, {"route": "r1", "keep": False}, threading.Event()))
        gen = [x for x in lines.read_text().splitlines() if x.startswith("GEN")][-1]
        self.assertIn(" route=r1 keep=0 ", gen)

    def test_without_the_flag_place_is_refused_here(self):
        engine = ProcessEngine("missing-executable", [], lazy=True)
        with self.assertRaises(ValueError):
            engine.place({"layers": 1, "experts": 2, "count": {0: 1.0}}, threading.Event())

    def test_batch_place_runs_only_while_no_slot_runs_and_nothing_waits(self):
        engine, lines, d = self.engine(batch=True)
        self.assertEqual(engine.batch, 2)
        want = {"layers": 3, "experts": 8, "count": {1: 1.0}}
        self.assertEqual(engine.place(want, threading.Event())["moved"], 3)
        self.assertFalse(engine.ctl.locked())
        with engine.slot_cv:
            engine.slot_busy[1] = True
        self.assertIsNone(engine.place(want, threading.Event()))           # a slot decodes
        with engine.slot_cv:
            engine.slot_busy[1] = False
            engine.waiting = 1
        self.assertIsNone(engine.place(want, threading.Event()))           # a request waits for the lines
        self.assertIsNone(engine._place(want, threading.Event(), None, None, None, None, None))   # past the check too
        with engine.slot_cv:
            engine.waiting = 0
        with engine.ctl:
            self.assertIsNone(engine.place(want, threading.Event()))       # the lines are held
        self.assertEqual(sum(x.startswith("PLACE ") for x in lines.read_text().splitlines()), 1)
        self.assertEqual(list((d / "index").glob("*.want")), [])           # no want file left behind

    def test_batch_a_request_that_waits_for_the_lines_stops_a_placement(self):
        engine, lines, d = self.engine(batch=True)
        out, done = {}, threading.Event()

        def run():
            out.update(engine.place({"layers": 3, "experts": 8, "count": {1: 1.0}}, threading.Event(), step=1,
                                    timeout=10))
            done.set()

        threading.Thread(target=run, daemon=True).start()
        time.sleep(0.6)                                    # the fake printed PLACING at 0.3 s and waits for a STOP
        self.assertTrue(engine.ctl.locked())               # the placement holds the control lines
        gave_up, took = threading.Event(), []

        def wait_turn():
            for _ in engine._take_control(gave_up, 10):
                pass
            took.append(not gave_up.is_set())
        w = threading.Thread(target=wait_turn)
        w.start()
        w.join(5)
        stopped = not w.is_alive()
        if not stopped:                                    # (let the waiter and the placement end)
            gave_up.set()
            engine.stop_place()
            w.join(5)
        self.assertTrue(stopped, "the request waited for the whole placement")
        self.assertEqual(took, [True])
        engine._release_control()
        self.assertTrue(done.wait(5))
        self.assertEqual(out["stopped"], 1)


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


# ---- the server's index: store, paths in play, walk, placement, learning and the indexer ----

def shares(layers: int, experts: int, picks: dict) -> np.ndarray:
    """Per-layer shares of a routing given as {pair index: count}."""
    return layer_shares(picks, layers, experts)


class Store(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.dir, True)

    def test_round_trip_and_size(self):
        rng = np.random.default_rng(1)
        p = ProjectIndex(self.dir / "p", "/work/proj")
        p.fit(48, 512)
        read = rng.random(48 * 512).astype(np.float32)
        work = rng.random(48 * 512).astype(np.float32)
        p.set_read("src/a.cpp", {"sha256": "ab", "size": 3, "mtime": 1.5, "tokens": 9}, shares(48, 512, dict(enumerate(read))))
        p.learn(["src/a.cpp", "src/b.cpp"], shares(48, 512, dict(enumerate(work))))
        p.save()
        self.assertFalse(p.dirty)
        q = ProjectIndex.load(self.dir / "p", "/work/proj")
        self.assertEqual((q.layers, q.experts, q.learned, sorted(q.files)), (48, 512, 1, ["src/a.cpp", "src/b.cpp"]))
        self.assertEqual(q.files["src/a.cpp"]["tokens"], 9)
        self.assertEqual(len(q.files["src/a.cpp"]["read"][0]), 48 * TOP)          # the top of each layer
        np.testing.assert_allclose(q.file_vector("src/b.cpp"), p.file_vector("src/b.cpp"), rtol=2e-3, atol=1e-6)
        np.testing.assert_allclose(q.root_vector(), p.root_vector(), rtol=2e-3, atol=1e-6)
        # four vectors of 48 x TOP pairs at 4 bytes (uint16 pair, float16 weight), plus the head
        self.assertLess(q.bytes_on_disk(), 4 * 48 * TOP * 4 + 4096)
        meta = json.loads((self.dir / "p" / "meta.json").read_text())
        self.assertEqual((meta["root"], meta["files"]), ("/work/proj", 2))

    def test_a_broken_file_or_other_dimensions_start_again(self):
        p = ProjectIndex(self.dir / "p", "/r")
        p.fit(2, 8)
        p.set_read("a", {"sha256": "x"}, shares(2, 8, {1: 1.0}))
        p.save()
        raw = (self.dir / "p" / "index.bin").read_bytes()
        (self.dir / "p" / "index.bin").write_bytes(raw[:-1])
        self.assertEqual(ProjectIndex.load(self.dir / "p", "/r").files, {})
        p.fit(3, 8)                                   # another model's dimensions
        self.assertEqual((p.files, p.layers), ({}, 3))

    def test_a_broken_index_falls_back_to_the_one_before(self):
        p = ProjectIndex(self.dir / "p", "/r")
        p.fit(2, 8)
        p.set_read("a", {"sha256": "x"}, shares(2, 8, {1: 1.0}))
        p.save()
        p.set_read("b", {"sha256": "y"}, shares(2, 8, {2: 1.0}))
        p.save()                                      # index.bin holds a and b, index.bin.bak a
        (self.dir / "p" / "index.bin").write_bytes(b"BXIX")
        self.assertEqual(sorted(ProjectIndex.load(self.dir / "p", "/r").files), ["a"])
        (self.dir / "p" / "index.bin").unlink()      # (a crash between the two renames)
        self.assertEqual(sorted(ProjectIndex.load(self.dir / "p", "/r").files), ["a"])

    def test_a_file_larger_than_its_head_allows_is_refused_unread(self):
        p = ProjectIndex(self.dir / "p", "/r")
        p.fit(2, 8)
        p.set_read("a", {"sha256": "x"}, shares(2, 8, {1: 1.0}))
        p.save()
        path = self.dir / "p" / "index.bin"
        raw = path.read_bytes()
        path.write_bytes(raw + b"\0")                 # longer than its head says
        self.assertEqual(ProjectIndex.load(self.dir / "p", "/r").files, {})
        path.write_bytes(raw[:4] + struct.pack("<II", 1, 1 << 30) + b"{}")   # a head past the bound: not read
        self.assertEqual(ProjectIndex.load(self.dir / "p", "/r").files, {})

    def test_saves_from_several_threads_never_tear_the_file(self):
        p = ProjectIndex(self.dir / "p", "/r")
        p.fit(48, 512)
        rng = np.random.default_rng(2)
        errors = []

        def churn(k):
            try:
                for i in range(15):
                    p.set_read(f"f{k}_{i}", {"sha256": str(i)}, rng.random(48 * 512).astype(np.float32))
                    p.save()
            except Exception as e:                    # pragma: no cover - the failure being tested for
                errors.append(e)

        threads = [threading.Thread(target=churn, args=(k,)) for k in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])
        p.save()
        q = ProjectIndex.load(self.dir / "p", "/r")
        self.assertEqual(len(q.files), 60)
        self.assertEqual(sorted(x.name for x in (self.dir / "p").iterdir()), ["index.bin", "index.bin.bak", "meta.json"])

    def facts(self, root: Path, rel: str, text: str = "x\n") -> dict:
        """A file written under `root` and the facts the indexer records for it."""
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
        st = os.stat(root / rel)
        return {"sha256": rel, "size": st.st_size, "mtime": st.st_mtime}

    def test_aggregates_and_the_lookup_chain(self):
        root = self.dir / "r"
        p = ProjectIndex(self.dir / "p", str(root))
        p.fit(2, 8)
        a, b, x = shares(2, 8, {1: 1.0, 9: 1.0}), shares(2, 8, {2: 1.0, 10: 1.0}), shares(2, 8, {5: 1.0, 13: 1.0})
        for rel, v in (("src/a.cpp", a), ("src/b.cpp", b), ("docs/x.md", x)):
            p.set_read(rel, self.facts(root, rel), v)
        np.testing.assert_allclose(p.folder_vector("src"), (a + b) / 2)
        root = (a + b + x) / 3
        np.testing.assert_allclose(p.root_vector(), root, rtol=1e-6)
        want, used = p.want([("file", "src/a.cpp")], files=True)
        np.testing.assert_allclose(want, a + 0.25 * root, rtol=1e-3)
        self.assertEqual(used, ["src/a.cpp"])
        want, used = p.want([("file", "src/new.cpp"), ("dir", "docs")], files=True)   # its folder, then a folder
        np.testing.assert_allclose(want, (a + b) / 2 + 0.5 * x + 0.25 * root, rtol=1e-3)
        self.assertEqual(used, ["src/new.cpp", "docs"])
        want, used = p.want([("file", "src/a.cpp")], files=False)                    # the project's alone
        np.testing.assert_allclose(want, root, rtol=1e-6)
        self.assertEqual(used, [])
        p.learn([], b)                                # once learned, the project's vector is its requests'
        np.testing.assert_allclose(p.root_vector(), b, rtol=1e-3)
        p.learn([], a)
        np.testing.assert_allclose(p.root_vector(), 0.8 * b + 0.2 * a, rtol=1e-3)

    def test_a_named_file_counts_as_it_is_on_disk(self):
        root = self.dir / "r"
        p = ProjectIndex(self.dir / "p", str(root))
        p.fit(2, 8)
        a, b = shares(2, 8, {1: 1.0, 9: 1.0}), shares(2, 8, {2: 1.0, 10: 1.0})
        p.set_read("src/a.cpp", self.facts(root, "src/a.cpp"), a)
        p.set_read("src/b.cpp", self.facts(root, "src/b.cpp"), b)
        np.testing.assert_allclose(p.named_vector("src/a.cpp"), a, rtol=1e-3)
        (root / "src" / "a.cpp").write_text("edited since the read\n")
        self.assertIsNone(p.named_vector("src/a.cpp"))                     # its read no longer describes it
        want, used = p.want([("file", "src/a.cpp")], files=True)            # so its folder stands in
        np.testing.assert_allclose(want, (a + b) / 2 + 0.25 * p.root_vector(), rtol=1e-3)
        p.learn(["src/a.cpp"], b)
        np.testing.assert_allclose(p.named_vector("src/a.cpp"), b, rtol=1e-3)   # what work on it routed to stays
        (root / "src" / "a.cpp").unlink()
        self.assertIsNone(p.named_vector("src/a.cpp"))                     # gone: nothing of it counts

    def test_indexed_files_take_the_place_of_learned_only_ones(self):
        p = ProjectIndex(self.dir / "p", "/r")
        p.fit(2, 8)
        with mock.patch("serve.index.store.MAX_FILES", 3):
            p.learn(["x", "y"], shares(2, 8, {1: 1.0}))
            p.learn(["y"], shares(2, 8, {1: 1.0}))
            p.set_read("a", {"sha256": "a"}, shares(2, 8, {2: 1.0}))
            p.set_read("b", {"sha256": "b"}, shares(2, 8, {2: 1.0}))   # takes x's place: the least learned
            self.assertEqual(sorted(p.files), ["a", "b", "y"])
            p.set_read("c", {"sha256": "c"}, shares(2, 8, {2: 1.0}))
            self.assertEqual(sorted(p.files), ["a", "b", "c"])
            p.set_read("d", {"sha256": "d"}, shares(2, 8, {2: 1.0}))   # every place an indexed file's: refused
            p.learn(["z"], shares(2, 8, {1: 1.0}))
            self.assertEqual(sorted(p.files), ["a", "b", "c"])

    def test_the_top_of_each_layer_is_kept(self):
        dense = shares(2, 200, {i: float(i + 1) for i in range(400)})
        idx, w = sparse_top(dense, 2, 200, TOP)
        self.assertEqual(len(idx), 2 * TOP)
        self.assertEqual(set(idx.tolist()), set(range(200 - TOP, 200)) | set(range(400 - TOP, 400)))

    def test_opening_replies_are_learned_apart_and_saved(self):
        p = ProjectIndex(self.dir / "p", "/work/proj")
        p.fit(2, 8)
        self.assertIsNone(p.opening_vector())
        p.learn([], shares(2, 8, {0: 1.0, 8: 1.0}), opens=True)
        p.learn([], shares(2, 8, {5: 1.0, 13: 1.0}))                    # a reply after a tool call
        self.assertEqual((p.learned, p.opened), (2, 1))
        self.assertEqual(np.flatnonzero(p.opening_vector()).tolist(), [0, 8])
        self.assertEqual(np.flatnonzero(p.root_vector()).tolist(), [0, 5, 8, 13])
        p.learn_past(shares(2, 8, {1: 1.0, 9: 1.0}), shares(2, 8, {0: 1.0, 8: 1.0}))
        p.save()
        q = ProjectIndex.load(self.dir / "p", "/work/proj")
        self.assertEqual((q.opened, len(q.past)), (1, 1))
        np.testing.assert_allclose(q.opening_vector(), p.opening_vector(), atol=1e-3)
        np.testing.assert_allclose(q.past_vector(shares(2, 8, {1: 1.0, 9: 1.0})), shares(2, 8, {0: 1.0, 8: 1.0}),
                                   atol=1e-3)
        q.fit(4, 8)                                                     # another model: all of it starts again
        self.assertEqual((q.opened, q.past, q.opening_vector()), (0, [], None))

    def test_past_replies_weigh_by_how_alike_their_messages_are(self):
        p = ProjectIndex(self.dir / "p", "/work/proj")
        p.fit(2, 8)
        self.assertIsNone(p.past_vector(shares(2, 8, {1: 1.0})))        # nothing kept yet
        p.learn_past(shares(2, 8, {1: 1.0, 9: 1.0}), shares(2, 8, {0: 1.0, 8: 1.0}))
        p.learn_past(shares(2, 8, {2: 1.0, 10: 1.0}), shares(2, 8, {7: 1.0, 15: 1.0}))
        # a message that reads like the first one: the first reply's routing, next to none of the second's
        near = p.past_vector(shares(2, 8, {1: 9.0, 2: 1.0, 9: 9.0, 10: 1.0}))
        self.assertGreater(near[0], 0.99)
        self.assertLess(near[7], 0.01)
        # one that reads like both alike: both, evenly
        even = p.past_vector(shares(2, 8, {1: 1.0, 2: 1.0, 9: 1.0, 10: 1.0}))
        self.assertAlmostEqual(float(even[0]), float(even[7]), places=5)
        # one like neither still gets a blend: the weights are relative to the best
        self.assertAlmostEqual(float(p.past_vector(shares(2, 8, {4: 1.0}))[:8].sum()), 1.0, places=5)
        for _ in range(MAX_PAST + 3):
            p.learn_past(shares(2, 8, {3: 1.0}), shares(2, 8, {3: 1.0}))
        self.assertEqual(len(p.past), MAX_PAST)                          # the oldest went first
        self.assertEqual(float(p.past_vector(shares(2, 8, {1: 1.0}))[0]), 0.0)


class Paths(unittest.TestCase):
    FILES = ["src/glob.cpp", "src/platform/win32_backend.cpp", "tests/README.md", "docs/README.md", "include/tw/glob.hpp"]

    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root, True)
        self.p = ProjectIndex(self.root / ".idx", str(self.root))
        self.p.fit(2, 8)
        for rel in self.FILES:
            self.p.set_read(rel, {"sha256": rel}, shares(2, 8, {1: 1.0}))

    def found(self, req):
        return paths_in_play(texts_in_play(req), self.p.names(), str(self.root))

    def test_user_text_then_tool_calls_newest_first(self):
        req = {"messages": [
            {"role": "user", "content": "open the old one"},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "read", "arguments": '{"path": "src/glob.cpp"}'}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "include/tw/glob.hpp is not named here"},
            {"role": "user", "content": "now fix win32_backend.cpp:42, and README.md."}]}
        self.assertEqual(self.found(req), [("file", "src/platform/win32_backend.cpp"), ("file", "src/glob.cpp")])

    def test_exact_paths_folders_and_absolute_ones(self):
        inside = str(self.root / "docs" / "README.md")
        req = {"messages": [{"role": "user", "content": f"see ./docs/README.md and src/platform/ and {inside} "
                                                        f"but not /elsewhere/src/glob.cpp"}]}
        self.assertEqual(self.found(req), [("file", "docs/README.md"), ("dir", "src/platform")])

    def test_anthropic_and_responses_shapes(self):
        anth = {"messages": [{"role": "assistant", "content": [
                    {"type": "tool_use", "id": "t", "name": "Read", "input": {"file_path": "include/tw/glob.hpp"}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": "src/glob.cpp"}]}]}
        self.assertEqual(self.found(anth), [("file", "include/tw/glob.hpp")])
        resp = {"input": [{"role": "user", "content": [{"type": "input_text", "text": "look"}]},
                          {"type": "function_call", "name": "shell", "arguments": '{"cmd": ["cat", "src/glob.cpp"]}'}]}
        self.assertEqual(self.found(resp), [("file", "src/glob.cpp")])

    def test_a_file_on_disk_the_index_does_not_hold(self):
        (self.root / "new").mkdir()
        (self.root / "new" / "thing.py").write_text("x = 1\n")
        self.assertEqual(self.found({"messages": [{"role": "user", "content": "edit new/thing.py"}]}),
                         [("file", "new/thing.py")])
        self.assertEqual(self.found({"messages": [{"role": "user", "content": "edit ../thing.py"}]}), [])

    def test_words_with_trailing_punctuation_are_plain_words(self):
        (self.root / "docs").mkdir(exist_ok=True)
        for name in ("LICENSE", "Makefile"):
            (self.root / name).write_text("x\n")
        self.p.set_read("Makefile", {"sha256": "m"}, shares(2, 8, {1: 1.0}))
        req = {"messages": [{"role": "user", "content": "Update the docs. See LICENSE. Then Makefile: done."}]}
        self.assertEqual(self.found(req), [])
        self.assertEqual(self.found({"messages": [{"role": "user", "content": "see docs/ and ./Makefile"}]}),
                         [("dir", "docs"), ("file", "Makefile")])

    def test_responses_tool_calls_count_by_turn(self):
        def call(path):
            return {"type": "function_call", "name": "read", "arguments": json.dumps({"path": path})}

        def out():
            return {"type": "function_call_output", "output": "ok"}

        items = [{"role": "user", "content": "go"}]
        for path in ("src/glob.cpp", "include/tw/glob.hpp", "docs/README.md", "tests/README.md"):
            items += [call(path), out()]
        found = self.found({"input": items})
        self.assertEqual(found, [("file", "tests/README.md"), ("file", "docs/README.md"),
                                 ("file", "include/tw/glob.hpp")])          # the last three turns only

    def test_the_words_of_a_request_are_capped_together(self):
        texts = ["word " * 3000, "word " * 3000 + " src/glob.cpp"]
        self.assertEqual(paths_in_play(texts, self.p.names(), str(self.root)), [])

    def test_at_most_eight(self):
        many = " ".join(f"f{i}.txt" for i in range(20))
        for i in range(20):
            self.p.set_read(f"f{i}.txt", {"sha256": str(i)}, shares(2, 8, {1: 1.0}))
        self.assertEqual(len(self.found({"messages": [{"role": "user", "content": many}]})), 8)


class Walk(unittest.TestCase):
    def test_secrets_binaries_and_other_encodings_are_not_read(self):
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root, True)
        files = {"src/a.py": b"x = 1\n", ".env.local": b"KEY=1\n", "keys/server.pem": b"-", "aws_secret.txt": b"s",
                 "id_rsa": b"k", ".hidden/x.py": b"y = 2\n", "blob.bin": b"\x00\x01", "latin.txt": b"caf\xe9\n"}
        for rel, data in files.items():
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).write_bytes(data)
        self.assertTrue(denied(".ssh/config") and denied("a/My_Credentials.json") and not denied("src/key_test.py"))
        rels = project_files(str(root), 100)
        self.assertEqual(rels, ["blob.bin", "latin.txt", "src/a.py"])       # names first, content when read
        self.assertEqual([read_text(str(root / r))[0] is not None for r in rels], [False, False, True])
        self.assertEqual(project_files(str(root), 1), ["blob.bin"])

    def test_links_out_of_the_root_are_never_followed(self):
        base = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, base, True)
        root, outside = base / "proj", base / "outside"
        (root / "src").mkdir(parents=True)
        (root / "src" / "a.py").write_text("x = 1\n")
        outside.mkdir()
        (outside / "private.txt").write_text("not the project's\n")
        made = 0
        try:
            os.symlink(outside / "private.txt", root / "notes.txt")
            made += 1
        except (OSError, NotImplementedError):
            pass                                           # no right to make links here
        try:
            import _winapi                                 # a junction, which os.walk enters as a folder
            _winapi.CreateJunction(str(outside), str(root / "linked"))
            made += 1
        except (ImportError, AttributeError, OSError):
            pass
        if not made:
            self.skipTest("neither a symbolic link nor a junction can be made here")
        self.assertEqual(project_files(str(root), 100), ["src/a.py"])

    def test_the_walk_stops_at_the_limit_and_skips_dependency_folders(self):
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root, True)
        for rel in ("node_modules/pkg/index.js", "a/1.txt", "a/2.txt", "b/3.txt", "c.txt"):
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).write_text("x\n")
        self.assertEqual(project_files(str(root), 100), ["c.txt", "a/1.txt", "a/2.txt", "b/3.txt"])
        self.assertEqual(project_files(str(root), 2), ["c.txt", "a/1.txt"])
        stop = threading.Event()
        stop.set()
        self.assertEqual(project_files(str(root), 100, stop), [])

    @unittest.skipIf(shutil.which("git") is None, "git is not installed")
    def test_a_work_tree_lists_what_git_does(self):
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root, True)
        subprocess.run(["git", "init", "-q", str(root)], check=True)
        (root / ".gitignore").write_text("build/\n")
        (root / "build").mkdir()
        (root / "build" / "out.txt").write_text("x\n")
        (root / "main.c").write_text("int main(void) { return 0; }\n")
        self.assertEqual(project_files(str(root), 100), [".gitignore", "main.c"])


class Config(unittest.TestCase):
    def test_true_takes_the_model_cache_folder(self):
        cdir = Path("/cache/model")
        self.assertEqual(with_index_dir(["--expert-index", "--kv", "int8"], cdir),
                         ["--expert-index", str(cdir / "expert-index"), "--kv", "int8"])
        self.assertEqual(with_index_dir(["--expert-index"], cdir), ["--expert-index", str(cdir / "expert-index")])
        self.assertEqual(with_index_dir(["--expert-index", "D:/mine"], cdir), ["--expert-index", "D:/mine"])
        self.assertEqual(with_index_dir(["--kv", "int8"], cdir), ["--kv", "int8"])

    def test_an_engine_without_the_flag_stops_the_start(self):
        with self.assertRaises(ValueError):
            check_engine_flags(["--expert-index", "x"], {"--kv"}, "models[0]")


SCRIPT = "a reply that runs on for well over sixteen tokens of decode routing"


class IndexServer(unittest.TestCase):
    """The server with the mock engine and an index directory, and a small project on disk."""
    BATCH = 0                                              # the mock engine's batch slots

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.proj = self.tmp / "proj"
        for rel, text in (("src/a.cpp", "int a;\n"), ("src/b.cpp", "int b;\n"), ("docs/n.md", "# notes\n"),
                          (".env", "KEY=1\n")):
            (self.proj / rel).parent.mkdir(parents=True, exist_ok=True)
            (self.proj / rel).write_text(text)
        self.tok = ByteTokenizer()
        self.engine = MockEngine(self.tok, SCRIPT, max_context=4096, index_dir=self.tmp / "idx", batch=self.BATCH)
        self.svc = Service(self.engine, self.tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        self.svc.answer_room = 0
        self.addCleanup(self.svc.index.close)
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def call(self, method, path, body=None, headers=None):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode() if body is not None else None,
                                     headers={"Content-Type": "application/json", **(headers or {})}, method=method)
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read())

    def chat(self, content, project=True, path="/v1/chat/completions", **more):
        head = {"x-basalt-project": str(self.proj)} if project else {}
        return self.call("POST", path, {"model": "basalt", "messages": [{"role": "user", "content": content}], **more},
                         head)

    def test_a_request_in_a_project_reports_its_routing_and_teaches_the_index(self):
        status, _ = self.chat("what does src/a.cpp do")
        self.assertEqual(status, 200)
        name = self.engine.requests[-1][1].get("route")
        self.assertTrue(name)
        self.assertFalse((self.tmp / "idx" / f"{name}.route").exists())      # read and removed
        p = self.svc.index.project(str(self.proj))
        self.assertEqual((p.learned, p.files["src/a.cpp"]["learned"]), (1, 1))
        self.svc.index.save_all()
        self.assertTrue(list((self.tmp / "idx" / "projects").glob("*/index.bin")))
        self.assertEqual(sorted(str(x.relative_to(self.proj)).replace("\\", "/") for x in self.proj.rglob("*")
                                if x.is_file()), [".env", "docs/n.md", "src/a.cpp", "src/b.cpp"])   # nothing written there
        self.chat("no project")
        self.chat("again", project=False)
        self.assertNotIn("route", self.engine.requests[-1][1])
        self.call("POST", "/v1/messages", {"model": "basalt", "max_tokens": 64, "project": str(self.proj),
                                           "messages": [{"role": "user", "content": "the body names it"}]})
        self.assertIn("route", self.engine.requests[-1][1])

    def test_a_fork_teaches_nothing(self):
        status, _ = self.chat("which files will src/a.cpp need", fork=True)
        self.assertEqual(status, 200)
        self.assertNotIn("route", self.engine.requests[-1][1])
        self.assertEqual(self.svc.index.project(str(self.proj)).learned, 0)
        self.chat("what does src/a.cpp do", fork=False)
        self.assertEqual(self.svc.index.project(str(self.proj)).learned, 1)

    # ---- the kinds lookup: placements made while a message is written ----

    def turn(self, text, after_tool=False, **more):
        """A request that opens the turn of user message `text`, or (`after_tool`) the one after its tool call."""
        messages = [{"role": "user", "content": text}]
        if after_tool:
            call = {"id": "c1", "type": "function", "function": {"name": "read", "arguments": "{}"}}
            messages += [{"role": "assistant", "content": "", "tool_calls": [call]},
                         {"role": "tool", "tool_call_id": "c1", "content": "int a;"}]
        return self.call("POST", "/v1/chat/completions", {"model": "basalt", "messages": messages, **more},
                         {"x-basalt-project": str(self.proj)})

    def test_only_the_reply_that_opens_a_turn_teaches_the_opening_entries(self):
        index = self.svc.index
        self.turn("what does src/a.cpp do")                              # the lookup is off: nothing is told apart
        p = index.project(str(self.proj))
        self.assertEqual((p.learned, p.opened, index.general), (1, 0, None))
        index.kinds_lookup = True
        self.turn("and src/b.cpp")
        self.turn("and src/b.cpp", after_tool=True)                      # the same turn goes on
        self.assertEqual((p.learned, p.opened, index.general.opened), (3, 1, 1))
        self.turn("a new message")
        self.assertEqual((p.opened, index.general.opened), (2, 2))
        index.save_all()
        self.assertTrue((self.tmp / "idx" / "general" / "index.bin").is_file())
        self.assertEqual(index.status()["kinds_lookup"], True)

    def test_a_draft_places_for_the_reply_that_will_open_the_turn(self):
        index = self.svc.index
        index.kinds_lookup = True
        head = {"x-basalt-project": str(self.proj)}
        draft = {"model": "basalt", "messages": [{"role": "user", "content": "how does src/b"}]}
        status, body = self.call("POST", "/v1/ahead/prefill", draft, head)
        self.assertEqual((status, body["status"]), (200, "done"))
        self.assertEqual(body["placement"]["status"], "no_index")        # (another project's engine: nothing learned)
        self.turn("hello")
        # the engine works on this project now, and the draft still places: the opening entries are another want
        status, body = self.call("POST", "/v1/ahead/prefill", draft, head)
        self.assertEqual((status, body["placement"]["status"]), (200, "placed"))
        self.assertEqual((body["placement"]["parts"], body["placement"]["paths"]), (["opening", "opening:all"], []))
        places = len(self.engine.places)
        status, body = self.call("POST", "/v1/ahead/prefill", draft, head)
        self.assertEqual((body["placement"]["status"], len(self.engine.places)), ("kept", places))
        # a project nothing was learned in gets every project's opening replies
        other = self.tmp / "other"
        other.mkdir()
        status, body = self.call("POST", "/v1/ahead/prefill", draft, {"x-basalt-project": str(other)})
        self.assertEqual((body["placement"]["status"], body["placement"]["parts"]), ("placed", ["opening:all"]))

    def test_a_prediction_joins_the_placement_and_teaches_nothing(self):
        index = self.svc.index
        index.kinds_lookup = True
        self.turn("hello")
        p = index.project(str(self.proj))
        places = len(self.engine.places)
        status, _ = self.turn("which files will src/a.cpp need", fork=True)
        self.assertEqual(status, 200)
        self.assertEqual((p.learned, p.opened, index.general.opened), (1, 1, 1))
        self.assertEqual(len(index.forecast), 1)
        session = next(iter(index.forecast))
        self.assertEqual(index.typing_want(p, None, session)[1], ["opening", "opening:all", "prediction"])
        self.assertEqual(index.typing_want(p, None, "another session")[1], ["opening", "opening:all"])
        start = time.monotonic()
        while len(self.engine.places) == places:                         # placed once the prediction ended
            self.assertLess(time.monotonic() - start, 5)
            time.sleep(0.005)
        self.turn("what does src/a.cpp do")                              # the turn it predicted: it is spent
        self.assertEqual(index.forecast, {})

    def test_a_message_signature_is_its_own_rows_only(self):
        index = self.svc.index
        index.kinds_lookup = True
        p = index.project(str(self.proj))
        p.fit(2, 8)
        part = {"rows": 10, "count": {1: 10.0, 9: 10.0}}
        index._add_signature("s", {"rows": 3, "count": {1: 3.0}}, 20)
        self.assertIsNone(index.signature("s", p))                       # too few rows to compare
        index._add_signature("s", part, 20)
        index._add_signature("s", {"rows": 400, "count": {2: 400.0}}, 20)   # a read of history too: adds nothing
        sig = index.signature("s", p)
        self.assertEqual(np.flatnonzero(sig).tolist(), [1, 9])
        index._add_signature("s", {"rows": 30, "count": {3: 30.0, 11: 30.0}}, 20)   # read again from its start
        self.assertEqual(np.flatnonzero(index.signature("s", p)).tolist(), [3, 11])
        # a turn no draft came before takes its signature from its request's own prompt read, and keeps the reply
        req = {"messages": [{"role": "user", "content": "explain the debouncer please"}]}
        ticket = index.ticket(index.context(str(self.proj), req), "t")
        self.assertEqual((ticket["opens"], ticket["own_sig"], ticket["sig"]), (True, True, None))
        write_route(self.tmp / "idx" / f"{ticket['name']}.route", 2, 8,
                    [{"rows": 12, "count": {4: 12.0, 12: 12.0}}, {"rows": 40, "count": {2: 40.0, 10: 40.0}}], 0)
        index.took(ticket)
        index.finished(ticket)
        self.assertEqual(np.flatnonzero(ticket["sig"]).tolist(), [4, 12])
        self.assertEqual(len(index.general.past), 1)
        self.assertGreater(index.general.past_vector(ticket["sig"])[2], 0.99)
        self.assertEqual(index.typing_want(p, ticket["sig"], "t")[1], ["opening", "opening:all", "alike"])

    def test_mixed_and_throwaway_routes_teach_nothing(self):
        index = self.svc.index
        for flags in (1, 2):
            ticket = index.ticket(index.context(str(self.proj), {}))
            write_route(self.tmp / "idx" / f"{ticket['name']}.route", 2, 8,
                        [{"rows": 3, "count": {1: 3.0}}, {"rows": 40, "count": {2: 40.0}}], flags)
            index.took(ticket)
            index.finished(ticket)
            self.assertTrue(ticket["skip"])
        self.assertEqual(index.project(str(self.proj)).learned, 0)

    def test_an_announce_places_the_project(self):
        status, body = self.call("POST", "/v1/project/open", {"path": str(self.proj)})
        self.assertEqual((status, body["status"]), (200, "no_index"))      # nothing learned or read yet
        self.chat("hello")
        self.svc.index.current = None                                       # the engine went to another project
        # a folder under a project that only learned is a project of its own: nothing to place there yet
        status, body = self.call("POST", "/v1/project/open", {"path": str(self.proj / "src")})
        self.assertEqual((status, body["status"], body["root"]), (200, "no_index", os.path.realpath(self.proj / "src")))
        status, body = self.call("POST", "/v1/project/open", {"path": str(self.proj)})
        self.assertEqual((status, body["status"], body["root"]), (200, "placed", os.path.realpath(self.proj)))
        self.assertGreater(body["moved"], 0)
        self.assertEqual(len(self.engine.places), 1)
        self.assertEqual(self.call("POST", "/v1/project/open", {"path": str(self.proj)})[1]["status"], "kept")
        self.assertEqual(self.call("POST", "/v1/project/open", {"path": str(self.tmp / "missing")})[0], 400)
        self.chat("next")
        self.assertEqual(self.svc.history[-1]["placement"]["moved"], body["moved"])   # the request after it says so

    def test_a_placement_asks_for_a_share_of_the_slots_a_layer_has(self):
        index = self.svc.index
        self.assertEqual(index.top(48), TOP)                                # the engine names no slots: a vector's width
        for slots, top in ((48 * 192, 128), (48 * 191 + 11, 128), (48 * 81, 54), (48 * 12 + 1, 9), (1, 1),
                           (48 * 4096, TOP), (0, TOP), (True, TOP), ("9", TOP)):
            self.engine.info["expert_slots"] = slots
            self.assertEqual(index.top(48), top, slots)
        self.assertEqual(index.top(0), TOP)
        # the want a placement sends names no more than that of any layer
        self.chat("hello")
        index.current = None
        p = index.project(str(self.proj))
        whole, _, _ = index.want(p, [], top=TOP)
        widest = max(Counter(i // p.experts for i in whole["count"]).values())
        self.assertGreater(widest, 2)
        self.engine.info["expert_slots"] = 3 * p.layers                     # three slots a layer: two of them
        status, body = self.call("POST", "/v1/project/open", {"path": str(self.proj)})
        self.assertEqual((status, body["status"]), (200, "placed"))
        sent = self.engine.places[-1]
        self.assertEqual(max(Counter(i // sent["experts"] for i in sent["count"]).values()), 2)
        self.assertTrue(set(sent["count"]) <= set(whole["count"]))

    def test_a_small_card_gives_up_any_slot_to_a_placement(self):
        index = self.svc.index
        self.assertIsNone(index.hot(48))                                    # the engine names no slots: its own bar
        for slots, hot in ((48 * TOP, None), (48 * 191 + 11, None), (48 * TOP - 1, math.inf), (48 * 68 + 29, math.inf),
                           (1, math.inf), (0, None), (True, None), ("9", None)):
            self.engine.info["expert_slots"] = slots
            self.assertEqual(index.hot(48), hot, slots)
        self.assertIsNone(index.hot(0))
        # the placement the server sends carries it
        self.chat("hello")
        index.current = None
        p = index.project(str(self.proj))
        self.engine.info["expert_slots"] = 3 * p.layers
        self.assertEqual(self.call("POST", "/v1/project/open", {"path": str(self.proj)})[1]["status"], "placed")
        self.assertEqual(self.engine.place_hot, math.inf)
        self.engine.info["expert_slots"] = TOP * p.layers                   # a card that holds a vector's width
        index.placed_key = None
        self.assertEqual(self.call("POST", "/v1/project/open", {"path": str(self.proj)})[1]["status"], "placed")
        self.assertIsNone(self.engine.place_hot)

    def test_a_request_stops_a_placement(self):
        self.chat("hello")
        self.engine.place_s = 10.0
        out = {}
        t = threading.Thread(target=lambda: out.update(body=self.call("POST", "/v1/project/open",
                                                                       {"path": str(self.proj)})[1]))
        start = time.monotonic()
        t.start()
        while not self.engine.places:
            self.assertLess(time.monotonic() - start, 5)
            time.sleep(0.005)
        status, _ = self.chat("a real request")
        t.join(5)
        self.assertEqual(status, 200)
        self.assertLess(time.monotonic() - start, 5)
        self.assertEqual(out["body"]["status"], "stopped")
        self.assertEqual(self.svc.index.stats["stopped"], 1)

    def test_a_draft_in_another_project_places_it(self):
        self.chat("hello")
        self.svc.index.current = None
        head = {"x-basalt-project": str(self.proj)}
        draft = {"model": "basalt", "messages": [{"role": "user", "content": "how does src/b"}]}
        status, body = self.call("POST", "/v1/ahead/prefill", draft, head)
        self.assertEqual((status, body["status"], body["placement"]["status"]), (200, "done", "placed"))
        status, body = self.call("POST", "/v1/ahead/prefill", draft, head)   # the engine works on it now
        self.assertNotIn("placement", body)

    def test_the_indexer_reads_once_and_then_only_what_changed(self):
        status, body = self.call("POST", "/v1/project/index", {"path": str(self.proj)})
        self.assertEqual((status, body["status"]), (202, "started"))        # the files are listed in the run's thread
        s = self.wait_index()
        self.assertEqual((s["state"], s["total"], s["done"], s["unchanged"], len(self.engine.index_reads)),
                         ("done", 3, 3, 0, 3))                              # .env is never read
        self.assertTrue(all(r[1]["keep"] is False for r in self.engine.index_reads))
        p = self.svc.index.project(str(self.proj))
        self.assertEqual(sorted(p.files), ["docs/n.md", "src/a.cpp", "src/b.cpp"])
        self.assertIsNotNone(p.root_vector())
        self.call("POST", "/v1/project/index", {"path": str(self.proj)})
        self.assertEqual((self.wait_index()["unchanged"], len(self.engine.index_reads)), (3, 3))
        (self.proj / "src" / "b.cpp").write_text("int b = 2;\n")
        (self.proj / "docs" / "n.md").unlink()
        self.call("POST", "/v1/project/index", {"path": str(self.proj)})
        s = self.wait_index()
        self.assertEqual((s["unchanged"], s["removed"], len(self.engine.index_reads)), (1, 1, 4))
        self.assertEqual(self.call("GET", "/v1/project/index?path=" + urllib.parse.quote(str(self.tmp)))[1]["state"],
                         "idle")
        # an indexed project takes in the folders under it; a folder named for the indexer is indexed itself
        status, body = self.call("POST", "/v1/project/open", {"path": str(self.proj / "src")})
        self.assertEqual(body["root"], os.path.realpath(self.proj))
        status, body = self.call("POST", "/v1/project/index", {"path": str(self.proj / "src")})
        self.assertEqual(body["root"], os.path.realpath(self.proj / "src"))
        q = "/v1/project/index?path=" + urllib.parse.quote(str(self.proj / "src"))
        end = time.monotonic() + 10
        while self.call("GET", q)[1]["state"] == "reading":
            self.assertLess(time.monotonic(), end)
            time.sleep(0.02)
        self.assertEqual(sorted(self.svc.index.project(str(self.proj / "src")).files), ["a.cpp", "b.cpp"])

    def test_the_indexer_stops_and_gives_way(self):
        self.engine.read_s = 10.0
        self.call("POST", "/v1/project/index", {"path": str(self.proj)})
        start = time.monotonic()
        while not self.engine.reading.is_set():
            self.assertLess(time.monotonic() - start, 5)
            time.sleep(0.005)
        status, _ = self.chat("a request while it reads")         # stops the read; it is read again later
        self.assertEqual(status, 200)
        status, body = self.call("DELETE", "/v1/project/index?path=" + urllib.parse.quote(str(self.proj)))
        self.assertEqual((status, body["state"]), (200, "stopped"))
        self.assertLess(time.monotonic() - start, 8)
        self.assertEqual(self.svc.index.project(str(self.proj)).files, {})

    def test_a_folder_without_an_index_never_takes_in_the_projects_under_it(self):
        index = self.svc.index
        self.chat("in the parent", project=False)
        self.call("POST", "/v1/chat/completions", {"model": "basalt", "messages": [{"role": "user", "content": "x"}]},
                  {"x-basalt-project": str(self.tmp)})                # a request names the parent once
        self.call("POST", "/v1/project/open", {"path": str(self.tmp)})
        index.save_all()
        self.chat("in the project")
        self.assertEqual(index.project(str(self.proj)).root, os.path.realpath(self.proj))
        # a status look at a folder makes no index of it
        status, body = self.call("GET", "/v1/project/index?path=" + urllib.parse.quote(str(self.proj / "docs")))
        self.assertEqual((status, body["state"], body["files"]), (200, "idle", 0))
        self.assertNotIn(os.path.normcase(os.path.realpath(self.proj / "docs")).replace("\\", "/"), index.projects)

    def test_the_home_folder_and_file_system_roots_are_no_project(self):
        index = self.svc.index
        root = os.path.abspath(os.sep)
        for folder in (os.path.expanduser("~"), root):
            self.assertIsNone(index.project(folder))
            self.assertEqual(self.call("POST", "/v1/project/open", {"path": folder})[0], 400)
            self.assertEqual(self.call("POST", "/v1/project/index", {"path": folder})[0], 400)
            self.assertEqual(self.call("GET", "/v1/project/index?path=" + urllib.parse.quote(folder))[0], 400)
        status, _ = self.call("POST", "/v1/chat/completions",
                              {"model": "basalt", "messages": [{"role": "user", "content": "hi"}]},
                              {"x-basalt-project": os.path.expanduser("~")})
        self.assertEqual(status, 200)
        self.assertNotIn("route", self.engine.requests[-1][1])          # the request runs, in no project

    def test_the_indexer_needs_the_conversation_cache(self):
        self.engine.parks_conversations = False
        status, body = self.call("POST", "/v1/project/index", {"path": str(self.proj)})
        self.assertEqual(status, 400)
        self.assertIn("conversation cache", body["error"]["message"])
        self.assertEqual(self.engine.index_reads, [])

    def test_the_indexer_waits_when_the_engine_cannot_read(self):
        calls = []

        def refuse(*a, **k):                                 # the engine asleep, or the router's turn refused
            calls.append(time.monotonic())
            return None

        with mock.patch.object(self.svc, "index_read", refuse), mock.patch("serve.index.manager.INDEX_IDLE_S", 0.2):
            self.call("POST", "/v1/project/index", {"path": str(self.proj)})
            time.sleep(0.9)
            self.call("DELETE", "/v1/project/index?path=" + urllib.parse.quote(str(self.proj)))
        self.assertGreater(len(calls), 0)
        self.assertLessEqual(len(calls), 5)                  # one try per wait, not a busy loop

    def test_a_rerun_drops_excluded_and_unreadable_files(self):
        self.call("POST", "/v1/project/index", {"path": str(self.proj)})
        self.wait_index()
        (self.proj / "src" / "b.cpp").write_bytes(b"\x00binary now")
        self.call("POST", "/v1/project/index", {"path": str(self.proj)})
        s = self.wait_index()
        p = self.svc.index.project(str(self.proj))
        self.assertEqual((sorted(p.files), s["removed"]), (["docs/n.md", "src/a.cpp"], 1))
        self.call("POST", "/v1/project/index", {"path": str(self.proj), "max_files": 1})
        self.wait_index()
        self.assertEqual(sorted(p.files), ["docs/n.md"])               # past max_files: out too

    def test_projects_and_runs_stay_bounded(self):
        index = self.svc.index
        folders = []
        for i in range(6):
            f = self.tmp / f"p{i}"
            (f / "src").mkdir(parents=True)
            (f / "src" / "m.cpp").write_text(f"int m{i};\n")
            folders.append(f)
        with mock.patch("serve.index.manager.MAX_LOADED", 2), mock.patch("serve.index.manager.MAX_SAVED", 3), \
                mock.patch("serve.index.manager.RUN_KEEP_S", 0.0):
            for f in folders:
                self.call("POST", "/v1/project/index", {"path": str(f)})
                q = "/v1/project/index?path=" + urllib.parse.quote(str(f))
                end = time.monotonic() + 10
                while self.call("GET", q)[1]["state"] == "reading":
                    self.assertLess(time.monotonic(), end)
                    time.sleep(0.02)
            self.assertEqual(len(index.projects), 2)
            self.assertLessEqual(len(index.runs), 2)           # finished runs go at the next start
            saved = list((self.tmp / "idx" / "projects").glob("*/meta.json"))
            self.assertEqual(len(saved), 3)                    # of 6 indexed: the least recently updated went

    def wait_index(self):
        q = "/v1/project/index?path=" + urllib.parse.quote(str(self.proj))
        end = time.monotonic() + 10
        while True:
            status, s = self.call("GET", q)
            self.assertEqual(status, 200)
            if s["state"] != "reading":
                return s
            self.assertLess(time.monotonic(), end, s)
            time.sleep(0.02)

    def test_metrics_status_and_capability(self):
        self.chat("hello")
        self.svc.index.current = None
        self.call("POST", "/v1/project/open", {"path": str(self.proj)})
        req = urllib.request.Request(self.base + "/metrics?format=prometheus")
        with urllib.request.urlopen(req, timeout=10) as r:
            text = r.read().decode()
        for name, value in (("placements_total", " 1"), ("moved_total", " "), ("place_seconds_total", " "),
                            ("stopped_total", " 0"), ("files", " "), ("learned_total", " 1")):
            self.assertIn(f'basalt_expert_index_{name}{{model_name="basalt"}}{value}', text)
        status = self.call("GET", "/v1/status")[1]["expert_index"]
        self.assertEqual((status["placements"], status["current"] is not None), (1, True))
        caps = self.call("GET", "/props")[1]["basalt"]["capabilities"]
        self.assertIn("expert_index", caps)

    def test_without_the_index_nothing_is_sent_and_the_routes_say_so(self):
        engine = MockEngine(self.tok, SCRIPT, max_context=4096)
        svc = Service(engine, self.tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        self.assertIsNone(svc.index)
        httpd = serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        req = urllib.request.Request(base + "/v1/chat/completions", headers={"Content-Type": "application/json",
                                                                             "x-basalt-project": str(self.proj)},
                                     data=json.dumps({"model": "basalt", "messages": [{"role": "user",
                                                                                       "content": "hi"}]}).encode())
        with urllib.request.urlopen(req, timeout=10):
            pass
        self.assertNotIn("route", engine.requests[-1][1])
        req = urllib.request.Request(base + "/v1/project/open", data=json.dumps({"path": str(self.proj)}).encode(),
                                     headers={"Content-Type": "application/json"})
        with self.assertRaises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(req, timeout=10)
        self.assertEqual(e.exception.code, 400)
        e.exception.close()


class BatchIndexServer(IndexServer):
    """The same over a mock engine with batch slots, as Flash-Next serves: a request the index learns from, a fork, a
    placement and an index read run alone in a slot, and only when nothing else runs."""
    BATCH = 2

    def wait_running(self):
        end = time.monotonic() + 5
        while True:
            with self.engine.cv:
                if self.engine.busy:
                    return
            self.assertLess(time.monotonic(), end)
            time.sleep(0.005)

    def test_a_request_beside_another_teaches_nothing(self):
        self.engine.delay = 0.01
        out = {}
        first = threading.Thread(target=lambda: out.setdefault(
            "first", self.chat("what does src/a.cpp do", reasoning_effort="none")))
        first.start()
        self.wait_running()
        status, _ = self.chat("and src/b.cpp", reasoning_effort="none")
        first.join(30)
        self.assertEqual((out["first"][0], status), (200, 200))
        # the first ran alone until the second came, then beside it in the batch: both reports are mixed
        self.assertEqual(self.engine.alone, [True, False])
        p = self.svc.index.project(str(self.proj))
        self.assertEqual(p.learned, 0)
        self.chat("what does src/a.cpp do", reasoning_effort="none")   # alone from start to end: it teaches
        self.assertEqual((self.engine.alone[-1], p.learned), (True, 1))

    def test_a_request_that_waits_stops_a_lone_fork(self):
        self.engine.delay = 0.01
        out = {}
        fork = threading.Thread(target=lambda: out.setdefault(
            "fork", self.chat("which files", fork=True, reasoning_effort="none")))
        fork.start()
        self.wait_running()
        status, body = self.chat("a real request", project=False, reasoning_effort="none")
        fork.join(30)
        self.assertEqual((out["fork"][0], status), (200, 200))
        self.assertEqual(body["choices"][0]["message"]["content"], SCRIPT)
        cut = out["fork"][1]["choices"][0]["message"]["content"] or ""
        self.assertTrue(SCRIPT.startswith(cut) and len(cut) < len(SCRIPT), cut)
        self.assertEqual(self.engine.alone, [True, False])

    def test_idle_work_waits_for_no_request_running(self):
        self.chat("hello")
        self.svc.index.current = None
        with self.engine.cv:
            self.engine.busy = 1                           # a request decodes in a slot
        try:
            status, body = self.call("POST", "/v1/project/open", {"path": str(self.proj)})
            self.assertEqual((status, body["status"]), (200, "skipped"))
            self.assertIsNone(self.svc.index_read(self.svc.index_prompt("a.cpp", "int a;", 64), threading.Event(),
                                                  "x1"))
        finally:
            with self.engine.cv:
                self.engine.busy = 0
        self.assertEqual(self.call("POST", "/v1/project/open", {"path": str(self.proj)})[1]["status"], "placed")
        self.assertEqual(self.engine.index_reads, [])

    def test_the_indexer_needs_slots_that_read_alone(self):
        del self.engine.info["solo_any_slot"]
        status, body = self.call("POST", "/v1/project/index", {"path": str(self.proj)})
        self.assertEqual(status, 400)
        self.assertIn("solo_any_slot", body["error"]["message"])


if __name__ == "__main__":
    unittest.main()
