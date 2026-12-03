#!/usr/bin/env python3
"""The expert index's engine side (`--serve --expert-index DIR`): a request's routing, the prompt and the decode apart,
`keep=0`, and PLACE's steps.

    expert_index_test.py ENGINE MODEL.basalt [ENGINE ARGS...]

`route=NAME` writes DIR/NAME.route before DONE: the prompt's part counts every prompt row the request read (the batched
read and the first window), the decode's every verify-window row after it, each layer the router's picks per row. A read
(GEN 0) has no decode part. `keep=0` leaves no conversation behind. `PLACE NAME` moves DIR/NAME.want's experts into the
VRAM tier: a second PLACE of the same want finds them resident, and a waiting line or a STOP (once PLACING opened the
steps) ends a placement between its steps, the request after it running as usual; after a placement a STOP or a request
ended, the experts it reported resident and moved are exactly the ones the same want finds resident. A keep=0 request
moves no expert, and with a conversation cache a keep=0 read leaves the conversation the engine held to its next turn. Without the flag the keys and PLACE are refused; with it, an engine without the adaptive
tier does not start. Synthetic in-vocabulary ids. Requires a GPU; no HTTP server is involved.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from serve.engine.process import read_route, write_want   # noqa: E402

K = 10                     # the router's picks per token


class Engine:
    """The engine over its pipes, keeping its INFO lines; replies are read raw (ERR is a reply here)."""

    def __init__(self, cmd: list[str], log_path: Path):
        self.log = open(log_path, "w")
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, text=True,
                                  bufsize=1)
        self.info = ""
        self.ready = False
        while True:
            line = self.p.stdout.readline()
            if not line:
                return
            if line.startswith("INFO "):
                self.info += line
            if line.startswith("READY"):
                self.ready = True
                return

    def send(self, line: str) -> None:
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()

    def read(self) -> str:
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError("engine exited unexpectedly")
        return line.rstrip("\n")

    def stop(self) -> None:
        try:
            self.send("QUIT")
            self.p.wait(timeout=60)
        except Exception:
            self.p.kill()
        finally:
            self.log.close()


def expect(ok: bool, what: str) -> None:
    if not ok:
        raise RuntimeError(what)


def gen(eng: Engine, max_new: int, ids: list[int], keys: str = "") -> dict:
    """One GEN to its DONE (or its ERR)."""
    eng.send(f"GEN {max_new} temperature=0 {keys} {','.join(map(str, ids))}".replace("  ", " "))
    out = {"tokens": [], "err": None}
    while True:
        f = eng.read().split()
        if not f:
            continue
        if f[0] == "ERR":
            out["err"] = " ".join(f[1:])
            return out
        if f[0] == "T":
            out["tokens"].append(int(f[1]))
        elif f[0] == "DONE":
            out.update(generated=int(f[1]), prompt=int(f[2]), finish=f[5], resume=int(f[8]))
            return out


def place(eng: Engine, cmd: str, then: str | None = None, at_start: bool = False) -> dict:
    """A PLACE line's reply as its key=value facts (`err` on ERR); `then` is sent right behind it, or once its steps
    begin (`at_start`: the PLACING line, after which a STOP is the placement's)."""
    eng.send(cmd)
    if then is not None and not at_start:
        eng.send(then)
    started = False
    while True:
        line = eng.read()
        if line.startswith("ERR"):
            return {"err": line}
        if line.startswith("PLACING "):
            expect(not started, f"a second PLACING line: {line}")
            started = True
            if then is not None and at_start:
                eng.send(then)
            continue
        if line.startswith("PLACE "):
            facts = {}
            for kv in line.split()[2:]:
                k, _, v = kv.partition("=")
                facts[k] = float(v) if "." in v else int(v)
            return facts


def done_after(eng: Engine, what: str) -> None:
    """Read the GEN 4 sent behind a PLACE to its DONE: it runs as usual."""
    while True:
        f = eng.read().split()
        if f and f[0] == "DONE":
            expect(int(f[1]) == 4, f"the request after a placement ({what}) generated {f[1]}")
            return
        expect(not f or f[0] != "ERR", f"the request after a placement ({what}) failed: {' '.join(f)}")


def ids_of(seed: int, n: int) -> list[int]:
    """In-vocabulary ids that route to many experts (no 9: the turn token)."""
    out = []
    x = seed
    for _ in range(n):
        x = (x * 1103515245 + 12345) % 2147483648
        out.append(1000 + x % 30000)
    return out


def check_rows(route: dict, part: int, rows: int, what: str) -> None:
    p = route["parts"][part]
    expect(p["rows"] == rows, f"{what}: {p['rows']} rows; expected {rows}")
    layers, experts = route["layers"], route["experts"]
    sums = [0.0] * layers
    for i, c in p["count"].items():
        sums[i // experts] += c
    expect(all(abs(s - rows * K) < 0.5 for s in sums),
           f"{what}: per-layer routed entries {min(sums)}..{max(sums)}; expected {rows * K} in every layer")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("engine")
    parser.add_argument("model")
    args, extra = parser.parse_known_args()
    if extra and extra[0] == "--":
        extra = extra[1:]
    p1, p2, p3 = ids_of(1, 600), ids_of(2, 400), ids_of(3, 300)
    ctx = 8192
    with tempfile.TemporaryDirectory(prefix="basalt_expert_index_") as tmp:
        index = Path(tmp) / "index"
        base = [args.engine, "--model", args.model, "--serve", "--prompt-cache", "4", "--turn-token", "9",
                "--max-context", str(ctx)]
        # a conversation cache: a keep=0 read parks the conversation the engine holds, and its next turn restores it
        eng = Engine(base + ["--expert-index", str(index), "--conversation-cache-mib", "2048", *extra],
                     Path(tmp) / "index.log")
        try:
            expect(eng.ready, f"the engine with --expert-index did not start (see {tmp}/index.log)")
            expect("expert_index=1" in eng.info, "INFO does not say expert_index=1")

            # a request's routing: the prompt's rows and the decode's apart
            r = gen(eng, 24, p1, "route=a")
            expect(r["err"] is None and r["resume"] == 0, f"the routed request failed or reused: {r}")
            a = read_route(index / "a.route")
            expect(a is not None and len(a["parts"]) == 2 and a["flags"] == 0, f"a.route: {a and a['flags']}")
            check_rows(a, 0, len(p1), "the prompt part")
            dec = a["parts"][1]["rows"]
            expect(dec >= r["generated"] - 1 > 0, f"the decode part has {dec} rows for {r['generated']} tokens")
            check_rows(a, 1, dec, "the decode part")

            # a read: every prompt row but the last, no decode
            b = gen(eng, 0, p2, "route=b")
            rb = read_route(index / "b.route")
            expect(b["err"] is None and rb is not None, f"the routed read failed: {b}")
            check_rows(rb, 0, len(p2) - 1 - b["resume"], "the read's prompt part")
            expect(rb["parts"][1]["rows"] == 0 and not rb["parts"][1]["count"], "a read has a decode part")

            # keep=0: the read leaves no conversation; a keep=1 read of the same prompt does
            c = gen(eng, 0, p3, "route=c keep=0")
            rc = read_route(index / "c.route")
            expect(c["err"] is None and rc is not None and rc["flags"] & 2, f"keep=0 read: {c}, flags {rc and rc['flags']}")
            again = gen(eng, 0, p3)
            expect(again["resume"] == 0, f"after a keep=0 read the same prompt reused {again['resume']}; expected 0")
            kept = gen(eng, 0, p3)
            expect(kept["resume"] == len(p3) - 1, f"after a keep=1 read the same prompt reused {kept['resume']}")

            # refusals with the flag on
            bad = gen(eng, 1, p1, "route=../x")
            expect(bad["err"] is not None and "route" in bad["err"], f"a route name with a path was taken: {bad}")
            expect("err" in place(eng, "PLACE none"), "PLACE of a missing want file did not fail")
            expect("err" in place(eng, "PLACE a top=0"), "PLACE top=0 did not fail")
            expect("err" in place(eng, "PLACE a hot=-1"), "PLACE hot=-1 did not fail")
            expect("err" in place(eng, "PLACE a hot=nan"), "PLACE hot=nan did not fail")

            # PLACE: the recorded routing's experts into the tier; the same want again finds them there
            counts = {}
            for part in a["parts"]:
                for i, v in part["count"].items():
                    counts[i] = counts.get(i, 0.0) + v
            write_want(index / "w1.want", a["layers"], a["experts"], counts)
            first = place(eng, "PLACE w1")
            expect("err" not in first and first["stopped"] == 0, f"PLACE w1: {first}")
            expect(first["wanted"] > 0 and first["kept"] <= first["wanted"] and
                   first["moved"] + first["noplace"] <= first["planned"], f"PLACE w1's counts: {first}")
            second = place(eng, "PLACE w1")
            expect(second["wanted"] == first["wanted"] and second["kept"] >= first["kept"] + first["moved"],
                   f"PLACE w1 again: {second} after {first}")
            print(f"expert_index_test: PLACE w1 {first}, again {second}")
            # hot=0 spares every resident expert, so nothing can be planned; hot=inf spares none of those outside the want
            none = place(eng, "PLACE w1 top=64 hot=0")
            expect("err" not in none and none["planned"] == 0 and none["moved"] == 0, f"PLACE w1 hot=0: {none}")
            every = place(eng, "PLACE w1 top=64 hot=inf")
            expect("err" not in every and every["stopped"] == 0 and every["wanted"] == none["wanted"] and
                   every["planned"] >= none["planned"], f"PLACE w1 hot=inf: {every} after {none}")
            print(f"expert_index_test: PLACE w1 top=64 hot=0 {none}, hot=inf {every}")

            # a placement in steps of one: a request line ends it, and the request runs; then a STOP ends one
            layers, experts = a["layers"], a["experts"]
            far = {l * experts + e: 1.0 + (e % 7) for l in range(layers) for e in range(experts // 2, experts)}
            write_want(index / "w2.want", layers, experts, far)
            cut = place(eng, "PLACE w2 top=64 step=1", then=f"GEN 4 temperature=0 {','.join(map(str, p1))}")
            done_after(eng, "a waiting request")
            expect(cut["planned"] > 1 and cut["stopped"] == 1 and cut["steps"] < cut["planned"],
                   f"a waiting request did not end the placement: {cut}")
            # a request sent once the steps began: it ends the placement after a step, and the tier is whole (a
            # keep=0 one, whose decode runs no adaptive round, so the residency stays the placement's)
            mid = place(eng, "PLACE w2 top=192 step=1", then=f"GEN 4 temperature=0 keep=0 {','.join(map(str, p1))}",
                        at_start=True)
            done_after(eng, "a request sent after PLACING")
            expect(mid["planned"] > 1 and mid["stopped"] == 1 and 1 <= mid["steps"] < mid["planned"],
                   f"a request sent after PLACING did not end the placement after a step: {mid}")
            check = place(eng, "PLACE w2 top=192 max=0")
            expect(check["kept"] == mid["kept"] + mid["moved"],
                   f"after a placement a request ended, {check['kept']} resident; {mid['kept']} + {mid['moved']} expected")
            stop = place(eng, "PLACE w2 top=256 step=1", then="STOP", at_start=True)
            expect(stop["planned"] > 1 and stop["stopped"] == 1 and stop["steps"] < stop["planned"],
                   f"a STOP did not end the placement: {stop}")
            check = place(eng, "PLACE w2 top=256 max=0")
            expect(check["kept"] == stop["kept"] + stop["moved"],
                   f"after a placement a STOP ended, {check['kept']} resident; {stop['kept']} + {stop['moved']} expected")
            print(f"expert_index_test: ended by a waiting request {cut}, by a request after PLACING {mid}, "
                  f"by a STOP {stop}")
            last = gen(eng, 4, p2)
            expect(last["err"] is None and last["generated"] == 4, f"a request after a stopped placement: {last}")

            # a keep=0 request runs no adaptive round: the experts its decode routes, some of them not resident, as a
            # want find the same residents and plan the same swaps (max=0 moves nothing) before and after a second one
            z = gen(eng, 32, p3, "route=z keep=0")
            rz = read_route(index / "z.route")
            expect(z["err"] is None and rz is not None and rz["parts"][1]["count"], f"the keep=0 decode: {z}")
            write_want(index / "w3.want", layers, experts, dict(rz["parts"][1]["count"]))
            before = place(eng, f"PLACE w3 top={experts} max=0")
            again = gen(eng, 32, p3, "keep=0")
            after = place(eng, f"PLACE w3 top={experts} max=0")
            expect(again["err"] is None and before["kept"] < before["wanted"], f"the keep=0 check: {again}, {before}")
            expect((after["kept"], after["planned"]) == (before["kept"], before["planned"]),
                   f"a keep=0 request moved experts: {before} then {after}")
            print(f"expert_index_test: keep=0 left the plan as it was: {after}")

            # a keep=0 read between two turns of a conversation: the next turn resumes all of the first
            pa, pb = ids_of(4, 500), ids_of(5, 60)
            t1 = gen(eng, 16, pa)
            expect(t1["err"] is None and t1["generated"] > 1, f"the conversation's first turn: {t1}")
            read = gen(eng, 0, p2, "keep=0")
            expect(read["err"] is None, f"the keep=0 read: {read}")
            t2 = gen(eng, 4, pa + t1["tokens"] + pb)
            held = len(pa) + len(t1["tokens"]) - 1
            expect(t2["err"] is None and t2["resume"] == held,
                   f"after a keep=0 read the next turn resumed {t2['resume']} of the {held} tokens held")
        finally:
            eng.stop()

        # without the flag: the keys and PLACE are refused, and INFO says nothing of an index
        eng = Engine(base + list(extra), Path(tmp) / "plain.log")
        try:
            expect(eng.ready and "expert_index" not in eng.info, "the plain engine did not start or names an index")
            r = gen(eng, 1, p1, "route=a")
            expect(r["err"] is not None and "--expert-index" in r["err"], f"route= without the flag: {r}")
            r = gen(eng, 1, p1, "keep=0")
            expect(r["err"] is not None and "--expert-index" in r["err"], f"keep=0 without the flag: {r}")
            expect("err" in place(eng, "PLACE a"), "PLACE without the flag did not fail")
        finally:
            eng.stop()

        # the flag without the adaptive tier: the engine refuses to start
        eng = Engine(base + ["--expert-index", str(index), *extra, "--adapt-swaps", "0"], Path(tmp) / "refuse.log")
        try:
            expect(not eng.ready, "--expert-index without the adaptive tier started")
        finally:
            eng.stop()
    print("expert_index_test: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
