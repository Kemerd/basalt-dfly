#!/usr/bin/env python3
"""A read (`GEN 0`) puts a prompt into the session and generates nothing; the next request continues from it.

    prompt_read_test.py ENGINE MODEL.basalt [ENGINE ARGS...]

A draft is a conversation followed by a message still being written: synthetic in-vocabulary ids, with 9 as the turn
marker, so the read takes its checkpoint where the message begins (U). The test checks that the read ends with no token,
that a prompt extending it reads only its new tail, that one diverging inside the message reuses exactly U, that a read
stopped between its windows keeps what it read while an ordinary request stopped in its prompt keeps only its
checkpoints, and that a read followed by the same prompt gives the first token the prompt gives alone on a fresh
engine. Requires a GPU; no HTTP server is involved.
"""
from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

from batch_stop_test import Engine

HISTORY = 2000          # the conversation before the message: read batched
MESSAGE = 60            # the message after its turn marker and role: short, so a model may read it as decode windows


def run(eng: Engine, max_new: int, ids: list[int], stop_after_s: float | None = None, keys: str = "") -> dict:
    """One GEN to its DONE: its tokens, REUSED, and the DONE fields (a STOP `stop_after_s` after RESUME). `keys`:
    more request keys, as `fork=1`."""
    eng.send(f"GEN {max_new} temperature=0 {keys + ' ' if keys else ''}{','.join(map(str, ids))}")
    out = {"tokens": [], "reused": None}
    while True:
        f = eng.read().split()
        if f[0] == "T":
            out["tokens"].append(int(f[1]))
        elif f[0] == "RESUME" and stop_after_s is not None:
            time.sleep(stop_after_s)
            eng.send("STOP")
        elif f[0] == "REUSED":
            out["reused"] = int(f[1])
        elif f[0] == "DONE":
            out.update(generated=int(f[1]), prompt=int(f[2]), finish=f[5], resume=int(f[8]), read=int(f[14]))
            return out


def expect(ok: bool, what: str) -> None:
    if not ok:
        raise RuntimeError(what)


def start(args, extra: list[str], tmp: str, name: str, ctx: int) -> Engine:
    return Engine([args.engine, "--model", args.model, "--serve", "--prompt-cache", "4", "--turn-token", "9",
                   "--max-context", str(ctx), *extra], Path(tmp) / f"{name}.log")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("engine")
    parser.add_argument("model")
    args, extra = parser.parse_known_args()
    if extra and extra[0] == "--":
        extra = extra[1:]
    u = HISTORY
    draft = [5] * HISTORY + [9, 13] + [6] * MESSAGE
    ctx = len(draft) + 4096
    with tempfile.TemporaryDirectory(prefix="basalt_prompt_read_") as tmp:
        eng = start(args, extra, tmp, "read", ctx)
        try:
            r = run(eng, 0, draft)
            expect(r["generated"] == 0 and not r["tokens"] and r["prompt"] == len(draft),
                   f"GEN 0 generated tokens or miscounted its prompt: {r}")
            expect(r["read"] == len(draft) - 1, f"GEN 0 counted {r['read']} tokens read; expected {len(draft) - 1}")
            same = run(eng, 0, draft)                           # the same read again reads nothing
            expect(same["resume"] == len(draft) - 1 and same["read"] == 0,
                   f"the same read again reused {same['resume']} and read {same['read']}; expected "
                   f"{len(draft) - 1} and 0")
            ext = run(eng, 1, draft + [6] * 12)
            expect(ext["reused"] == len(draft) - 1,
                   f"a prompt extending the read reused {ext['reused']}; expected {len(draft) - 1}")
            run(eng, 0, draft)
            div = run(eng, 1, draft[:u + 2 + MESSAGE // 2] + [7] * 20)
            expect(div["reused"] == u, f"a prompt diverging inside the message reused {div['reused']}; expected {u}")
        finally:
            eng.stop()

        # a read of a short tail stopped part-way: the next request continues where it stopped when that was between
        # decode windows, else from a checkpoint the reads took
        base = [5] * HISTORY + [9, 13] + [6] * 4
        tail = base + [6] * MESSAGE
        eng = start(args, extra, tmp, "stop", ctx)
        try:
            run(eng, 0, base)
            s = run(eng, 0, tail, stop_after_s=0.0)
            again = run(eng, 1, tail)
            if s["finish"] == "cancel":
                expect(again["reused"] == s["resume"] + s["read"] or again["reused"] <= s["resume"],
                       f"after a stopped read the prompt reused {again['reused']}; expected {s['resume'] + s['read']} "
                       f"or a checkpoint at most {s['resume']}")
            else:
                expect(again["reused"] == len(tail) - 1,
                       f"after a finished read the prompt reused {again['reused']}; expected {len(tail) - 1}")
        finally:
            eng.stop()

        # an ordinary request stopped inside its prompt keeps only the checkpoints it took, never what it read past them
        eng = start(args, extra, tmp, "stop_gen", ctx)
        try:
            run(eng, 0, base)
            g = run(eng, 1, tail, stop_after_s=0.0)
            again = run(eng, 1, tail)
            if g["finish"] == "cancel" and g["read"] < len(tail) - 1 - g["resume"]:
                expect(again["reused"] <= g["resume"],
                       f"after a stopped request the prompt reused {again['reused']}; expected at most {g['resume']}")
            else:
                print(f"prompt_read_test: the request's STOP came after its prompt ({g}); its keep is not checked")
        finally:
            eng.stop()

        # the same first token whether the prompt was read first or not
        eng = start(args, extra, tmp, "alone", ctx)
        try:
            alone = run(eng, 1, draft)
        finally:
            eng.stop()
        eng = start(args, extra, tmp, "after_read", ctx)
        try:
            run(eng, 0, draft)
            after = run(eng, 1, draft)
        finally:
            eng.stop()
        expect(after["reused"] == len(draft) - 1, f"the prompt after its read reused {after['reused']}")
        expect(after["tokens"] == alone["tokens"],
               f"first token after a read {after['tokens']} differs from the prompt alone {alone['tokens']}")
    print("prompt_read_test: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
