#!/usr/bin/env python3
"""A STOP inside a prompt chunk ends the read there, and the conversation is as it was before the request.

    prompt_stop_test.py ENGINE MODEL.basalt [ENGINE ARGS...]

A solo engine holds a conversation. A request that extends it by one long chunk is stopped while that chunk is read,
once just after the read starts and once part-way through its layers. Each time the request must end as cancelled
having read less than the chunk, and the request after it must reuse the conversation and generate the same greedy
tokens as it did before any request was stopped. Three requests follow a stop, each in its own round: a short one
at once, the long one at once (its read goes on in the slots the stopped read had borrowed), and a short one after
the engine has been idle (the borrowed slots are filled again first). The expert tiers are pinned (`--adapt-swaps 0`),
so the tokens can be compared. A second engine with the adaptive tier, where a reply starts while the borrowed slots
are still being filled (its first windows round differently, so its tokens are not compared), runs the same rounds:
every request must end as it should, with as many tokens and as much of the conversation reused.
Synthetic in-vocabulary token ids; requires a GPU; no HTTP server is involved.
"""
from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

from batch_stop_test import Engine

MAX_NEW = 16
# the waits between the read's start (RESUME) and the STOP: at its first layers, and well inside the chunk
STOP_AFTER_S = (0.0, 0.3)
# longer than the engine keeps a stopped read's borrowed slots out for a request to follow
IDLE_S = 0.25


def generate(eng: Engine, ids: list[int], max_new: int, stop_after: float | None = None) -> dict:
    """One GEN to DONE: its tokens, the tokens it reused and read, its finish; `stop_after` sends a STOP that long
    after the read began."""
    eng.send(f"GEN {max_new} temperature=0 {','.join(map(str, ids))}")
    out = {"tokens": [], "reused": -1, "stop_s": None}
    stopped_at = None
    while True:
        fields = eng.read().split()
        if not fields:
            continue
        if fields[0] == "RESUME":
            out["reused"] = int(fields[1])
            if stop_after is not None:
                # a STOP sent before the request began would be dropped as stale: it follows RESUME
                time.sleep(stop_after)
                eng.send("STOP")
                stopped_at = time.monotonic()
        elif fields[0] == "T":
            out["tokens"].append(int(fields[1]))
        elif fields[0] == "DONE":
            out["finish"] = fields[5]
            out["read"] = int(fields[14])
            if stopped_at is not None:
                out["stop_s"] = time.monotonic() - stopped_at
            return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("engine")
    parser.add_argument("model")
    args, extra = parser.parse_known_args()
    if extra and extra[0] == "--":
        extra = extra[1:]
    # 9 opens a turn: a root checkpoint after the system part, then the turn the conversation ends in
    head = [5] * 2048 + [9, 12] + [6] * 300
    close = [9, 13, 5]
    long_turn = [7] * 6000   # one chunk, long enough that both STOPs land inside it
    for pinned in (True, False):
        tiers = "pinned tiers" if pinned else "adaptive tier"
        with tempfile.TemporaryDirectory(prefix="basalt_prompt_stop_") as tmp:
            eng = Engine([args.engine, "--model", args.model, "--serve", "--prompt-cache", "6", "--turn-token", "9",
                          "--prompt-cache-root", "2048", *(["--adapt-swaps", "0"] if pinned else []),
                          "--max-context", str(len(head) + len(long_turn) + 4096), *extra], Path(tmp) / "engine.log")
            try:
                # what each request generates before any request is stopped, from the same conversation
                asks = {"short": head + close, "long": head + long_turn + close}
                want = {}
                for name, ids in asks.items():
                    generate(eng, head, 0)
                    want[name] = generate(eng, ids, MAX_NEW)
                    if len(want[name]["tokens"]) != MAX_NEW:
                        raise RuntimeError(f"the {name} reference request generated {len(want[name]['tokens'])} of "
                                           f"{MAX_NEW} tokens")
                for wait in STOP_AFTER_S:
                    for name, idle in (("short", 0.0), ("long", 0.0), ("short", IDLE_S)):
                        generate(eng, head, 0)
                        cut = generate(eng, head + long_turn + close, MAX_NEW, stop_after=wait)
                        fresh = len(head) + len(long_turn) + len(close) - cut["reused"]
                        if cut["finish"] != "cancel" or cut["tokens"] or not 0 <= cut["read"] < len(long_turn):
                            raise RuntimeError(f"a STOP {wait:.1f} s into the read did not end it inside the chunk: "
                                               f"finish {cut['finish']}, read {cut['read']} of {fresh}, "
                                               f"{len(cut['tokens'])} tokens")
                        time.sleep(idle)
                        got = generate(eng, asks[name], MAX_NEW)
                        after = f"the {name} request {'at once' if idle == 0.0 else 'after an idle engine'}"
                        if got["reused"] != want[name]["reused"]:
                            raise RuntimeError(f"after the stopped read {after} reused {got['reused']} tokens; before "
                                               f"it {want[name]['reused']}")
                        if pinned and got["tokens"] != want[name]["tokens"]:
                            raise RuntimeError(f"after the stopped read {after} generated other tokens: "
                                               f"{got['tokens']} against {want[name]['tokens']}")
                        if got.get("finish") != want[name]["finish"] or len(got["tokens"]) != MAX_NEW:
                            raise RuntimeError(f"after the stopped read {after} ended as {got.get('finish')} with "
                                               f"{len(got['tokens'])} of {MAX_NEW} tokens")
                        print(f"prompt_stop_test ({tiers}): STOP {wait:.1f} s into a {len(long_turn)}-token chunk: read "
                              f"{cut['read']}, DONE {cut['stop_s'] * 1000.0:.0f} ms later; {after} reused "
                              f"{got['reused']}{' and matched' if pinned else ''}")
            finally:
                eng.stop()
    print("prompt_stop_test: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
