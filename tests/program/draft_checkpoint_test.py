#!/usr/bin/env python3
"""A draft's checkpoint never takes a turn's place in the chain (`--serve --prompt-cache 2`), and a finished draft's
end keeps a checkpoint of its own beside the one where its message begins (`--prompt-cache 6`: the root, a turn, both
draft checkpoints and a side request's turn fit), and a draft of a chat's first message leaves the root a new chat with
the same system prompt reuses.

    draft_checkpoint_test.py ENGINE MODEL.basalt [ENGINE ARGS...]

A read (`GEN 0`) of a conversation and a message still being written checkpoints where the message begins. That
checkpoint leaves before any other: with a chain of two, the turn boundaries of the real requests stay, and a later
request that needs one (the turn asked again) still mounts it. Synthetic in-vocabulary ids, 9 as the turn marker,
13 a user's role and 14 the reply's. Requires a GPU; no HTTP server is involved.
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

from batch_stop_test import Engine
from prompt_read_test import expect, run


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("engine")
    parser.add_argument("model")
    args, extra = parser.parse_known_args()
    if extra and extra[0] == "--":
        extra = extra[1:]
    first = [5] * 1500 + [9, 13] + [6] * 100 + [9, 14]          # a user turn and the reply's header
    a1 = len(first) - 2                                         # its turn boundary
    draft2 = first + [7] * 4 + [9, 13] + [6] * 50               # the reply as the client sends it back, the next message
    second = draft2 + [6] * 5 + [9, 14]
    a2 = len(second) - 2
    draft3 = second + [7] * 4 + [9, 13] + [6] * 30
    with tempfile.TemporaryDirectory(prefix="basalt_draft_checkpoint_") as tmp:
        eng = Engine([args.engine, "--model", args.model, "--serve", "--prompt-cache", "2", "--turn-token", "9",
                      "--max-context", str(len(draft3) + 4096), *extra], Path(tmp) / "engine.log")
        try:
            run(eng, 4, first)                                  # chain: the first turn's boundary
            d2 = run(eng, 0, draft2)
            expect(d2["reused"] >= a1, f"the draft reused {d2['reused']}; expected at least the turn boundary {a1}")
            r2 = run(eng, 4, second)
            expect(r2["reused"] == len(draft2) - 1, f"the message after its draft reused {r2['reused']}")
            # the chain holds both turn boundaries; the next draft's checkpoint has no room and leaves first
            d3 = run(eng, 0, draft3)
            expect(d3["reused"] >= a2, f"the next draft reused {d3['reused']}; expected at least the turn boundary {a2}")
            again = run(eng, 1, second)
            expect(again["reused"] == a2, f"the turn asked again reused {again['reused']}; expected {a2}: a draft's "
                                          "checkpoint pushed the turn boundary out")
            older = run(eng, 1, first[:a1] + [9, 14, 5])
            expect(older["reused"] == a1, f"the first turn's boundary is gone: reused {older['reused']}")
        finally:
            eng.stop()

        # a draft's end keeps its own checkpoint: a side request that continues the draft moves the session on, and
        # the next draft still finds both where its message begins (U) and where the last draft ended (E); the side
        # request continues with text the next draft does not, so its own turn checkpoint is not on the draft's path
        msg = first + [7] * 4 + [9, 13]
        u = len(msg) - 2
        d1 = msg + [6] * 40
        e1 = len(d1) - 1
        d2 = d1 + [6] * 20
        eng = Engine([args.engine, "--model", args.model, "--serve", "--prompt-cache", "6", "--turn-token", "9",
                      "--max-context", str(len(d2) + 4096), *extra], Path(tmp) / "engine_end.log")
        try:
            run(eng, 4, first)
            run(eng, 0, d1)
            side = run(eng, 4, d1 + [7] * 8 + [9, 14])          # a side request continuing the draft
            expect(side["reused"] == e1, f"the side request reused {side['reused']}; expected the draft's {e1}")
            n2 = run(eng, 0, d2)
            expect(n2["reused"] == e1, f"the next draft reused {n2['reused']}; expected the last draft's end {e1}")
            div = run(eng, 1, msg + [8] * 30)                   # a message that diverges where it begins
            expect(div["reused"] == u, f"a diverging message reused {div['reused']}; expected U {u}")
        finally:
            eng.stop()

        # a chat drafted from its first message: where that message begins is the root (a system prompt past
        # --prompt-cache-root), and it stays when the chat's next draft takes a checkpoint of its own
        system = [5] * 2100
        m1 = system + [9, 13] + [6] * 40
        real1 = m1 + [6] * 5 + [9, 14]
        next_draft = real1 + [7] * 4 + [9, 13] + [6] * 30
        eng = Engine([args.engine, "--model", args.model, "--serve", "--prompt-cache", "4", "--turn-token", "9",
                      "--max-context", str(len(next_draft) + 4096), *extra], Path(tmp) / "engine_root.log")
        try:
            run(eng, 0, m1)
            run(eng, 4, real1)
            run(eng, 0, next_draft)
            other = run(eng, 1, system + [9, 13] + [8] * 50 + [9, 14])   # a new chat with the same system prompt
            expect(other["reused"] == len(system), f"a new chat reused {other['reused']}; expected the root "
                                                   f"{len(system)}: the first message's draft left no root")
        finally:
            eng.stop()
    print("draft_checkpoint_test: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
