"""The Engine protocol and MockEngine, a scripted engine that needs no GPU."""
from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Iterator, Protocol

from serve.engine.process import write_route
from serve.engine.slots import AdmissionQueue
from serve.prompt import PromptText
from serve.util.text import IM_END


class Engine(Protocol):
    max_context: int
    def generate(self, ids: list[int], max_new: int, sampling: dict, cancel: threading.Event, embeddings=None,
                 session: str | None = None) -> Iterator[int]: ...


class MockEngine:
    """Replays scripted completions as token ids plus the end-of-turn token; a list gives one script per request, the last repeating."""

    def __init__(self, tokenizer, script: str | list[str], max_context: int = 32768, delay_s: float = 0.0,
                 batch: int = 0, route=None, index_dir=None):
        self.tok, self.max_context, self.delay = tokenizer, max_context, delay_s
        # batch >= 2: that many requests generate at once, the rest wait their turn (first come, first served). As
        # ProcessEngine on a continuous engine, a request with fork or route (with the index) runs alone in a slot when
        # nothing else runs or waits (`solo_on` while it does), and only there are those keys honoured: a request that
        # arrives stops such a fork, and moves any other into the batch (its route file then marked mixed, as every
        # admission's is). `alone`: per request, whether it started alone.
        self.batch = batch if batch >= 2 else 0
        self.cv, self.admission, self.busy = threading.Condition(), AdmissionQueue(), 0
        self.solo_on = False
        self.alone: list[bool] = []
        self.slot_run = threading.local()                # .solo: whether this thread's batch request started alone
        self.route = route                              # prompt ids -> index of the script to answer with
        self.peak = 0                                   # most requests generating at once
        self.requests: list[tuple[list[int], dict]] = []    # (prompt, sampling) of each request, in arrival order
        end = tokenizer.encode(IM_END, parse_special=True)
        self.scripts = [tokenizer.encode(x, parse_special=True) + end for x in ([script] if isinstance(script, str)
                                                                                 else script)]
        self.script, self.turns = self.scripts[0], 0
        self.last_prompt: list[int] = []
        self.reads: list[str] = []                      # the text of each draft read ahead, in order
        self.read_s = 0.0                               # how long a draft's read takes
        self.reading = threading.Event()                # set while a draft reads
        self.draft_stops = 0                            # stop_draft() calls that found a draft reading
        self._draft_stop = threading.Event()
        # the expert index (ProcessEngine's --expert-index): route= writes a route file in `index_dir`, place() takes
        # `place_s`; without it the mock reports no facts (no `info`)
        self.index_dir = index_dir
        if index_dir is not None:
            Path(index_dir).mkdir(parents=True, exist_ok=True)     # as the engine makes its directory
            self.info = {"expert_index": 1, **({"solo_any_slot": 1} if self.batch else {})}
        self.places: list[dict] = []                    # each place() call's want, in order
        self.place_s = 0.0
        self.index_reads: list[tuple[str, dict]] = []   # each index_read()'s text and keys, in order
        self.parks_conversations = True                 # ProcessEngine's: a conversation cache keeps the live one

    def queue_depth(self) -> int:
        with self.cv:
            return len(self.admission)

    def _batch_busy(self) -> bool:
        """With batch slots: a request runs or waits (a read or a placement runs only when none does)."""
        with self.cv:
            return bool(self.batch and (self.busy or len(self.admission)))

    def read_ahead(self, prompt, cancel, session=None, route=None):
        """A draft's read (ProcessEngine.read_ahead): `read_s` long (read as it goes, so a test can end it early),
        stopped by `cancel` or stop_draft(); None while a batch request runs or waits. `route`: a read that ends
        writes the route file of the rows it read (every token but the held-back last)."""
        if self._batch_busy():
            return None
        self.reads.append(prompt.text)
        n = len(prompt.ids())
        self._draft_stop.clear()
        self.reading.set()
        try:
            start = time.monotonic()
            while time.monotonic() - start < self.read_s:
                if cancel.is_set() or self._draft_stop.is_set():
                    return {"generated": 0, "prompt_tokens": n, "prompt_ms": 1.0, "decode_ms": 0.0, "finish": "cancel",
                            "reused": 0, "prompt_read": 0}
                time.sleep(0.005)
            if route is not None:
                self._route({"route": route}, list(prompt.ids())[:n - 1], [], False)
            return {"generated": 0, "prompt_tokens": n, "prompt_ms": 1.0, "decode_ms": 0.0, "finish": "stop",
                    "reused": 0, "prompt_read": n - 1}
        finally:
            self.reading.clear()

    def index_read(self, prompt, cancel, route, max_new=0):
        """ProcessEngine.index_read: `read_s` long like a draft's read, stopped by `cancel` or stop_draft(); writes
        the route file of a keep=0 read (no decode rows). None while a batch request runs or waits."""
        if self.index_dir is None or self._batch_busy():
            return None
        ids = prompt.ids()
        self.index_reads.append((prompt.text, {"route": route, "keep": False, "max_new": max_new}))
        self._draft_stop.clear()
        self.reading.set()
        try:
            start = time.monotonic()
            while time.monotonic() - start < self.read_s:
                if cancel.is_set() or self._draft_stop.is_set():
                    break
                time.sleep(0.005)
            stopped = time.monotonic() - start < self.read_s
            self._route({"route": route, "keep": False}, ids, [], stopped)
            return {"generated": 0, "prompt_tokens": len(ids), "prompt_ms": 1.0, "decode_ms": 0.0,
                    "finish": "cancel" if stopped else "length", "reused": 0, "prompt_read": 0 if stopped else len(ids)}
        finally:
            self.reading.clear()

    def stop_draft(self):
        if self.reading.is_set():
            self.draft_stops += 1
            self._draft_stop.set()

    def place(self, want, cancel, top=None, most=None, step=None, hot=None):
        """ProcessEngine.place: `place_s` long, a step every 5 ms, ended by `cancel` between steps. None while a
        batch request runs or waits."""
        if self._batch_busy():
            return None
        self.places.append(want)
        self.place_hot = hot                              # the last placement's bar, for tests
        wanted = len({i for p in want.get("parts", [{"count": want.get("count", {})}]) for i in p["count"]})
        start, steps = time.monotonic(), 0
        while time.monotonic() - start < self.place_s:
            if cancel.is_set():
                break
            time.sleep(0.005)
            steps += 1
        stopped = int(time.monotonic() - start < self.place_s)
        return {"wanted": wanted, "kept": 0, "planned": wanted, "moved": 0 if stopped else wanted, "noplace": 0,
                "steps": steps, "bytes": 0, "ms": (time.monotonic() - start) * 1000.0, "stopped": stopped}

    def _route(self, sampling: dict, prompt: list[int], out: list[int], stopped: bool, mixed: bool = False) -> None:
        """route=NAME: the route file a real engine writes, two layers of eight experts, one pick per row (the token's
        id and the layer choose it). `mixed`: the request ran beside batch slots."""
        name = (sampling or {}).get("route")
        if not name or self.index_dir is None:
            return
        parts = []
        for rows in (prompt, out):
            count = {}
            for t in rows:
                for layer in range(2):
                    i = layer * 8 + (t + layer) % 8
                    count[i] = count.get(i, 0.0) + 1.0
            parts.append({"rows": len(rows), "count": count})
        flags = (1 if mixed else 0) | (2 if (sampling or {}).get("keep") is False else 0) | (4 if stopped else 0)
        write_route(Path(self.index_dir) / f"{name}.route", 2, 8, parts, flags)

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None):   # one script: a session picks no slot
        if not self.batch:
            yield from self._run(ids, max_new, sampling, cancel, embeddings)
            return
        s = sampling or {}
        solo_keys = s.get("fork") is True or (self.index_dir is not None and bool(s.get("route")))
        with self.cv:
            ticket = self.admission.join()
            try:
                while not (self.busy < self.batch and not self.solo_on and self.admission.may_go(ticket)):
                    self.cv.wait(timeout=0.05)
                    if cancel.is_set():
                        return
                solo = solo_keys and max_new > 1 and self.busy == 0 and len(self.admission) == 1   # (this request's own ticket)
                self.solo_on = solo
                self.busy += 1
                self.peak = max(self.peak, self.busy)
            finally:
                self.admission.leave(ticket)
                self.cv.notify_all()
        self.slot_run.solo = solo        # (_run keeps its signature: tests override it)
        try:
            yield from self._run(ids, max_new, sampling, cancel, embeddings)
        finally:
            with self.cv:
                self.busy -= 1
                if solo:                 # (no other request started alone while this one ran)
                    self.solo_on = False
                self.cv.notify_all()

    def _waiting(self) -> bool:
        with self.cv:
            return len(self.admission) > 0

    def _run(self, ids, max_new, sampling, cancel, embeddings=None):
        if isinstance(ids, PromptText):
            ids = ids.ids()          # the raw APIs' prompt: the engine tokenizes
        batched = bool(self.batch)
        solo = getattr(self.slot_run, "solo", True) if batched else True
        if batched and not solo and (sampling or {}).get("keep") is False:
            raise ValueError("keep=0: not in a batch admission")   # the engine refuses it there
        self.alone.append(solo)
        self.requests.append((list(ids), dict(sampling or {})))
        self.last_prompt = list(ids)
        self.last_embeddings = embeddings
        script = self.script
        if self.route:
            script = self.scripts[self.route(list(ids))]
        elif len(self.scripts) > 1:
            script = self.scripts[min(self.turns, len(self.scripts) - 1)]
            self.turns += 1
        self.script = script
        sent: list[int] = []
        gave_way = False                 # a fork alone in a slot that a waiting request stopped
        try:
            for t in script[:max_new]:
                if cancel.is_set():
                    return
                if batched and solo and self._waiting():
                    if (sampling or {}).get("fork") is True:
                        gave_way = True
                        return
                    solo = False         # into the batch: the waiting request is admitted beside it
                    with self.cv:
                        self.solo_on = False
                        self.cv.notify_all()
                if self.delay:
                    time.sleep(self.delay)
                sent.append(t)
                yield t
        finally:
            self._route(sampling, list(ids), sent, cancel.is_set() or gave_way, mixed=batched and not solo)
