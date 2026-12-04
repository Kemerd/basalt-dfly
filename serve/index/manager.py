"""The expert index's policy (docs/configuration/expert-index.md): which project a request or session is in, the
paths in play, what to place and when, what a finished request teaches the index, and the indexer.

The engine (`--expert-index DIR`) reports a request's routing (`route=NAME` -> DIR/NAME.route) and places a given
routing between requests (`PLACE`, DIR/NAME.want). Project indexes live under DIR/projects/<hash of the root>/, so
nothing is written into a project.
"""
from __future__ import annotations

import contextlib
import hashlib
import itertools
import json
import math
import os
import shutil
import threading
import time
from pathlib import Path

from serve.engine.process import read_route
from serve.index.paths import last_user_text, paths_in_play, strings, texts_in_play
from serve.index.store import ROOT_WEIGHT, TOP, ProjectIndex, dense_of, layer_shares, norm_key, sparse_top
from serve.index.walk import project_files, read_text

ROUTE_MIXED, ROUTE_THROWAWAY = 1, 2          # route file flags: ran beside batch slots, a keep=0 read
ROUTE_STOPPED = 4
LEARN_MIN_ROWS = 16                          # decode rows a request needs before it teaches the index
SAVE_EVERY_S = 30.0                          # learning writes an index at most this often
INDEX_IDLE_S = 1.0                           # the indexer reads only after this long without a request or draft
INDEX_MAX_FILES = 5000
INDEX_READ_TOKENS = 4096                     # the most of a file one index read takes
MAX_LOADED = 16                              # projects held in memory; the least recently used clean one goes first
MAX_SAVED = 128                              # project indexes kept on disk; the least recently updated go first
RUN_KEEP_S = 3600.0                          # how long a finished indexer run's status stays
SIG_MIN_ROWS = 6                             # rows of a message a signature needs before it is compared
SIG_SLACK = 16                               # rows a read may take past the message's own tokens: the turn's two ends
MAX_SESSIONS = 64                            # sessions whose message signature is kept; the oldest goes first
PLACE_SHARE = (2, 3)                         # the share of a layer's VRAM slots a placement may ask for (a fraction)


def root_key(root: str) -> str:
    return norm_key(os.path.realpath(root)).rstrip("/")


def project_dir_name(root: str) -> str:
    return hashlib.sha256(root_key(root).encode("utf-8")).hexdigest()[:16]


def project_folder(folder) -> str | None:
    """`folder` as a project root may be named (the real path of an existing directory), or None: not a directory, a
    file system or drive root, or the home folder, none of which is one project."""
    if not isinstance(folder, str) or not folder.strip() or "\0" in folder:
        return None
    path = os.path.realpath(os.path.expanduser(folder.strip()))
    if not os.path.isabs(path) or not os.path.isdir(path) or os.path.dirname(path) == path:
        return None
    if root_key(path) == root_key(os.path.expanduser("~")) or not root_key(path):
        return None
    return path


class ExpertIndex:
    """One model's expert index: its projects, placements, learning and indexer runs. `svc` is the Service it serves;
    `index_dir` the engine's --expert-index directory."""

    def __init__(self, svc, index_dir, files_lookup: bool = False, kinds_lookup: bool = False):
        self.svc = svc
        self.dir = Path(index_dir)
        self.projects_dir = self.dir / "projects"
        self.files_lookup = files_lookup             # named paths' own vectors join a want (else the project's alone)
        # a placement made while a message is written is for the reply that opens the turn: what such replies routed
        # to, in the project and in every project, the ones whose messages read like the draft, and the routing of
        # the latest prediction made from the draft (a fork request)
        self.kinds_lookup = kinds_lookup
        self.general: ProjectIndex | None = None     # every project's opening replies (DIR/general), once needed
        self.sigs: dict = {}                         # session -> {"count", "rows"}: the message being written
        self.turns: dict = {}                        # session -> {"text", "sig"}: the turn being answered
        self.forecast: dict = {}                     # session -> (root key, vec): its latest prediction's routing
        self.router = None                           # set by serve() or add_service: idle work takes a draft's turn
        self.lock = threading.RLock()
        self.projects: dict[str, ProjectIndex] = {}  # root key -> its index, least recently used first
        # root key -> (index folder, its files were read by the indexer), from the saved meta.json files
        self.known: dict[str, tuple[Path, bool]] | None = None
        self.runs: dict[str, IndexRun] = {}          # root key -> its latest indexer run
        self.current: str | None = None              # the root the engine last worked or was placed for
        self.placed_key = None                       # what the last finished placement placed; a request clears it
        self.last: dict | None = None                # the latest placement's facts, until a request reports them
        self.latest: dict | None = None              # the latest placement's facts
        self.stats = {"placements": 0, "moved": 0, "place_s": 0.0, "stopped": 0, "learned": 0}
        self._seq = itertools.count(1)
        self._save_timer: threading.Timer | None = None

    # ---- projects ----

    folder = staticmethod(project_folder)          # a folder as a project root may be named, or None

    def _scan(self) -> dict[str, tuple[Path, bool]]:
        """The roots with a saved index (meta.json), read once: each one's folder and whether the indexer read it."""
        if self.known is None:
            self.known = {}
            try:
                folders = list(self.projects_dir.iterdir())
            except OSError:
                folders = []
            for f in folders:
                try:
                    meta = json.loads((f / ProjectIndex.META).read_text(encoding="utf-8"))
                    root, read = meta["root"], meta.get("read")
                except (OSError, ValueError, KeyError, TypeError):
                    continue
                if isinstance(root, str) and root and root_key(root):
                    self.known[root_key(root)] = (f, isinstance(read, int) and read > 0)
        return self.known

    def project(self, folder, create: bool = True, exact: bool = False) -> ProjectIndex | None:
        """The project a folder is in: the folder's own index when it has one, else the deepest indexed root that holds
        it (one the indexer read or is reading), else the folder itself (`create`; else None). `exact`: the folder's
        own, never an ancestor's. None for a folder project_folder refuses."""
        path = project_folder(folder)
        if path is None:
            return None
        key = root_key(path)
        with self.lock:
            known = self._scan()
            if key in self.projects or key in known or exact:
                best = key
            else:
                indexed = {k for k, (_, read) in known.items() if read} | set(self.runs)
                best = max((r for r in indexed if r and key.startswith(r + "/")), key=len, default=None)
                if best is None:
                    if not create:
                        return None
                    best = key
            if best in self.projects:
                self.projects[best] = self.projects.pop(best)     # the most recently used, last
                return self.projects[best]
            root = path if best == key else None
            where = known[best][0] if best in known else self.projects_dir / project_dir_name(root or best)
            saved = ProjectIndex.load(where, root or best)
            saved.root = root or saved.root                       # an ancestor's index: its own spelling of the root
            self.projects[best] = saved
            self._unload(best)
            return saved

    def _unload(self, keep: str) -> None:
        """Past MAX_LOADED, drop the least recently used projects with nothing unsaved, no run reading and not the one
        the engine works on (nor `keep`). Caller holds the lock."""
        over = len(self.projects) - MAX_LOADED
        for key in list(self.projects):
            if over <= 0:
                break
            run = self.runs.get(key)
            if key == keep or self.projects[key].dirty or key == self.current or \
                    (run is not None and run.state == "reading"):
                continue
            del self.projects[key]
            over -= 1

    def context(self, folder, req) -> dict | None:
        """A request's project and paths in play, from the folder it names and its body."""
        project = self.project(folder)
        if project is None:
            return None
        paths = paths_in_play(texts_in_play(req), project.names(), project.root)
        ctx = {"project": project, "paths": paths}
        if self.kinds_lookup:
            ctx["text"] = last_user_text(req) or ""
            ctx["tokens"] = self._tokens(ctx["text"])
        return ctx

    def _tokens(self, text: str) -> int:
        """The tokens of a message's text, by the server's tokenizer (an estimate from its length without one)."""
        if not text:
            return 0
        try:
            return len(self.svc.tok.encode(text))
        except Exception:                              # a tokenizer that cannot count this text: its length will do
            return len(text) // 4 + 1

    # ---- the signature of a message: what reading it routed to ----

    def draft_route(self, ctx) -> str | None:
        """The route file name a draft's read reports under, or None when its routing is not wanted."""
        if not self.kinds_lookup or not ctx:
            return None
        return f"d{os.getpid()}_{next(self._seq)}"

    def draft_read(self, ctx, session, name: str, res) -> None:
        """A draft's read ended: what it routed to (its route file, removed once read) is added to the signature of
        the message being written in `session`."""
        path = self.dir / f"{name}.route"
        r = read_route(path)
        with contextlib.suppress(OSError):
            path.unlink()
        if not ctx or r is None or not r["parts"] or res is None or res.get("finish") == "cancel":
            return
        if r["flags"] & (ROUTE_MIXED | ROUTE_THROWAWAY | ROUTE_STOPPED) or \
                not ctx["project"].fit(r["layers"], r["experts"]):
            return
        self._add_signature(session, r["parts"][0], int(ctx.get("tokens") or 0))

    def _add_signature(self, session, part: dict, tokens: int) -> None:
        """Add one read's rows to the session's message signature. A read of more rows than the message has read
        history as well and adds nothing; rows that would take the sum past the message mean the engine read the
        message again from its start, and the sum starts again with them."""
        rows, room = int(part.get("rows") or 0), tokens + SIG_SLACK
        if rows <= 0 or rows > room:
            return
        with self.lock:
            acc = self.sigs.pop(session, None)
            if acc is None or acc["rows"] + rows > room:
                acc = {"count": {}, "rows": 0}
            for i, c in part["count"].items():
                acc["count"][i] = acc["count"].get(i, 0.0) + c
            acc["rows"] += rows
            self.sigs[session] = acc                   # the most recently written, last
            while len(self.sigs) > MAX_SESSIONS:
                del self.sigs[next(iter(self.sigs))]

    def signature(self, session, project: ProjectIndex):
        """The signature of the message being written in `session` (per-layer shares), or None while fewer than
        SIG_MIN_ROWS of its rows were read."""
        with self.lock:
            acc = self.sigs.get(session)
            if acc is None or acc["rows"] < SIG_MIN_ROWS or not project.n:
                return None
            return layer_shares(acc["count"], project.layers, project.experts)

    def _turn_signature(self, ctx, session) -> tuple:
        """(the signature of the turn a request answers, whether this request opens the turn). A turn's later
        requests (after tool calls) carry the same last user text and take the signature its first one had."""
        key = hashlib.sha256((ctx.get("text") or "").encode("utf-8", "replace")).hexdigest()
        with self.lock:
            turn = self.turns.get(session)
            if turn is not None and turn["text"] == key:
                return turn["sig"], False
            sig = self.signature(session, ctx["project"])
            self.sigs.pop(session, None)
            self.turns.pop(session, None)
            self.turns[session] = {"text": key, "sig": sig}
            while len(self.turns) > MAX_SESSIONS:
                del self.turns[next(iter(self.turns))]
            return sig, True

    # ---- learning ----

    def ticket(self, ctx, session=None, fork: bool = False) -> dict | None:
        """A route file name for a request in a project, and what its passes report. A fork (a side request: a
        prediction, say) gets one only under the kinds lookup, and teaches the index nothing."""
        if not ctx or (fork and not self.kinds_lookup):
            return None
        sig, opens = (None, False) if fork or not self.kinds_lookup else self._turn_signature(ctx, session)
        if not fork:
            with self.lock:
                self.forecast.pop(session, None)       # (a prediction was for the turn this request answers)
        return {"name": f"q{os.getpid()}_{next(self._seq)}", "project": ctx["project"], "paths": ctx["paths"],
                "count": {}, "rows": 0, "skip": False, "calls": [], "sig": sig, "session": session, "fork": fork,
                # a turn's first request that no draft came before: its own prompt read is the message's signature
                "own_sig": opens and sig is None, "tokens": int(ctx.get("tokens") or 0), "opens": opens}

    def took(self, ticket: dict) -> None:
        """One pass of the request ended: add its decode routing (its route file, removed once read)."""
        path = self.dir / f"{ticket['name']}.route"
        r = read_route(path)
        with contextlib.suppress(OSError):
            path.unlink()
        if r is None or len(r["parts"]) < 2:
            return
        if r["flags"] & (ROUTE_MIXED | ROUTE_THROWAWAY) or not ticket["project"].fit(r["layers"], r["experts"]):
            ticket["skip"] = True
            return
        if ticket.get("own_sig"):
            ticket["own_sig"] = False                  # (the first pass only: later ones read the reply so far)
            read = r["parts"][0]
            if SIG_MIN_ROWS <= int(read["rows"]) <= ticket["tokens"] + SIG_SLACK:
                ticket["sig"] = layer_shares(read["count"], r["layers"], r["experts"])
                with self.lock:
                    turn = self.turns.get(ticket["session"])
                    if turn is not None and turn["sig"] is None:
                        turn["sig"] = ticket["sig"]
        part = r["parts"][1]
        for i, c in part["count"].items():
            ticket["count"][i] = ticket["count"].get(i, 0.0) + c
        ticket["rows"] += int(part["rows"])
        ticket["dims"] = (r["layers"], r["experts"])

    def finished(self, ticket: dict) -> None:
        """The request ended: fold its decode routing into the project and the files in play, then place what the
        reply's tool calls name (in the background: the next request stops it)."""
        project = ticket["project"]
        learns = not ticket["skip"] and ticket["rows"] >= LEARN_MIN_ROWS and ticket.get("dims")
        if ticket.get("fork"):
            # a prediction made from the draft: where it routed joins the placement for the turn it predicts
            dense = layer_shares(ticket["count"], *ticket["dims"]) if learns else None
            if dense is not None:
                with self.lock:
                    self.forecast.pop(ticket["session"], None)
                    self.forecast[ticket["session"]] = (root_key(project.root), sparse_top(dense, *ticket["dims"]))
                    while len(self.forecast) > MAX_SESSIONS:
                        del self.forecast[next(iter(self.forecast))]
                threading.Thread(target=self._place_later, args=(project, ticket["paths"], ticket["session"], True),
                                 daemon=True, name="expert-index-place").start()
            return
        with self.lock:
            self.current = root_key(project.root)
            self.placed_key = None
            self.projects.setdefault(self.current, project)   # (one unloaded while the request ran comes back)
        if learns:
            dense = layer_shares(ticket["count"], *ticket["dims"])
            if dense is not None:
                opens = bool(ticket.get("opens"))
                project.learn([rel for kind, rel in ticket["paths"] if kind == "file"], dense, opens)
                general = self._general(*ticket["dims"]) if opens else None
                if general is not None:
                    general.learn([], dense, True)
                    if ticket.get("sig") is not None:
                        general.learn_past(ticket["sig"], dense)
                with self.lock:
                    self.stats["learned"] += 1
                self.save_soon()
        if self.files_lookup and ticket["calls"]:
            texts: list[str] = []
            strings(ticket["calls"], texts)
            paths = paths_in_play(texts, project.names(), project.root)
            if paths:
                threading.Thread(target=self._place_later, args=(project, paths), daemon=True,
                                 name="expert-index-place").start()

    def save_soon(self) -> None:
        """Write the changed indexes SAVE_EVERY_S from now (one write for every change until then)."""
        with self.lock:
            if self._save_timer is not None:
                return
            self._save_timer = threading.Timer(SAVE_EVERY_S, self.save_all)
            self._save_timer.daemon = True
            self._save_timer.start()

    def save_all(self) -> None:
        with self.lock:
            self._save_timer = None
            projects = list(self.projects.values())
            general = self.general
        for p in projects + ([general] if general is not None else []):
            try:
                p.save()
            except OSError as e:
                print(f"[server] expert index: could not write {p.folder}: {e}", flush=True)
        with self.lock:
            known = self._scan()
            for p in projects:
                if p.bytes_on_disk():
                    known[root_key(p.root)] = (p.folder, p.facts()["read"] > 0)
            self._prune_saved()

    def _prune_saved(self) -> None:
        """Past MAX_SAVED saved projects, delete the least recently updated ones that are not loaded and have no run.
        Caller holds the lock."""
        known = self._scan()
        if len(known) <= MAX_SAVED:
            return

        def updated(item):
            try:
                return float(json.loads((item[1][0] / ProjectIndex.META).read_text(encoding="utf-8"))["updated"])
            except (OSError, ValueError, KeyError, TypeError):
                return 0.0

        over = len(known) - MAX_SAVED
        for key, (folder, _) in sorted(known.items(), key=updated):
            if over <= 0:
                break
            if key in self.projects or key in self.runs:
                continue
            shutil.rmtree(folder, ignore_errors=True)
            del known[key]
            over -= 1

    def close(self) -> None:
        """Stop indexer runs and write what changed."""
        with self.lock:
            runs = list(self.runs.values())
            if self._save_timer is not None:
                self._save_timer.cancel()
        for run in runs:
            run.stop.set()
        for run in runs:
            run.thread.join(timeout=5)
        self.save_all()

    # ---- placement ----

    def _general(self, layers: int, experts: int) -> ProjectIndex | None:
        """The index of every project's opening replies, loaded when first needed; None when it cannot take the
        model's dimensions."""
        with self.lock:
            if self.general is None:
                self.general = ProjectIndex.load(self.dir / "general", "*")
            return self.general if self.general.fit(layers, experts) else None

    def typing_want(self, project: ProjectIndex, sig, session) -> tuple:
        """What to place while a message is written in this project, for the reply that will open the turn: what
        opening replies routed to in the project and in every project, the kept ones weighed by how alike their
        messages are to this one (`sig`, its signature so far), and the session's latest prediction, at equal
        weights over a quarter of the project's vector; with the names of the parts used. (None, []) when there is
        none of them yet."""
        if not project.n:
            return None, []
        parts, used = [], []

        def add(name: str, vec) -> None:
            if vec is not None:
                parts.append(vec)
                used.append(name)

        add("opening", project.opening_vector())
        general = self._general(project.layers, project.experts)
        if general is not None:
            add("opening:all", general.opening_vector())
            if sig is not None:
                add("alike", general.past_vector(sig))
        with self.lock:
            guess = self.forecast.get(session)
        if guess is not None and guess[0] == root_key(project.root):
            add("prediction", dense_of(guess[1], project.n))
        if not parts:
            return None, []
        total = sum(parts)
        root = project.root_vector()
        return (total if root is None else total + ROOT_WEIGHT * root), used

    def slots(self, layers: int) -> int | None:
        """The VRAM slots the engine has for the experts of all `layers`, or None when it does not say."""
        info = getattr(getattr(self.svc, "engine", None), "info", None)
        slots = info.get("expert_slots") if isinstance(info, dict) else None
        if not isinstance(slots, int) or isinstance(slots, bool) or slots <= 0 or layers <= 0:
            return None
        return slots

    def top(self, layers: int) -> int:
        """Experts per layer a placement asks for: PLACE_SHARE of the VRAM slots a layer has, rounded up, and at most
        the TOP a vector keeps. A placement of every slot would evict what the adaptive tier holds for the request
        running now, so the size follows the cards. TOP when the engine does not say how many slots it has."""
        slots = self.slots(layers)
        if slots is None:
            return TOP
        num, den = PLACE_SHARE
        return max(1, min(TOP, -(-num * slots // (den * layers))))

    def hot(self, layers: int) -> float | None:
        """The routing count under which an expert in VRAM gives up its slot to a placement: None, the engine's own
        bar, on a card that holds a vector's TOP experts of a layer; no bar on a smaller one. There one reply routes
        to more experts of a layer than the card holds, the adaptive tier turns every slot over while it decodes, and
        the engine's bar, which spares whatever was routed lately, leaves a placement nothing to take."""
        slots = self.slots(layers)
        return math.inf if slots is not None and slots < TOP * layers else None

    def want(self, project: ProjectIndex, paths, sig=None, session=None, typing: bool = False,
             top: int | None = None) -> tuple[dict | None, list[str], list[str]]:
        """The want file's content (ProcessEngine.place), the paths used and the parts used: under the kinds lookup
        and while a message is written (`typing`), typing_want's for its signature and session (parts, no paths);
        else for this project and these paths (paths, no parts). It names `top` experts a layer (top()'s when not
        given)."""
        dense, parts = self.typing_want(project, sig, session) if typing and self.kinds_lookup else (None, [])
        used = []
        if dense is None:
            dense, used = project.want(paths, self.files_lookup)
        if dense is None:
            return None, [], []
        idx, w = sparse_top(dense, project.layers, project.experts, self.top(project.layers) if top is None else top)
        if not len(idx):
            return None, [], []
        return {"layers": project.layers, "experts": project.experts,
                "count": {int(i): float(x) for i, x in zip(idx, w)}}, used, parts

    def place(self, project: ProjectIndex, paths, stop: threading.Event, holding: bool = False, sig=None,
              session=None, typing: bool = False) -> dict:
        """Place this project's experts (want()'s, for the same arguments) while the engine is idle: the engine's
        PLACE facts under "status" placed or stopped; "kept" when it holds these experts already; "skipped" when the
        engine is busy or cannot place; "no_index" when the project has nothing to place."""
        top = self.top(project.layers)
        want, used, parts = self.want(project, paths, sig, session, typing, top)
        if want is None:
            return {"status": "no_index"}
        named = {"paths": used, **({"parts": parts} if parts else {})}
        key = (root_key(project.root), frozenset(want["count"]))
        with self.lock:
            if key == self.placed_key:
                return {"status": "kept", **named}
        facts = self.svc.place_experts(want, stop, holding=holding, top=top, hot=self.hot(project.layers))
        if facts is None:
            return {"status": "skipped"}
        out = {"status": "stopped" if facts.get("stopped") else "placed", **named,
               **{k: facts.get(k) for k in ("moved", "kept", "wanted", "ms", "stopped")}}
        with self.lock:
            self.stats["placements"] += 1
            self.stats["moved"] += int(facts.get("moved") or 0)
            self.stats["place_s"] += float(facts.get("ms") or 0.0) / 1000.0
            self.stats["stopped"] += int(bool(facts.get("stopped")))
            if not facts.get("stopped"):
                self.placed_key, self.current = key, key[0]
            self.last = self.latest = {"root": project.root, **named,
                                       **{k: out[k] for k in ("moved", "ms", "stopped")}}
        return out

    def take_last(self) -> dict | None:
        """The placement since the last request (for that request's history entry), once."""
        with self.lock:
            last, self.last = self.last, None
            return last

    def status(self) -> dict:
        """/v1/status: the counters, the root the engine works on and the latest placement."""
        with self.lock:
            return {**self.stats, "current": self.current, "files_lookup": self.files_lookup,
                    "kinds_lookup": self.kinds_lookup,
                    "last_placement": dict(self.latest) if self.latest else None}

    def _place_later(self, project: ProjectIndex, paths, session=None, typing: bool = False) -> None:
        """Idle placement from a thread of its own: a draft's turn, then the engine's."""
        with self.idle_turn() as ok:
            if ok:
                sig = self.signature(session, project) if typing and self.kinds_lookup else None
                self.place(project, paths, threading.Event(), sig=sig, session=session, typing=typing)

    @contextlib.contextmanager
    def idle_turn(self):
        """A draft's turn from the router for work no request asked for (True), or False when it is not free now."""
        router = self.router
        turn = router.join_now(self.svc) if router is not None else None
        try:
            yield router is None or turn is not None
        finally:
            if turn is not None:
                router.leave(turn)

    def opened(self, folder, stop: threading.Event) -> dict:
        """POST /v1/project/open: a session opened in `folder`; place its project's experts now (the turn is held)."""
        project = self.project(folder)
        if project is None:
            raise ValueError("path: an existing directory that is not a file system root or the home folder")
        out = {"object": "project", "root": project.root, "indexed_files": len(project.files)}
        return {**out, **self.place(project, [], stop, typing=True)}

    def after_draft(self, ctx: dict, stop, session=None) -> dict | None:
        """A draft was read in this project: place it when the engine works on another project, (files lookup) when
        the draft names paths, or (kinds lookup) when there is something to place for the reply that will open the
        turn. The draft's turn is held."""
        project, paths = ctx["project"], ctx["paths"]
        if self.kinds_lookup:
            sig = self.signature(session, project)
            if self.typing_want(project, sig, session)[0] is not None:
                return self.place(project, paths, stop, holding=True, sig=sig, session=session, typing=True)
        with self.lock:
            same = self.current == root_key(project.root)
        if same and not (self.files_lookup and paths):
            return None
        return self.place(project, paths, stop, holding=True)

    def request_began(self) -> None:
        """A real request runs: what was placed is the adaptive tier's again."""
        with self.lock:
            self.placed_key = None

    # ---- indexer ----

    def start_run(self, folder, max_files=None, gen: int = 0) -> "IndexRun":
        """Start the indexer on exactly `folder` (its own index, never an ancestor's), or the run already reading it."""
        project = self.project(folder, exact=True)
        if project is None:
            raise ValueError("path: an existing directory that is not a file system root or the home folder")
        engine = self.svc.engine
        if getattr(engine, "batch", 0) and not (getattr(engine, "info", None) or {}).get("solo_any_slot"):
            raise ValueError("the indexer needs an engine that reads alone: a solo one, or slots that run a request "
                             "alone (solo_any_slot)")
        if getattr(engine, "index_read", None) is None:
            raise ValueError("this engine cannot read for the index")
        if not getattr(engine, "parks_conversations", False):
            raise ValueError("the indexer needs the conversation cache (conversation-cache-mib or "
                             "conversation-cache-disk-mib): each of its runs parks the conversation the engine holds")
        if max_files is not None and (isinstance(max_files, bool) or not isinstance(max_files, int) or max_files < 1):
            raise ValueError("max_files: a whole number above 0")
        if isinstance(gen, bool) or not isinstance(gen, int) or not 0 <= gen <= 256:
            raise ValueError("gen: a whole number of tokens from 0 to 256")
        key = root_key(project.root)
        with self.lock:
            now = time.time()
            for k in [k for k, r in self.runs.items() if r.state != "reading" and now - r.ended > RUN_KEEP_S]:
                del self.runs[k]
            run = self.runs.get(key)
            if run is not None and run.state == "reading":
                return run
            run = self.runs[key] = IndexRun(self, project, max_files or INDEX_MAX_FILES, gen)
        run.thread.start()
        return run

    def run_of(self, folder) -> "IndexRun | None":
        project = self.project(folder, create=False)
        if project is None:
            return None
        with self.lock:
            return self.runs.get(root_key(project.root))

    def read_file(self, project: ProjectIndex, rel: str, text: str, stop: threading.Event, gen: int):
        """Read one file for the index: (vector or None, tokens read), or None when it must wait (the engine could not
        read now, or a request stopped the read)."""
        name = f"x{os.getpid()}_{next(self._seq)}"
        with self.idle_turn() as ok:
            res = self.svc.index_read(self.svc.index_prompt(rel, text, INDEX_READ_TOKENS), stop, name, gen) if ok else None
        path = self.dir / f"{name}.route"
        route = read_route(path)
        with contextlib.suppress(OSError):
            path.unlink()
        if res is None or res.get("finish") == "cancel" or route is None or route["flags"] & ROUTE_STOPPED:
            return None
        if not project.fit(route["layers"], route["experts"]):
            return None, 0
        parts = route["parts"]
        part = parts[1] if gen > 0 and len(parts) > 1 and parts[1]["rows"] > 0 else parts[0]
        return layer_shares(part["count"], route["layers"], route["experts"]), int(res.get("prompt_tokens") or 0)

    def metrics(self) -> dict:
        with self.lock:
            files = sum(len(p.files) for p in self.projects.values())
            return {**self.stats, "projects": len(self.projects), "files": files}


class IndexRun:
    """One indexer pass over a project: every file read once, unchanged files skipped, idle-only and stoppable."""

    def __init__(self, index: ExpertIndex, project: ProjectIndex, max_files: int, gen: int):
        self.index, self.project, self.max_files, self.gen = index, project, max_files, gen
        self.stop = threading.Event()
        self.state = "reading"
        self.done = self.skipped = self.unchanged = self.tokens = self.removed = 0
        self.total: int | None = None                    # the files to read, once listed (in the run's thread)
        self.started, self.ended, self.read_s = time.time(), 0.0, 0.0
        self.thread = threading.Thread(target=self._run, daemon=True, name="expert-indexer")

    def status(self) -> dict:
        left = (self.total or 0) - self.done
        rate = self.read_s / max(1, self.done - self.unchanged - self.skipped)
        return {"object": "project.index", "root": self.project.root, "state": self.state, "done": self.done,
                "total": self.total, "skipped": self.skipped, "unchanged": self.unchanged, "removed": self.removed,
                "tokens": self.tokens, "gen": self.gen, "elapsed_s": round(time.time() - self.started, 1),
                "eta_s": round(left * rate, 1) if self.state == "reading" and self.done > self.unchanged else None,
                "files": len(self.project.files), "bytes": self.project.bytes_on_disk()}

    def _idle(self) -> bool:
        """Wait until no request or draft ran for INDEX_IDLE_S; False once stopped."""
        svc = self.index.svc
        while not self.stop.is_set():
            with svc.status_lock:
                busy = svc.status.get("busy") or svc.status.get("queued")
            quiet = time.time() - (svc.last_request_at or 0) >= INDEX_IDLE_S
            if not busy and quiet and not svc.drafts:
                return True
            self.stop.wait(0.1)
        return False

    def _run(self) -> None:
        project, root = self.project, self.project.root
        try:
            rels = project_files(root, self.max_files, self.stop)
            if self.stop.is_set():
                return                                   # (a list cut short drops nothing)
            self.total = len(rels)
            present = set(rels)
            # files gone from the project, now excluded or past max_files leave the index
            self.removed = project.drop([r for r in list(project.files) if r not in present])
            for rel in rels:
                if self.stop.is_set():
                    break
                full = os.path.join(root, rel)
                text, raw = read_text(full)
                if text is None:                         # now too large, binary or not UTF-8: its old entry goes
                    self.removed += project.drop([rel])
                    self.skipped += 1
                    self.done += 1
                    continue
                sha = hashlib.sha256(raw).hexdigest()
                entry = project.files.get(rel)
                if entry is not None and entry.get("sha256") == sha and entry.get("read") is not None:
                    self.unchanged += 1
                    self.done += 1
                    continue
                got = None
                while self._idle():
                    t = time.monotonic()
                    got = self.index.read_file(project, rel, text, self.stop, self.gen)
                    self.read_s += time.monotonic() - t
                    if got is not None:
                        break
                    self.stop.wait(INDEX_IDLE_S)         # the engine could not read now, or a request stopped it
                if got is None:
                    break                                # stopped
                dense, tokens = got
                try:
                    st = os.stat(full)
                    facts = {"sha256": sha, "size": st.st_size, "mtime": st.st_mtime, "tokens": tokens,
                             "changed": entry is not None and entry.get("sha256") not in (None, sha)}
                except OSError:
                    facts = {"sha256": sha, "tokens": tokens}
                project.set_read(rel, facts, dense)
                self.tokens += tokens
                self.done += 1
        except Exception as e:                            # a run never takes the server down
            print(f"[server] expert index: indexing {root} failed: {e}", flush=True)
        finally:
            self.state = "stopped" if self.stop.is_set() else "done"
            self.ended = time.time()
            self.index.save_all()
            print(f"[server] expert index: {root} {self.state}: {self.done}/{self.total} files, {self.unchanged} "
                  f"unchanged, {self.skipped} skipped, {self.tokens} tokens read in {time.time() - self.started:.1f} s",
                  flush=True)
