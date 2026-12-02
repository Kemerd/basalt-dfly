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
import os
import shutil
import threading
import time
from pathlib import Path

from serve.engine.process import read_route
from serve.index.paths import paths_in_play, strings, texts_in_play
from serve.index.store import TOP, ProjectIndex, layer_shares, norm_key, sparse_top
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

    def __init__(self, svc, index_dir, files_lookup: bool = False):
        self.svc = svc
        self.dir = Path(index_dir)
        self.projects_dir = self.dir / "projects"
        self.files_lookup = files_lookup             # named paths' own vectors join a want (else the project's alone)
        self.router = None                           # set by serve(): idle work takes a draft's turn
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
        return {"project": project, "paths": paths}

    # ---- learning ----

    def ticket(self, ctx) -> dict | None:
        """A route file name for a request in a project, and what its passes report."""
        if not ctx:
            return None
        return {"name": f"q{os.getpid()}_{next(self._seq)}", "project": ctx["project"], "paths": ctx["paths"],
                "count": {}, "rows": 0, "skip": False, "calls": []}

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
        part = r["parts"][1]
        for i, c in part["count"].items():
            ticket["count"][i] = ticket["count"].get(i, 0.0) + c
        ticket["rows"] += int(part["rows"])
        ticket["dims"] = (r["layers"], r["experts"])

    def finished(self, ticket: dict) -> None:
        """The request ended: fold its decode routing into the project and the files in play, then place what the
        reply's tool calls name (in the background: the next request stops it)."""
        project = ticket["project"]
        with self.lock:
            self.current = root_key(project.root)
            self.placed_key = None
            self.projects.setdefault(self.current, project)   # (one unloaded while the request ran comes back)
        if not ticket["skip"] and ticket["rows"] >= LEARN_MIN_ROWS and ticket.get("dims"):
            dense = layer_shares(ticket["count"], *ticket["dims"])
            if dense is not None:
                project.learn([rel for kind, rel in ticket["paths"] if kind == "file"], dense)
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
        for p in projects:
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

    def want(self, project: ProjectIndex, paths) -> tuple[dict | None, list[str]]:
        """The want file's content for this project and these paths (ProcessEngine.place), and the paths used."""
        dense, used = project.want(paths, self.files_lookup)
        if dense is None:
            return None, []
        idx, w = sparse_top(dense, project.layers, project.experts, TOP)
        if not len(idx):
            return None, []
        return {"layers": project.layers, "experts": project.experts,
                "count": {int(i): float(x) for i, x in zip(idx, w)}}, used

    def place(self, project: ProjectIndex, paths, stop: threading.Event, holding: bool = False) -> dict:
        """Place this project's experts (with `paths` in play) while the engine is idle: the engine's PLACE facts
        under "status" placed or stopped; "kept" when it holds this placement already; "skipped" when the engine is
        busy or cannot place; "no_index" when the project has nothing to place."""
        want, used = self.want(project, paths)
        if want is None:
            return {"status": "no_index"}
        key = (root_key(project.root), tuple(used), project.changed)
        with self.lock:
            if key == self.placed_key:
                return {"status": "kept", "paths": used}
        facts = self.svc.place_experts(want, stop, holding=holding, top=TOP)
        if facts is None:
            return {"status": "skipped"}
        out = {"status": "stopped" if facts.get("stopped") else "placed", "paths": used,
               **{k: facts.get(k) for k in ("moved", "kept", "wanted", "ms", "stopped")}}
        with self.lock:
            self.stats["placements"] += 1
            self.stats["moved"] += int(facts.get("moved") or 0)
            self.stats["place_s"] += float(facts.get("ms") or 0.0) / 1000.0
            self.stats["stopped"] += int(bool(facts.get("stopped")))
            if not facts.get("stopped"):
                self.placed_key, self.current = key, key[0]
            self.last = self.latest = {"root": project.root, **{k: out[k] for k in ("moved", "ms", "stopped", "paths")}}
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
                    "last_placement": dict(self.latest) if self.latest else None}

    def _place_later(self, project: ProjectIndex, paths) -> None:
        """Idle placement from a thread of its own: a draft's turn, then the engine's."""
        with self.idle_turn() as ok:
            if ok:
                self.place(project, paths, threading.Event())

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
        return {**out, **self.place(project, [], stop)}

    def after_draft(self, ctx: dict, stop) -> dict | None:
        """A draft was read in this project: place it when the engine works on another project, or (files lookup)
        when the draft names paths. The draft's turn is held."""
        project, paths = ctx["project"], ctx["paths"]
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
        if getattr(engine, "batch", 0):
            raise ValueError("the indexer needs a solo engine (no parallel slots)")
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
