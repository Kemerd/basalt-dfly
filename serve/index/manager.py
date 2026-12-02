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


def root_key(root: str) -> str:
    return norm_key(os.path.realpath(root)).rstrip("/")


def project_dir_name(root: str) -> str:
    return hashlib.sha256(root_key(root).encode("utf-8")).hexdigest()[:16]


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
        self.projects: dict[str, ProjectIndex] = {}  # root key -> its index, once used
        self.known: dict[str, Path] | None = None    # root key -> index folder, from the saved meta.json files
        self.runs: dict[str, IndexRun] = {}          # root key -> its latest indexer run
        self.current: str | None = None              # the root the engine last worked or was placed for
        self.placed_key = None                       # what the last finished placement placed; a request clears it
        self.last: dict | None = None                # the latest placement's facts, until a request reports them
        self.latest: dict | None = None              # the latest placement's facts
        self.stats = {"placements": 0, "moved": 0, "place_s": 0.0, "stopped": 0, "learned": 0}
        self._seq = itertools.count(1)
        self._save_timer: threading.Timer | None = None

    # ---- projects ----

    def _scan(self) -> dict[str, Path]:
        """The roots with a saved index (meta.json), read once."""
        if self.known is None:
            self.known = {}
            try:
                folders = list(self.projects_dir.iterdir())
            except OSError:
                folders = []
            for f in folders:
                try:
                    root = json.loads((f / ProjectIndex.META).read_text(encoding="utf-8"))["root"]
                except (OSError, ValueError, KeyError, TypeError):
                    continue
                if isinstance(root, str) and root:
                    self.known[root_key(root)] = f
        return self.known

    def project(self, folder) -> ProjectIndex | None:
        """The project a folder is in: the deepest root with an index that is the folder or holds it, else the folder
        itself. None for anything but an existing directory."""
        if not isinstance(folder, str) or not folder.strip() or "\0" in folder:
            return None
        path = os.path.realpath(os.path.expanduser(folder.strip()))
        if not os.path.isabs(path) or not os.path.isdir(path):
            return None
        key = root_key(path)
        with self.lock:
            roots = set(self._scan()) | set(self.projects)
            best = max((r for r in roots if key == r or key.startswith(r + "/")), key=len, default=None)
            if best is None:
                best, root = key, path
            else:
                root = path if best == key else None
            if best not in self.projects:
                where = self._scan().get(best) or self.projects_dir / project_dir_name(root or best)
                saved = ProjectIndex.load(where, root or best)
                if root is None:                     # an ancestor's index: its own spelling of the root
                    root = saved.root
                saved.root = root
                self.projects[best] = saved
            return self.projects[best]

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
            if self.known is not None:
                for p in projects:
                    if p.bytes_on_disk():
                        self.known[root_key(p.root)] = p.folder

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
            raise ValueError("path: an existing directory")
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
        project = self.project(folder)
        if project is None:
            raise ValueError("path: an existing directory")
        if getattr(self.svc.engine, "batch", 0):
            raise ValueError("the indexer needs a solo engine (no parallel slots)")
        if getattr(self.svc.engine, "index_read", None) is None:
            raise ValueError("this engine cannot read for the index")
        if max_files is not None and (isinstance(max_files, bool) or not isinstance(max_files, int) or max_files < 1):
            raise ValueError("max_files: a whole number above 0")
        if isinstance(gen, bool) or not isinstance(gen, int) or not 0 <= gen <= 256:
            raise ValueError("gen: a whole number of tokens from 0 to 256")
        key = root_key(project.root)
        with self.lock:
            run = self.runs.get(key)
            if run is not None and run.state == "reading":
                return run
            run = self.runs[key] = IndexRun(self, project, max_files or INDEX_MAX_FILES, gen)
        run.thread.start()
        return run

    def run_of(self, folder) -> "IndexRun | None":
        project = self.project(folder)
        if project is None:
            return None
        with self.lock:
            return self.runs.get(root_key(project.root))

    def read_file(self, project: ProjectIndex, rel: str, text: str, stop: threading.Event, gen: int):
        """Read one file for the index: (vector or None, tokens read), or None when it must wait (the engine was busy
        or a request stopped the read)."""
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
        self.done = self.total = self.skipped = self.unchanged = self.tokens = self.removed = 0
        self.started, self.read_s = time.time(), 0.0
        self.rels = project_files(project.root, max_files)
        self.total = len(self.rels)
        self.thread = threading.Thread(target=self._run, daemon=True, name="expert-indexer")

    def status(self) -> dict:
        left = self.total - self.done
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
            rels = self.rels
            present = set(rels)
            # files gone from the project (or now excluded) leave the index
            self.removed = project.drop([r for r, e in list(project.files.items())
                                         if r not in present and not os.path.isfile(os.path.join(root, r))])
            for rel in rels:
                if self.stop.is_set():
                    break
                full = os.path.join(root, rel)
                text, raw = read_text(full)
                if text is None:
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
                while got is None and self._idle():
                    t = time.monotonic()
                    got = self.index.read_file(project, rel, text, self.stop, self.gen)
                    self.read_s += time.monotonic() - t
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
            self.index.save_all()
            print(f"[server] expert index: {root} {self.state}: {self.done}/{self.total} files, {self.unchanged} "
                  f"unchanged, {self.skipped} skipped, {self.tokens} tokens read in {time.time() - self.started:.1f} s",
                  flush=True)
