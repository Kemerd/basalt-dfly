"""One project's expert index: a routing vector per file, aggregated to folders and to the project root.

A vector holds, per layer, the share of that layer's routing each expert took (each layer sums to at most 1), cut to
the TOP experts of each layer. A file may hold two: `read`, what reading it routed to (the indexer), and `work`, a
moving average of what requests that named it routed to while they generated (learning). The project holds a `work`
vector of its own, learned from every request in it. Nothing of a file's text is kept: paths, hashes and numbers.

An index also tells the reply that opens a turn (the first one after the user's message) from the replies after a tool
call, which route elsewhere: `opening` is the moving average of the opening replies alone. And it may keep the latest
opening replies one by one (`past`): for each, `sig`, what reading the user's message routed to, and `work`, what the
reply routed to. A draft's signature then weighs them by how alike their messages were.

On disk (`index.bin`, written whole to a temporary file synced to disk and renamed, the one before kept as
`index.bin.bak` and read when index.bin cannot be): `BXIX`, uint32 version, uint32 length of a JSON head
(root, dimensions, per-file facts and each vector's offset and length), the head, then every vector's pair indexes
(uint16 when layers x experts fits, else uint32) and then their weights (float16), little-endian. `meta.json` beside
it repeats the root and the counts, for discovery.
"""
from __future__ import annotations

import contextlib
import json
import os
import struct
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

MAGIC, VERSION = b"BXIX", 1
TOP = 128                   # experts per layer a vector keeps, and a placement asks for
LEARN_RATE = 0.2            # a request's decode routing's weight in a learned vector
MAX_FILES = 5000            # the most files one project's index holds
BLEND_DECAY = 0.5           # each further named path's weight against the one before it
ROOT_WEIGHT = 0.25          # the project vector's weight under named paths
MAX_PAST = 64               # opening replies an index keeps one by one; the oldest goes first
PAST_SHARP = 0.1            # a past reply's weight falls by e for each this much less alike its message is than the best
MAX_HEAD = 64 << 20         # the most bytes an index file's JSON head may take


def layer_shares(count: dict, layers: int, experts: int) -> np.ndarray | None:
    """A {pair index: count} routing as dense per-layer shares (float32, layers x experts); None when it is empty."""
    if not count:
        return None
    dense = np.zeros(layers * experts, np.float32)
    idx = np.fromiter(count.keys(), np.int64, len(count))
    val = np.fromiter(count.values(), np.float32, len(count))
    keep = (idx >= 0) & (idx < dense.size) & np.isfinite(val) & (val > 0)
    dense[idx[keep]] = val[keep]
    return normalized(dense, layers, experts)


def normalized(dense: np.ndarray, layers: int, experts: int) -> np.ndarray | None:
    """`dense` with each layer scaled to sum to 1 (a layer without routing stays 0); None when all of it is 0."""
    grid = dense.reshape(layers, experts).astype(np.float32, copy=True)
    sums = grid.sum(axis=1, keepdims=True)
    if not np.any(sums > 0):
        return None
    np.divide(grid, sums, out=grid, where=sums > 0)
    return grid.reshape(-1)


def sparse_top(dense: np.ndarray, layers: int, experts: int, top: int = TOP) -> tuple[np.ndarray, np.ndarray]:
    """Each layer's `top` largest nonzero entries of `dense` as (pair indexes uint32 ascending, weights float32)."""
    grid = dense.reshape(layers, experts)
    k = min(top, experts)
    # the k largest per layer (unordered), then only the nonzero ones
    cols = np.argpartition(-grid, k - 1, axis=1)[:, :k]
    rows = np.repeat(np.arange(layers), k)
    flat = (rows * experts + cols.reshape(-1)).astype(np.int64)
    w = dense[flat]
    keep = w > 0
    flat, w = flat[keep], w[keep]
    order = np.argsort(flat)
    return flat[order].astype(np.uint32), w[order].astype(np.float32)


def dense_of(vec: tuple[np.ndarray, np.ndarray], n: int) -> np.ndarray:
    out = np.zeros(n, np.float32)
    out[vec[0].astype(np.int64)] = vec[1]
    return out


def norm_key(rel: str) -> str:
    """How two relative paths compare: forward slashes, and no case on a case-insensitive file system."""
    return os.path.normcase(rel.replace("\\", "/")).replace("\\", "/")


class ProjectIndex:
    """The index of one project root, kept in memory and saved whole. Thread-safe."""

    FILE, BACKUP, META = "index.bin", "index.bin.bak", "meta.json"

    def __init__(self, folder: Path, root: str):
        self.folder, self.root = Path(folder), root
        self.layers = self.experts = 0
        # rel path -> {"sha256", "size", "mtime", "tokens", "learned", "read": vec | None, "work": vec | None}
        self.files: dict[str, dict] = {}
        self.work: tuple[np.ndarray, np.ndarray] | None = None   # the project's learned vector
        self.learned = 0                                         # requests folded into it
        self.opening: tuple[np.ndarray, np.ndarray] | None = None   # the same, of the replies that open a turn
        self.opened = 0                                          # replies folded into it
        self.past: list[dict] = []                               # {"sig": vec, "work": vec}, oldest first
        self.lock = threading.RLock()
        self._save_lock = threading.Lock()                       # one save at a time: its temporary file and rename
        self.changed = 0                                         # counts changes: a placement's want is stale after one
        self.saved_change = 0
        self._folders: dict[str, np.ndarray | None] = {}         # folder aggregates, dropped on a change
        self._names: dict | None = None                          # path lookups for matching, dropped on a change

    # ---- dimensions and changes ----

    @property
    def n(self) -> int:
        return self.layers * self.experts

    def fit(self, layers: int, experts: int) -> bool:
        """Take the model's dimensions; an index of other dimensions (another model's) is emptied first."""
        if layers <= 0 or experts <= 0:
            return False
        with self.lock:
            if (self.layers, self.experts) == (layers, experts):
                return True
            if self.layers:
                print(f"[server] expert index: {self.root} was made for {self.layers}x{self.experts} experts, this "
                      f"model routes {layers}x{experts}: starting it again", flush=True)
            self.layers, self.experts = layers, experts
            self.files, self.work, self.learned = {}, None, 0
            self.opening, self.opened, self.past = None, 0, []
            self._touch()
            return True

    def _touch(self) -> None:
        self.changed += 1
        self._folders.clear()
        self._names = None

    @property
    def dirty(self) -> bool:
        return self.changed != self.saved_change

    # ---- writing ----

    def set_read(self, rel: str, facts: dict, dense: np.ndarray | None) -> None:
        """The indexer read `rel`: its facts (sha256, size, mtime, tokens) and what reading it routed to."""
        with self.lock:
            entry = self.files.get(rel)
            if entry is None:
                if len(self.files) >= MAX_FILES:
                    # an indexed file takes the place of the least learned one the indexer never read
                    spare = [(e.get("learned") or 0, r) for r, e in self.files.items() if e.get("read") is None]
                    if not spare:
                        return
                    del self.files[min(spare)[1]]
                entry = self.files[rel] = {"learned": 0, "read": None, "work": None}
            entry.update({k: facts.get(k) for k in ("sha256", "size", "mtime", "tokens")})
            # new content: what was learned about the old one no longer describes it
            if entry.get("work") is not None and facts.get("changed"):
                entry["work"], entry["learned"] = None, 0
            entry["read"] = sparse_top(dense, self.layers, self.experts) if dense is not None else None
            self._touch()

    def drop(self, rels) -> int:
        with self.lock:
            gone = [r for r in rels if self.files.pop(r, None) is not None]
            if gone:
                self._touch()
            return len(gone)

    def learn(self, rels: list[str], dense: np.ndarray, opens: bool = False) -> None:
        """Fold a request's decode routing (per-layer shares) into the project's vector and each named file's, and
        into the opening vector when the request `opens` a turn."""
        with self.lock:
            self.work = self._blend(self.work, dense)
            self.learned += 1
            if opens:
                self.opening = self._blend(self.opening, dense)
                self.opened += 1
            for rel in rels:
                entry = self.files.get(rel)
                if entry is None:
                    if len(self.files) >= MAX_FILES:
                        continue
                    entry = self.files[rel] = {"sha256": None, "size": None, "mtime": None, "tokens": None,
                                               "learned": 0, "read": None, "work": None}
                entry["work"] = self._blend(entry.get("work"), dense)
                entry["learned"] = int(entry.get("learned") or 0) + 1
            self._touch()

    def _blend(self, vec, dense: np.ndarray):
        mixed = dense if vec is None else (1.0 - LEARN_RATE) * dense_of(vec, self.n) + LEARN_RATE * dense
        return sparse_top(mixed, self.layers, self.experts)

    def learn_past(self, sig: np.ndarray, dense: np.ndarray) -> None:
        """Keep an opening reply by itself: its message's signature and its decode routing (per-layer shares)."""
        with self.lock:
            self.past.append({"sig": sparse_top(sig, self.layers, self.experts),
                              "work": sparse_top(dense, self.layers, self.experts)})
            del self.past[:-MAX_PAST]
            self._touch()

    # ---- reading ----

    def opening_vector(self) -> np.ndarray | None:
        """What the replies that open a turn routed to; None before the first one."""
        with self.lock:
            return dense_of(self.opening, self.n) if self.opening is not None else None

    def past_vector(self, sig: np.ndarray) -> np.ndarray | None:
        """The kept opening replies' routing, each weighed by how alike its message's signature is to `sig` (the
        cosine of the two; a weight falls by e for every PAST_SHARP below the best). None when none is kept."""
        with self.lock:
            norm = float(np.linalg.norm(sig))
            if not self.past or norm <= 0:
                return None
            like = np.zeros(len(self.past), np.float64)
            for k, entry in enumerate(self.past):
                idx, w = entry["sig"]
                other = float(np.linalg.norm(w))
                if other > 0:
                    like[k] = float(sig[idx.astype(np.int64)] @ w) / (norm * other)
            weight = np.exp((like - like.max()) / PAST_SHARP)
            total = np.zeros(self.n, np.float32)
            for x, entry in zip(weight, self.past):
                idx, w = entry["work"]
                total[idx.astype(np.int64)] += np.float32(x) * w
            return total / np.float32(weight.sum())

    def file_vector(self, rel: str) -> np.ndarray | None:
        """A file's vector: what work on it routed to once learned, else what reading it routed to."""
        with self.lock:
            entry = self.files.get(rel)
            vec = entry and (entry.get("work") or entry.get("read"))
            return dense_of(vec, self.n) if vec else None

    def named_vector(self, rel: str) -> np.ndarray | None:
        """A file a request names, as it is on disk now: None when it is gone; what work on it routed to once learned
        (that outlives edits); else what reading it routed to, while its size and modification time are the read's."""
        with self.lock:
            entry = self.files.get(rel)
            if entry is None:
                return None
            try:
                st = os.stat(os.path.join(self.root, rel))
            except OSError:
                return None
            vec = entry.get("work")
            if vec is None and entry.get("size") == st.st_size and entry.get("mtime") == st.st_mtime:
                vec = entry.get("read")
            return dense_of(vec, self.n) if vec is not None else None

    def folder_vector(self, folder: str) -> np.ndarray | None:
        """The mean of the vectors of the files under `folder` ("" is every file); None when it holds none."""
        with self.lock:
            if folder in self._folders:
                return self._folders[folder]
            prefix = norm_key(folder).rstrip("/") + "/" if folder else ""
            total, k = np.zeros(self.n, np.float32), 0
            for rel, entry in self.files.items():
                vec = entry.get("work") or entry.get("read")
                if vec is None or (prefix and not norm_key(rel).startswith(prefix)):
                    continue
                np.add.at(total, vec[0].astype(np.int64), vec[1])
                k += 1
            out = total / k if k else None
            self._folders[folder] = out
            return out

    def root_vector(self) -> np.ndarray | None:
        """The project's vector: what its requests routed to once one is learned, else the mean of its files."""
        with self.lock:
            if self.work is not None:
                return dense_of(self.work, self.n)
            return self.folder_vector("")

    def want(self, paths: list[tuple[str, str]], files: bool) -> tuple[np.ndarray | None, list[str]]:
        """The experts to place for this project with `paths` in play (newest first, ("file"|"dir", rel)): with
        `files`, each named path's vector (a file's own, else its folder's, else its nearest indexed ancestor's) at
        halving weights over a quarter of the project's; else the project's alone. The paths used come back too."""
        with self.lock:
            if not self.n:
                return None, []
            root = self.root_vector()
            if not files:
                return root, []
            total, used, weight = np.zeros(self.n, np.float32), [], 1.0
            for kind, rel in paths:
                vec = self.named_vector(rel) if kind == "file" else None
                folder = rel if kind == "dir" else rel.rpartition("/")[0]
                while vec is None and folder:
                    vec = self.folder_vector(folder)
                    folder = folder.rpartition("/")[0]
                if vec is None:
                    continue
                total += weight * vec
                used.append(rel)
                weight *= BLEND_DECAY
            if not used:
                return root, []
            if root is not None:
                total += ROOT_WEIGHT * root
            return total, used

    def names(self) -> dict:
        """The lookups paths are matched with: {"files": {key: rel}, "dirs": {key: rel}, "base": {key: [rel]}}."""
        with self.lock:
            if self._names is None:
                files, dirs, base = {}, {}, {}
                for rel in self.files:
                    key = norm_key(rel)
                    files[key] = rel
                    base.setdefault(key.rpartition("/")[2], []).append(rel)
                    head = rel.rpartition("/")[0]
                    while head and norm_key(head) not in dirs:
                        dirs[norm_key(head)] = head
                        head = head.rpartition("/")[0]
                self._names = {"files": files, "dirs": dirs, "base": base}
            return self._names

    def facts(self) -> dict:
        with self.lock:
            return {"root": self.root, "files": len(self.files),
                    "read": sum(1 for e in self.files.values() if e.get("read") is not None),
                    "learned": self.learned, "bytes": self.bytes_on_disk()}

    def bytes_on_disk(self) -> int:
        try:
            return (self.folder / self.FILE).stat().st_size
        except OSError:
            return 0

    # ---- disk ----

    def save(self) -> None:
        """Write the index whole (temporary file synced to disk, the last one kept as index.bin.bak, then a rename);
        nothing when it has not changed. One save of a project at a time."""
        with self._save_lock:
            self._save()

    def _save(self) -> None:
        with self.lock:
            if not self.dirty or not self.layers:
                return
            width = 2 if self.n <= 1 << 16 else 4
            idx_parts, w_parts, at = [], [], 0

            def put(vec):
                nonlocal at
                if vec is None:
                    return None
                idx_parts.append(vec[0])
                w_parts.append(vec[1])
                at += len(vec[0])
                return [at - len(vec[0]), len(vec[0])]

            head = {"root": self.root, "layers": self.layers, "experts": self.experts, "top": TOP, "width": width,
                    "learned": self.learned, "work": put(self.work), "files": {}}
            for rel, e in self.files.items():
                head["files"][rel] = {"sha256": e.get("sha256"), "size": e.get("size"), "mtime": e.get("mtime"),
                                      "tokens": e.get("tokens"), "learned": e.get("learned", 0),
                                      "read": put(e.get("read")), "work": put(e.get("work"))}
            head["opening"], head["opened"] = put(self.opening), self.opened
            head["past"] = [{"sig": put(e["sig"]), "work": put(e["work"])} for e in self.past]
            head["entries"] = at
            change = self.changed
        blob = json.dumps(head, separators=(",", ":")).encode("utf-8")
        idx = np.concatenate(idx_parts) if idx_parts else np.zeros(0, np.uint32)
        w = np.concatenate(w_parts) if w_parts else np.zeros(0, np.float32)
        raw = (MAGIC + struct.pack("<II", VERSION, len(blob)) + blob
               + idx.astype("<u2" if width == 2 else "<u4").tobytes() + w.astype("<f2").tobytes())
        self.folder.mkdir(parents=True, exist_ok=True)
        _replace(self.folder / self.FILE, raw, keep=self.folder / self.BACKUP)
        meta = {"root": self.root, "version": VERSION, "layers": head["layers"], "experts": head["experts"],
                "files": len(head["files"]), "read": sum(1 for f in head["files"].values() if f["read"] is not None),
                "learned": head["learned"], "entries": at, "bytes": len(raw), "updated": int(time.time())}
        _replace(self.folder / self.META, json.dumps(meta, indent=1).encode("utf-8"))
        with self.lock:
            self.saved_change = change

    @classmethod
    def load(cls, folder: Path, root: str) -> "ProjectIndex":
        """The index saved in `folder` (index.bin, else the one before it, index.bin.bak), or an empty one for `root`
        when there is none or neither can be read."""
        for name in (cls.FILE, cls.BACKUP):
            path = Path(folder) / name
            out = cls(folder, root)
            try:
                with open(path, "rb") as f:
                    out._read(f)
                return out
            except OSError:
                continue
            except (ValueError, KeyError, TypeError, struct.error, UnicodeDecodeError) as e:
                print(f"[server] expert index: {path} could not be read ({e})", flush=True)
        return cls(folder, root)

    def _read(self, f) -> None:
        """Fill this index from an open index file; ValueError (and the parse errors) for one that is broken or larger
        than its head's dimensions allow."""
        raw = f.read(12)
        if len(raw) < 12 or raw[:4] != MAGIC:
            raise ValueError("not an index file")
        version, n_head = struct.unpack_from("<II", raw, 4)
        if version != VERSION:
            raise ValueError(f"version {version}")
        if n_head > MAX_HEAD:
            raise ValueError(f"a head of {n_head} bytes")
        blob = f.read(n_head)
        if len(blob) != n_head:
            raise ValueError("truncated")
        head = json.loads(blob.decode("utf-8"))
        layers, experts, width, entries = (int(head[k]) for k in ("layers", "experts", "width", "entries"))
        if width not in (2, 4) or not 0 < layers * experts <= 1 << 32 or \
                not 0 <= entries <= (2 * MAX_FILES + 2 * MAX_PAST + 2) * layers * min(TOP, experts):
            raise ValueError("dimensions outside the format")
        body = f.read(entries * (width + 2) + 1)
        if len(body) != entries * (width + 2):
            raise ValueError("truncated or longer than its head says")
        idx = np.frombuffer(body, "<u2" if width == 2 else "<u4", entries, 0).astype(np.uint32)
        w = np.frombuffer(body, "<f2", entries, entries * width).astype(np.float32)
        if entries and (int(idx.max()) >= layers * experts or not np.all(np.isfinite(w))):
            raise ValueError("a pair outside the dimensions")

        def take(span):
            if span is None:
                return None
            a, k = int(span[0]), int(span[1])
            if a < 0 or k < 0 or a + k > entries:
                raise ValueError("a vector outside the file")
            return idx[a:a + k].copy(), w[a:a + k].copy()

        self.layers, self.experts = layers, experts
        self.learned, self.work = int(head.get("learned") or 0), take(head.get("work"))
        self.opened, self.opening = int(head.get("opened") or 0), take(head.get("opening"))
        for e in (head.get("past") or [])[-MAX_PAST:]:
            sig, work = take(e.get("sig")), take(e.get("work"))
            if sig is not None and work is not None:
                self.past.append({"sig": sig, "work": work})
        for rel, e in (head.get("files") or {}).items():
            self.files[rel] = {"sha256": e.get("sha256"), "size": e.get("size"), "mtime": e.get("mtime"),
                               "tokens": e.get("tokens"), "learned": int(e.get("learned") or 0),
                               "read": take(e.get("read")), "work": take(e.get("work"))}


def _replace(path: Path, data: bytes, keep: Path | None = None) -> None:
    """Write `data` over `path` as a whole: a temporary file of its own in the same folder, synced to disk, then
    renamed over it; `keep` takes the file it replaces first."""
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        if keep is not None and path.exists():
            os.replace(path, keep)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise
    _sync_folder(path.parent)


def _sync_folder(folder: Path) -> None:
    """Make a rename in `folder` durable where the system syncs a folder (POSIX); elsewhere the rename is."""
    flag = getattr(os, "O_DIRECTORY", None)
    if flag is None:
        return
    with contextlib.suppress(OSError):
        fd = os.open(folder, os.O_RDONLY | flag)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
