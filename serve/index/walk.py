"""The files of a project the indexer reads: git's list of tracked and unignored files when the root is in a work
tree, else every file outside dot-folders and dependency or cache folders; never a link (or a Windows junction) or a
path that leads out of the root, secrets, binaries, text that is not UTF-8 or very large files."""
from __future__ import annotations

import fnmatch
import os
import stat
import subprocess

# path parts never read, matched on every part of a path without case
DENY = (".env*", "*.pem", "*.key", "id_*", ".ssh", ".aws", ".gnupg", "*secret*", "*credential*", ".git")
# folders a walk outside a work tree does not enter: what tools download or generate there
SKIP_DIRS = ("node_modules", "__pycache__", "site-packages")
MAX_BYTES = 8 << 20
SNIFF_BYTES = 8192
GIT_S = 30.0


def denied(rel: str) -> bool:
    return any(fnmatch.fnmatch(part.lower(), pat) for part in rel.replace("\\", "/").split("/") for pat in DENY)


def _linked(path: str) -> bool:
    """A symbolic link, or a reparse point such as a Windows junction (which os.walk enters as a folder)."""
    try:
        st = os.lstat(path)
    except OSError:
        return True
    return stat.S_ISLNK(st.st_mode) or bool(getattr(st, "st_file_attributes", 0) &
                                            getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0))


def _inside(path: str, real_root: str) -> bool:
    real = os.path.normcase(os.path.realpath(path))
    return real == real_root or real.startswith(real_root.rstrip(os.sep) + os.sep)


def _git_files(root: str) -> list[str] | None:
    try:
        r = subprocess.run(["git", "-C", root, "ls-files", "-co", "--exclude-standard", "-z"],
                           capture_output=True, timeout=GIT_S)
    except (OSError, subprocess.SubprocessError):
        return None
    if r.returncode != 0:
        return None
    return sorted({p.decode("utf-8", "replace").replace("\\", "/") for p in r.stdout.split(b"\0") if p})


def _walked_files(root: str, stop=None):
    """Every file under `root` in walk order (folders and names sorted), outside dot-folders, SKIP_DIRS and linked
    folders; ends early once `stop` is set."""
    for here, dirs, names in os.walk(root):
        if stop is not None and stop.is_set():
            return
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d.lower() not in SKIP_DIRS
                         and not _linked(os.path.join(here, d)))
        rel_here = os.path.relpath(here, root).replace("\\", "/")
        for name in sorted(names):
            yield name if rel_here == "." else f"{rel_here}/{name}"


def project_files(root: str, limit: int, stop=None) -> list[str]:
    """The relative paths (forward slashes) of the files to index under `root`, at most `limit`, before the content
    checks of read_text: git's list sorted, else the walk's order, which stops at `limit`. `stop` (an Event) ends the
    listing early."""
    real_root = os.path.normcase(os.path.realpath(root))
    git = _git_files(root)
    out = []
    for rel in (git if git is not None else _walked_files(root, stop)):
        if len(out) >= limit or (stop is not None and stop.is_set()):
            break
        full = os.path.join(root, rel)
        if denied(rel) or _linked(full) or not os.path.isfile(full) or not _inside(full, real_root):
            continue
        if denied(os.path.relpath(os.path.realpath(full), os.path.realpath(root))):
            continue
        out.append(rel)
    return out


def read_text(path: str) -> tuple[str | None, bytes | None]:
    """A file's text and raw bytes, or (None, None) when it is too large, binary (a NUL early on) or not UTF-8."""
    try:
        if os.path.getsize(path) > MAX_BYTES:
            return None, None
        with open(path, "rb") as f:
            raw = f.read(MAX_BYTES + 1)
    except OSError:
        return None, None
    if len(raw) > MAX_BYTES or b"\0" in raw[:SNIFF_BYTES]:
        return None, None
    try:
        return raw.decode("utf-8"), raw
    except UnicodeDecodeError:
        return None, None
