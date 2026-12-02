"""The files of a project the indexer reads: git's list of tracked and unignored files when the root is in a work
tree, else every file outside dot-folders; never secrets, binaries, text that is not UTF-8 or very large files."""
from __future__ import annotations

import fnmatch
import os
import subprocess

# path parts never read, matched on every part of a path without case
DENY = (".env*", "*.pem", "*.key", "id_*", ".ssh", ".aws", ".gnupg", "*secret*", "*credential*", ".git")
MAX_BYTES = 8 << 20
SNIFF_BYTES = 8192
GIT_S = 30.0


def denied(rel: str) -> bool:
    return any(fnmatch.fnmatch(part.lower(), pat) for part in rel.replace("\\", "/").split("/") for pat in DENY)


def _git_files(root: str) -> list[str] | None:
    try:
        r = subprocess.run(["git", "-C", root, "ls-files", "-co", "--exclude-standard", "-z"],
                           capture_output=True, timeout=GIT_S)
    except (OSError, subprocess.SubprocessError):
        return None
    if r.returncode != 0:
        return None
    return [p.decode("utf-8", "replace") for p in r.stdout.split(b"\0") if p]


def _walked_files(root: str) -> list[str]:
    out = []
    for here, dirs, names in os.walk(root):
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        rel_here = os.path.relpath(here, root).replace("\\", "/")
        for name in sorted(names):
            out.append(name if rel_here == "." else f"{rel_here}/{name}")
    return out


def project_files(root: str, limit: int) -> list[str]:
    """The relative paths (forward slashes, sorted) of the files to index under `root`, at most `limit`, before the
    content checks of read_text."""
    rels = _git_files(root) or _walked_files(root)
    out = []
    for rel in sorted(set(r.replace("\\", "/") for r in rels)):
        if len(out) >= limit:
            break
        if not denied(rel) and os.path.isfile(os.path.join(root, rel)):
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
